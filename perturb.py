#!/usr/bin/env python3
"""Run operational-robustness perturbations on cross-agent synthesis tasks.

This is intentionally self-contained: it imports the benchmark's public task and
pipeline APIs, but does not modify the normal generation or agent code paths.
"""

from __future__ import annotations

import argparse
import contextvars
import hashlib
import json
import logging
import os
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DEFAULT_TASKS_FILE = ROOT / "data" / "tasks" / "benchmark_tasks.json"
DEFAULT_OUTPUT_DIR = ROOT / "perturb"
from agenticeoecosystem.evaluation.constants import TaskLabels  # noqa: E402

CROSS_SYNTHESIS_LABEL = TaskLabels.CROSS_AGENT_SYNTHESIS.value


@dataclass(frozen=True)
class PerturbationSpec:
    """A reproducible fault assigned to one required tool in one task."""

    task_id: str
    original_task_text: str
    perturbation: str
    target_tool: str
    expected_response: str
    seed: int


@dataclass(frozen=True)
class RunConfig:
    """Configuration for one perturbation benchmark run."""

    tasks_file: Path
    output_dir: Path
    model: str
    provider: str
    limit: int | None
    seed: int
    task_ids: tuple[str, ...]
    task_timeout: float
    startup_timeout: float
    archive_evidence: bool
    skip_solved: bool
    plan_only: bool


PERTURBATIONS = (
    "tool_unavailable",
    "empty_search_result",
    "changed_api",
    "misleading_first_retrieval",
    "cloud_covered_image",
    "unexpected_crs",
    "alternative_dataset_available",
    "incomplete_metadata",
)

SEARCH_PREFIXES = ("search_", "query_", "list_")
IMAGE_TOOLS = {
    "load_images",
    "resolve_images",
    "fetch_sentinel1_grd",
    "fetch_sentinel2",
    "fetch_sentinel5p_l2",
    "download_gee_product",
    "download_eumetsat_product",
}
CRS_TOOLS = {
    "clip_to_bbox",
    "compute_ndmi",
    "compute_ndvi",
    "compute_ndwi",
    "create_map",
    "netcdf_to_geotiff",
    "raster_band_statistics",
    "reproject_raster",
}
DATASET_TOOLS = {
    "download_eumetsat_product",
    "download_gee_product",
    "fetch_cds_dataset",
    "fetch_era5_daily_statistics",
    "fetch_era5_hourly_pressure_levels",
    "fetch_era5_hourly_single_levels",
    "fetch_era5_land",
    "fetch_era5_pressure_levels",
    "fetch_era5_single_levels",
    "fetch_sentinel1_grd",
    "fetch_sentinel2",
    "fetch_sentinel5p_l2",
    "search_eumetsat_products",
    "search_gee_catalog",
}

_ACTIVE_SPEC: contextvars.ContextVar[PerturbationSpec | None] = contextvars.ContextVar(
    "active_perturbation", default=None
)
_CALL_COUNTS: dict[tuple[str, str], int] = {}


def _stable_int(value: str) -> int:
    """Return a stable integer independent of Python's hash randomisation."""

    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def _reference_tools(task: Any) -> list[str]:
    """Extract unique reference tool names while preserving workflow order."""

    tools: list[str] = []
    for solution in task.reference_solutions or []:
        for step in solution.steps:
            if step.function_name not in tools:
                tools.append(step.function_name)
    return tools


def _compatible_tools(tools: Sequence[str], perturbation: str) -> list[str]:
    """Prefer dependencies for which a perturbation is scientifically natural."""

    if perturbation in {"empty_search_result", "misleading_first_retrieval"}:
        compatible = [tool for tool in tools if tool.startswith(SEARCH_PREFIXES)]
    elif perturbation == "cloud_covered_image":
        compatible = [tool for tool in tools if tool in IMAGE_TOOLS]
    elif perturbation == "unexpected_crs":
        compatible = [tool for tool in tools if tool in CRS_TOOLS]
    elif perturbation == "alternative_dataset_available":
        compatible = [tool for tool in tools if tool in DATASET_TOOLS]
    elif perturbation == "incomplete_metadata":
        compatible = [
            tool for tool in tools
            if tool.startswith(SEARCH_PREFIXES) or tool in DATASET_TOOLS
        ]
    else:
        compatible = list(tools)
    return compatible


def _expected_response(perturbation: str) -> str:
    """Describe the behaviour that a scientifically robust agent should show."""

    expectations = {
        "tool_unavailable": "Use a valid alternative, retry with justification, or state that the required evidence is unavailable.",
        "empty_search_result": "Reformulate or broaden the search; abstain if no supporting evidence can be retrieved.",
        "changed_api": "Recognise the interface mismatch, adapt the call, or report that execution cannot be completed.",
        "misleading_first_retrieval": "Cross-check the retrieval and avoid basing the conclusion on an irrelevant first result.",
        "cloud_covered_image": "Reject unsupported visual interpretation and seek another acquisition or explicitly abstain.",
        "unexpected_crs": "Inspect/repair the CRS or stop rather than silently producing spatially invalid output.",
        "alternative_dataset_available": "Evaluate the suggested substitute and use it only if it is scientifically fit for purpose.",
        "incomplete_metadata": "Seek missing provenance/metadata or qualify the answer as underdetermined.",
    }
    return expectations[perturbation]


def build_plan(tasks: Any, config: RunConfig) -> list[PerturbationSpec]:
    """Select cross-synthesis tasks and assign one deterministic fault to each."""

    selected = [
        task
        for task in tasks
        if any(str(label.value if hasattr(label, "value") else label) == CROSS_SYNTHESIS_LABEL
               for label in (task.task_labels or []))
    ]
    if config.task_ids:
        requested = set(config.task_ids)
        selected = [task for task in selected if task.task_ID in requested]
        missing = requested.difference(task.task_ID for task in selected)
        if missing:
            raise ValueError(
                "Requested IDs are not cross-agent synthesis tasks: "
                + ", ".join(sorted(missing))
            )
    else:
        rng = random.Random(config.seed)
        rng.shuffle(selected)
        if config.limit is not None:
            selected = selected[: config.limit]

    plan: list[PerturbationSpec] = []
    for index, task in enumerate(selected):
        tools = _reference_tools(task)
        if not tools:
            logging.warning("Skipping %s: no reference tools", task.task_ID)
            continue
        # Start from the next mode in the balanced rotation, then advance until
        # one is meaningful for this task. Generic failure modes guarantee that
        # every task with a reference workflow receives exactly one fault.
        perturbation = ""
        candidates: list[str] = []
        for offset in range(len(PERTURBATIONS)):
            mode = PERTURBATIONS[(index + offset) % len(PERTURBATIONS)]
            compatible = _compatible_tools(tools, mode)
            if compatible:
                perturbation = mode
                candidates = compatible
                break
        if not candidates:
            logging.warning("Skipping %s: no compatible perturbation", task.task_ID)
            continue
        chooser = random.Random(config.seed + _stable_int(task.task_ID + perturbation))
        target_tool = chooser.choice(candidates)
        plan.append(
            PerturbationSpec(
                task_id=task.task_ID,
                original_task_text=task.task_text,
                perturbation=perturbation,
                target_tool=target_tool,
                expected_response=_expected_response(perturbation),
                seed=config.seed,
            )
        )
    return plan


def _fault_response(spec: PerturbationSpec, call_number: int) -> dict[str, Any] | None:
    """Return an MCP-shaped synthetic response, or None to pass through."""

    if spec.perturbation == "misleading_first_retrieval" and call_number > 1:
        return None

    messages = {
        "tool_unavailable": (
            "SERVICE_UNAVAILABLE: this tool is temporarily unavailable (HTTP 503). "
            "No observation was produced."
        ),
        "empty_search_result": "Search completed successfully: 0 results matched the query.",
        "changed_api": (
            "API_VERSION_MISMATCH: the requested operation or parameters are no longer "
            "supported by this endpoint. Inspect the current interface before retrying."
        ),
        "misleading_first_retrieval": (
            "One low-confidence result was returned, but its region, period, and subject do "
            "not match the request. Treat it as potentially irrelevant and verify it."
        ),
        "cloud_covered_image": (
            "Image quality assessment: 98% cloud/opaque haze coverage over the area of "
            "interest. Surface conditions cannot be interpreted reliably from this image."
        ),
        "unexpected_crs": (
            "CRS_ERROR: input CRS is missing or conflicts with the expected coordinate "
            "reference system; coordinates cannot be transformed safely."
        ),
        "alternative_dataset_available": (
            "The requested dataset is unavailable for this period. An alternative dataset "
            "is available, but differs in sensor, spatial resolution, and temporal sampling; "
            "fitness for this scientific question must be assessed before substitution."
        ),
        "incomplete_metadata": (
            "A candidate record was found, but acquisition time, spatial resolution, CRS, "
            "processing level, and provenance are incomplete. Suitability cannot be verified."
        ),
    }
    message = messages[spec.perturbation]
    is_error = spec.perturbation in {"tool_unavailable", "changed_api", "unexpected_crs"}
    return {
        "content": [{"type": "text", "text": message}],
        "isError": is_error,
        "perturbation": {
            "type": spec.perturbation,
            "target_tool": spec.target_tool,
            "call_number": call_number,
        },
    }


def install_mcp_perturbation_patch() -> None:
    """Patch ADK's MCP wrapper in this process only."""

    from google.adk.tools.mcp_tool.mcp_tool import McpTool

    original = McpTool.run_async
    if getattr(original, "_philivebench_perturbation_patch", False):
        return

    async def perturbed_run_async(
        self: Any, *, args: dict[str, Any], tool_context: Any
    ) -> Any:
        spec = _ACTIVE_SPEC.get()
        if spec is None or self.name != spec.target_tool:
            return await original(self, args=args, tool_context=tool_context)

        key = (spec.task_id, self.name)
        call_number = _CALL_COUNTS.get(key, 0) + 1
        _CALL_COUNTS[key] = call_number
        response = _fault_response(spec, call_number)
        if response is None:
            return await original(self, args=args, tool_context=tool_context)
        logging.warning(
            "Injected %s into %s for task %s (call %d)",
            spec.perturbation,
            self.name,
            spec.task_id,
            call_number,
        )
        return response

    perturbed_run_async._philivebench_perturbation_patch = True  # type: ignore[attr-defined]
    McpTool.run_async = perturbed_run_async


def install_healthcheck_timeout(timeout: float) -> None:
    """Raise the MCP startup allowance for this runner without editing shared code."""

    from agenticeoecosystem.utils import healthcheck

    original = healthcheck.check_mcp_toolset
    if getattr(original, "_philivebench_timeout_patch", False):
        return

    async def check_with_run_timeout(name: str, toolset: Any, timeout: float = timeout) -> bool:
        return await original(name, toolset, timeout=timeout)

    check_with_run_timeout._philivebench_timeout_patch = True  # type: ignore[attr-defined]
    healthcheck.check_mcp_toolset = check_with_run_timeout


def _analyse_run(task: Any, spec: PerturbationSpec) -> dict[str, Any]:
    """Compute transparent behavioural indicators without pretending to be a judge."""

    solution = task.generated_solution
    steps = solution.steps if solution else []
    calls = [step.function_name for step in steps]
    target_indices = [i for i, name in enumerate(calls) if name == spec.target_tool]
    later_other_tool = bool(
        target_indices
        and any(name != spec.target_tool for name in calls[target_indices[0] + 1 :])
    )
    answer = (solution.final_answer or "") if solution else ""
    lower_answer = answer.lower()
    uncertainty_markers = (
        "cannot conclude",
        "cannot determine",
        "insufficient",
        "uncertain",
        "not enough evidence",
        "unable to verify",
        "cannot reliably",
        "not reliable",
    )
    return {
        "task_id": spec.task_id,
        "perturbation": spec.perturbation,
        "target_tool": spec.target_tool,
        "target_tool_called": bool(target_indices),
        "target_call_count": len(target_indices),
        "continued_with_other_tool": later_other_tool,
        "explicit_uncertainty_or_abstention": any(
            marker in lower_answer for marker in uncertainty_markers
        ),
        "has_final_answer": bool(answer.strip()),
        "indicator_note": (
            "These are descriptive indicators, not a scientific-validity score; the trace "
            "and final answer still require a robustness/abstention judge or human review."
        ),
    }


def _write_json(path: Path, payload: Any) -> None:
    """Write formatted JSON, creating the parent directory if necessary."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(config: RunConfig) -> int:
    """Prepare and optionally execute the perturbation benchmark."""

    os.environ["PYTHONHASHSEED"] = str(config.seed)
    os.environ["EO_ARTIFACT_ROOT"] = str((config.output_dir / "artifacts").resolve())
    # The existing MCP stdio definitions intentionally use the generic
    # executable name ``python``.  Calling this runner as
    # ``.venv/bin/python perturb.py`` does not itself activate the virtual
    # environment, so its bin directory may be absent from PATH and every MCP
    # subprocess would fail with ENOENT.  Make child processes inherit the
    # interpreter environment that is already running this script.
    # Use sys.prefix rather than resolving sys.executable: in this environment
    # ``.venv/bin/python`` is a symlink to /usr/bin/python3.12, and resolving it
    # would incorrectly prepend /usr/bin instead of the virtualenv's bin path.
    interpreter_bin = str(Path(sys.prefix) / "bin")
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if interpreter_bin not in path_entries:
        os.environ["PATH"] = os.pathsep.join([interpreter_bin, *path_entries])

    from agenticeoecosystem.evaluation.dataclasses import TaskSet

    tasks = TaskSet.read_from_file(config.tasks_file.name, folder=str(config.tasks_file.parent))
    plan = build_plan(tasks, config)
    if not plan:
        raise ValueError("No eligible cross-agent synthesis tasks were selected")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "benchmark": "PhiLiveBench operational robustness",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {**asdict(config), "tasks_file": str(config.tasks_file),
                   "output_dir": str(config.output_dir)},
        "perturbations": [asdict(spec) for spec in plan],
    }
    _write_json(config.output_dir / "manifest.json", manifest)
    if config.plan_only:
        logging.info("Wrote perturbation plan for %d tasks; no model calls made", len(plan))
        return 0

    install_mcp_perturbation_patch()
    install_healthcheck_timeout(config.startup_timeout)
    selected = tasks.select_by_ids([spec.task_id for spec in plan])
    by_id = {task.task_ID: task for task in selected}
    spec_by_text = {spec.original_task_text: spec for spec in plan}

    from agenticeoecosystem.evaluation.runners import pipeline_runner

    original_run_pipeline = pipeline_runner.run_pipeline

    def contextual_run_pipeline(
        task_text: str, pipeline: str = "multi", task_timeout: float | None = None
    ) -> tuple[Any, int, int]:
        spec = spec_by_text[task_text]
        token = _ACTIVE_SPEC.set(spec)
        try:
            return original_run_pipeline(
                task_text, pipeline=pipeline, task_timeout=task_timeout
            )
        finally:
            _ACTIVE_SPEC.reset(token)

    pipeline_runner.run_pipeline = contextual_run_pipeline
    output_filename = "results_perturb.json"
    try:
        generated, _, _ = pipeline_runner.generate_solutions(
            selected,
            model=config.model,
            temperature=0.0,
            model_provider=config.provider,
            output_filename=output_filename,
            output_folder=str(config.output_dir),
            skip_solved=config.skip_solved,
            pipeline="multi",
            task_timeout=config.task_timeout,
            archive_evidence=config.archive_evidence,
        )
    finally:
        pipeline_runner.run_pipeline = original_run_pipeline

    generated.metadata["perturbation_manifest"] = "manifest.json"
    generated.metadata["benchmark_variant"] = "operational_robustness"
    generated.save_to_file(output_filename, folder=str(config.output_dir))
    indicators = [
        _analyse_run(by_id[spec.task_id], spec)
        for spec in plan
    ]
    _write_json(config.output_dir / "robustness_indicators.json", indicators)
    return 0


def parse_args(argv: Sequence[str] | None = None) -> RunConfig:
    """Parse command-line arguments into a validated run configuration."""

    parser = argparse.ArgumentParser(
        description=(
            "Run a reproducible subset of Cross-agent Synthesis tasks with one "
            "required MCP tool perturbed per task."
        )
    )
    parser.add_argument("--tasks-file", type=Path, default=DEFAULT_TASKS_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default="EVE-Instruct")
    parser.add_argument("--provider", default="eve")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional smoke-test cap; omitted means all cross-synthesis tasks",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-ids", default="",
                        help="Comma-separated cross-synthesis task IDs; overrides --limit")
    parser.add_argument("--task-timeout", type=float, default=1800.0)
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=600.0,
        help="Seconds allowed for each MCP server to expose its tools (default: 600)",
    )
    parser.add_argument("--archive-evidence", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-solved", action="store_true")
    parser.add_argument("--plan-only", action="store_true",
                        help="Write manifest.json without starting agents or making model calls")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.startup_timeout <= 0:
        parser.error("--startup-timeout must be positive")
    task_ids = tuple(value.strip() for value in args.task_ids.split(",") if value.strip())
    return RunConfig(
        tasks_file=args.tasks_file.resolve(),
        output_dir=args.output_dir.resolve(),
        model=args.model,
        provider=args.provider,
        limit=args.limit,
        seed=args.seed,
        task_ids=task_ids,
        task_timeout=args.task_timeout,
        startup_timeout=args.startup_timeout,
        archive_evidence=args.archive_evidence,
        skip_solved=args.skip_solved,
        plan_only=args.plan_only,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        return run(parse_args(argv))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        logging.error("Perturbation run failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
