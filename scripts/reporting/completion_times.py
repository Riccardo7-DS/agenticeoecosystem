"""Summarise wall-clock time per completed request from generation logs.

Results files do not store durations, but the generation logs do. Each saved
answer is matched to its log entry by model, pipeline, task ID and token counts,
so neither a superseded attempt nor another model's run is timed in its place.
An answer copied in from a different run shows up as "no_log".

Requests that depend on EUMETSAT or CDS (cdsapi) downloads are excluded because
their duration reflects API queueing. A task is excluded for every model when
its reference workflow uses such a tool, and for one model when that model
called one anyway.

    python scripts/reporting/completion_times.py --logs-dir logs \
        --omit-tasks data/tasks/tasks_rewritten4.json \
        --results "EVE (multi)=data/candidate_reruns/eve_multi/results_EVE.json" \
        --output-dir data/completion_times
"""

import argparse
import csv
from datetime import datetime
from fnmatch import fnmatch
import json
from pathlib import Path
import re
from statistics import mean, median, quantiles
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "data/tasks"
ENTRY = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) [A-Z]+ \S+ — ")
RUN = re.compile(r"Rebuilding agents — pipeline=(\S+)  model=(\S+)")
START = re.compile(r"\[\d+/\d+\] Task (TASK_\w+):")
DONE = re.compile(r"→ Done in ([\d.]+)s — \d+ step\(s\)  tokens: (\d+) in / (\d+) out")

Key = tuple[str, str, str, int, int]


def queued_tools(mapping: dict[str, Any]) -> set[str]:
    """Return tools that wait on EUMETSAT or on a CDS download."""
    return {name for name, tool in mapping["tools"].items()
            if "eumetsat_agent" in tool["agents"]
            or name.startswith("fetch_era5") or name == "fetch_cds_dataset"}


def read_durations(paths: list[Path]) -> dict[Key, float]:
    """Map (model, pipeline, task ID, input tokens, output tokens) to seconds; latest wins."""
    found: dict[Key, tuple[datetime, float]] = {}
    for path in paths:
        run = task_id = None
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            entry = ENTRY.match(line)
            if not entry:
                continue
            if rebuilt := RUN.search(line, entry.end()):
                run, task_id = (rebuilt[2].lower(), rebuilt[1]), None
            elif start := START.search(line, entry.end()):
                task_id = start[1]
            elif run and task_id and (done := DONE.search(line, entry.end())):
                stamp = datetime.strptime(entry[1], "%Y-%m-%d %H:%M:%S")
                key = (*run, task_id, int(done[2]), int(done[3]))
                if key not in found or stamp >= found[key][0]:
                    found[key] = (stamp, float(done[1]))
                task_id = None
    return {key: seconds for key, (_, seconds) in found.items()}


def collect(label: str, results: dict[str, Any], cohort: set[str], excluded: set[str],
            tools: set[str], durations: dict[Key, float]) -> list[dict[str, Any]]:
    """Give every cohort task one row whose status says why it is or is not timed."""
    saved = {task["task_ID"]: task for task in results["tasks"]}
    run = (results["metadata"]["model"].lower(), results["metadata"]["pipeline"])
    rows = []
    for task_id in sorted(cohort):
        task = saved.get(task_id) or {}
        solution = task.get("generated_solution")
        seconds = None
        if task_id in excluded:
            status = "excluded_reference"
        elif not solution:
            status = "no_answer"
        elif tools & {step["function_name"] for step in solution["steps"]}:
            status = "excluded_called"
        else:
            key = (*run, task_id, task.get("generated_solution_input_tokens"),
                   task.get("generated_solution_output_tokens"))
            seconds = durations.get(key)
            status = "no_log" if seconds is None else "timed"
        rows.append({"model": label, "task_ID": task_id, "status": status, "seconds": seconds})
    return rows


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise one model's timed requests and count the untimed ones."""
    times = [row["seconds"] for row in rows if row["status"] == "timed"]
    summary: dict[str, Any] = {"model": rows[0]["model"], "n": len(times)}
    for status in ("excluded_reference", "excluded_called", "no_answer", "no_log"):
        summary[status] = sum(row["status"] == status for row in rows)
    q1, _, q3 = quantiles(times, n=4, method="inclusive") if len(times) > 1 else (None, None, None)
    summary.update(median=median(times) if times else None, q1=q1, q3=q3,
                   mean=mean(times) if times else None)
    return summary


def latex_table(summaries: list[dict[str, Any]]) -> str:
    """Return a booktabs tabular, fastest median first."""
    def cell(value: float | None) -> str:
        return "--" if value is None else f"{value:.1f}"

    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & $n$ & Median (s) & IQR (s) & Mean (s) \\", r"\midrule"]
    for row in sorted(summaries, key=lambda item: (item["median"] is None, item["median"] or 0)):
        name = re.sub(r"([&%#_])", r"\\\1", row["model"])
        lines.append(f"{name} & {row['n']} & {cell(row['median'])} & "
                     f"{cell(row['q1'])}--{cell(row['q3'])} & {cell(row['mean'])} \\\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--logs-dir", type=Path, action="append",
                        help="Searched recursively; repeat for several folders (default: logs)")
    parser.add_argument("--skip-logs", action="append", default=[], metavar="GLOB",
                        help="Ignore logs whose path matches, such as later reruns that were not scored: "
                             "an identical answer there would otherwise replace the scored run's time")
    parser.add_argument("--omit-tasks", type=Path,
                        help="Task file whose tasks are left out of the scored set")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    benchmark = json.loads((TASKS / "benchmark_tasks.json").read_text(encoding="utf-8"))["tasks"]
    tools = queued_tools(json.loads((TASKS / "tool_agent_mapping.json").read_text(encoding="utf-8")))
    scored = [task for task in benchmark if "Scope Awareness" not in task["task_labels"]]
    cohort = {task["task_ID"] for task in scored}
    if args.omit_tasks:
        cohort -= {task["task_ID"]
                   for task in json.loads(args.omit_tasks.read_text(encoding="utf-8"))["tasks"]}
    excluded = {task["task_ID"] for task in scored
                if any(step["function_name"] in tools
                       for solution in task["reference_solutions"] for step in solution["steps"])}
    durations = read_durations([path for folder in args.logs_dir or [ROOT / "logs"]
                                for path in sorted(folder.rglob("*.log"))
                                if not any(fnmatch(str(path), glob) for glob in args.skip_logs)])

    rows, summaries = [], []
    for item in args.results:
        label, separator, path = item.partition("=")
        if not separator:
            parser.error(f"--results needs LABEL=PATH, got {item!r}")
        results = json.loads(Path(path).read_text(encoding="utf-8"))
        model_rows = collect(label, results, cohort, excluded, tools, durations)
        rows += model_rows
        summaries.append(summarise(model_rows))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_request.csv", rows)
    write_csv(args.output_dir / "summary.csv", summaries)
    (args.output_dir / "table.tex").write_text(latex_table(summaries), encoding="utf-8")
    for row in summaries:
        print(row)


if __name__ == "__main__":
    main()
