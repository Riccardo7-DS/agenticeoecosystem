"""E1 - prompt ablation on E0 prompt set P2 (structured supervisor, structured VLM):
which part of the prompt drives the agents' decisions.

    scenario     what is removed
    full         nothing (P2, prompt version v4: see below)
    no_tle       the TLE agent. The supervisor gets probe_datacube instead: it names a
                 satellite and the time it expects that satellite over the AOI, and only
                 learns whether the datacube has an image within PROBE_TOLERANCE of it.
                 It must work out the next acquisitions from its own orbit knowledge.
    no_reading   every reading guide: the VLM's wildfire knowledge and per-composite
                 "How to read" line, the feature lists in the supervisor's STEP 1/3, the
                 change-request examples and the TLE agent's day/night imaging hint.
    no_matrix    the satellite capability matrix: the supervisor's matrix block (with
                 the platform codes) and references to it, and the VLM's capability row.

Everything else - cubes, tools, Bayesian updater, budgets, nudges - is E0's: this module
imports multi_agent_alert_e0 with FIRE_ALERT_PROMPT_SET=P2 and only rewrites its prompts,
VLM context and supervisor tools (see _apply). Each text edit must match exactly once, so
a change to the E0 prompts fails here instead of silently running a different ablation.

v4 = E0 v3 minus the last paragraph of _VLM_WILDFIRE_KNOWLEDGE ("a burn scar ... IS a
positive wildfire finding"), which contradicts the active-fire objective of v2/v3; it is
dropped in every scenario so that no_reading removes guidance, not a contradiction.

    FIRE_ALERT_EVENT=EMSR527_6 FIRE_ALERT_E1_SCENARIO=no_tle FIRE_ALERT_LOG_DIR=experiments/E1/EMSR527_6/no_tle \\
        uv run python src/agenticeoecosystem/agents/multi_agent_alert_e1.py
    uv run python src/agenticeoecosystem/agents/multi_agent_alert_e1.py --render DIR   # write all 4 prompt sets
"""
import asyncio
import functools
import json
import os
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

os.environ["FIRE_ALERT_PROMPT_SET"] = "P2"   # the full prompt; must be set before e0 builds its agents
from agenticeoecosystem.agents import multi_agent_alert_e0 as e0  # noqa: E402
from agenticeoecosystem.agents import multi_agent_alert_steps as steps  # noqa: E402
from agenticeoecosystem.agents.multi_agent_alert import TIME_FORMAT, Acquisition  # noqa: E402
from agenticeoecosystem.agents.subagents.sub_agent_vlm import _VLM_WILDFIRE_KNOWLEDGE  # noqa: E402

SCENARIOS = ("full", "no_tle", "no_reading", "no_matrix")
SCENARIO = os.environ.get("FIRE_ALERT_E1_SCENARIO", "full").strip().lower()
if SCENARIO not in SCENARIOS:
    raise ValueError(f"FIRE_ALERT_E1_SCENARIO must be one of {SCENARIOS}, got '{SCENARIO}'")
PROMPT_VERSION = "v4"

PROBE_TOLERANCE = timedelta(minutes=30)   # a probe hits images acquired this close to the guessed time
PROBE_TOLERANCE_MIN = round(PROBE_TOLERANCE.total_seconds() / 60)
PROBE_BUDGET = 30                         # valid probes (hits and misses) allowed per run
GEO_COMPOSITES = {"msg_ir39", "msg_natcol", "fci_ir38", "fci_natcol"}

# Real platform codes the probe accepts, and families that stand for all their members. Whether a
# platform has images in this cube is never revealed except by a hit.
PLATFORM_FAMILIES = {"S2": ("S2A", "S2B", "S2C"), "S3": ("S3A", "S3B"),
                     "MSG": ("MSG1", "MSG2", "MSG3", "MSG4"), "MTG": ("MTI1",),
                     "VIIRS": ("SNPP", "NOAA20", "NOAA21"), "MODIS": ("TERRA", "AQUA"), "LANDSAT": ("L8", "L9")}
PLATFORMS = {code: (code,) for members in PLATFORM_FAMILIES.values() for code in members} | PLATFORM_FAMILIES

LOG_PATH = e0.LOG_PATH.with_name("e1_log.jsonl")
RESULT_PATH = e0.LOG_PATH.with_name("e1_result.json")
PROMPTS_PATH = e0.LOG_PATH.with_name("e1_prompts.txt")


def _edit(text: str, old: str, new: str) -> str:
    """text with its single occurrence of old replaced by new; ValueError unless old occurs exactly once."""
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one occurrence of {old[:80]!r}, found {text.count(old)}")
    return text.replace(old, new)


def _geo_cadence_line() -> str:
    """The UTC times of day at which this cube keeps geostationary images (archive sampling, not orbits)."""
    slots = sorted({a.acquired.strftime("%H:%M") for a in e0.ACQUISITIONS if a.composite in GEO_COMPOSITES})
    if not slots:
        return "The datacube holds no geostationary images for this event."
    return f"Geostationary images are kept in the datacube only at these times of day: {', '.join(slots)} UTC."


# ---------------------------------------------------------------- prompts per scenario

_MATRIX_BLOCK = (f"SATELLITE CAPABILITY MATRIX. {steps._CAPABILITY_LEGEND} Platform codes: {steps.PLATFORM_CODES}.\n"
                 f"{steps._capability_table()}\n\n")
_KNOWLEDGE_V4 = _VLM_WILDFIRE_KNOWLEDGE[:_VLM_WILDFIRE_KNOWLEDGE.index("When you conclude that a burn scar")].rstrip() + "\n"
_VLM_SYSTEM_V4 = _edit(steps._VLM_STEPS_PROMPT, _VLM_WILDFIRE_KNOWLEDGE, _KNOWLEDGE_V4)
_VLM_ROLE_ONLY = _edit(steps._VLM_STEPS_PROMPT, _VLM_WILDFIRE_KNOWLEDGE, "")

SUPERVISOR_EDITS = {
    "no_tle": [
        ("Ask the tle_agent for their contact windows after the image just processed. "
         "With this and the capability matrix, optimise",
         "There is no overpass service: from what you know of each satellite's orbit (local overpass "
         "times, revisit), work out when it will next observe the AOI after the image just processed, "
         "and check with probe_datacube whether that acquisition is in the datacube. With what you "
         "find and the capability matrix, optimise"),
        ("tle_agent (which satellites pass over the AOI after a given image, and the ids of their "
         "images in the datacube).\n",
         f"probe_datacube (whether one satellite has an image of the AOI in the datacube within "
         f"{PROBE_TOLERANCE_MIN} min of a time you give; it predicts no overpasses, so a miss means a "
         f"wrong time or no such image; budget {PROBE_BUDGET} probes per run). {_geo_cadence_line()}\n"),
        ("or an id in images_in_datacube from the tle_agent.", "or an id returned by probe_datacube."),
    ],
    "no_reading": [
        ("select the current modality and type of data, and the features that could be present in "
         "the image (active fire, smoke; a burn scar alone is not evidence of an active fire). If ",
         "select the current modality and type of data. A burn scar alone is not evidence of an "
         "active fire. If "),
        ("List how the features - smoke and the thermal difference - could change in the near "
         "future, and which satellites of the matrix could observe those changes;",
         "List how the fire could evolve in the near future, and which satellites of the matrix "
         "could observe that;"),
    ],
    "no_matrix": [
        ("Considering the satellite capability matrix, select the current modality", "Select the current modality"),
        ("which satellites of the matrix could observe those changes", "which satellites could observe those changes"),
        ("With this and the capability matrix, optimise", "With this, optimise"),
        (_MATRIX_BLOCK, ""),
    ],
}
TLE_EDITS = {"no_reading": [("(sun_zenith_deg above 90 is night: natural-colour images are black then, "
                             "thermal ones still work)", "(sun_zenith_deg above 90 is night)")]}
CHANGE_EDITS = {"no_reading": [("say what changed (a new or grown hot spot, a new plume) and what did not",
                                "say what changed and what did not")]}
INSPECT_DOC_EDITS = {"no_tle": [("or one of the images_in_datacube ids reported by tle_agent.",
                                 "or an id returned by probe_datacube.")]}


def _apply_edits(text: str, edits: list[tuple[str, str]]) -> str:
    """text with every (old, new) edit applied in order (see _edit)."""
    for old, new in edits:
        text = _edit(text, old, new)
    return text


@dataclass(frozen=True)
class ScenarioPrompts:
    """Every prompt text and VLM-context switch of one scenario."""
    supervisor: str
    vlm_system: str
    tle: str
    change_request: str
    inspect_doc: str
    with_guide: bool        # VLM context carries "How to read this composite"
    with_capability: bool   # VLM context carries the sensor's capability-matrix row
    uses_tle: bool          # supervisor has tle_agent (else probe_datacube)


def _sensor_edits() -> list[tuple[str, str]]:
    """With FIRE_ALERT_SENSORS set (modality experiment), name the only sensors of this run before the
    TOOLS block, as multi_agent_alert_steps.py does; unset (every E1 run) changes nothing."""
    if not steps.SENSORS:
        return []
    names = "; ".join(e0.alert.COMPOSITES[k][0] for k in steps.SENSORS)
    return [("\nTOOLS: inspect_image (", f"In this run only these sensors are available: {names}.\n"
             "\nTOOLS: inspect_image (")]


def build_prompts(scenario: str) -> ScenarioPrompts:
    """The prompts of one scenario, built from E0's P2 texts by the edit tables above (pure)."""
    return ScenarioPrompts(
        supervisor=_apply_edits(e0._SUPERVISOR_PROMPT, SUPERVISOR_EDITS.get(scenario, []) + _sensor_edits()),
        vlm_system=_VLM_ROLE_ONLY if scenario == "no_reading" else _VLM_SYSTEM_V4,
        tle=_apply_edits(e0._TLE_PROMPT, TLE_EDITS.get(scenario, [])),
        change_request=_apply_edits(e0.VLM_STRUCTURED_CHANGE_REQUEST, CHANGE_EDITS.get(scenario, [])),
        inspect_doc=_apply_edits(e0.inspect_image.__doc__, INSPECT_DOC_EDITS.get(scenario, [])),
        with_guide=scenario != "no_reading", with_capability=scenario != "no_matrix",
        uses_tle=scenario != "no_tle")


def image_context(acquisition: Acquisition, with_guide: bool, with_capability: bool) -> str:
    """Image metadata for the VLM: sensor, time and AOI, plus the reading guide and capability row
    when asked (both = steps._image_context, which E0's structured VLM gets)."""
    panel = acquisition.panel()
    text = f"Composite: {panel['label']}\nAcquired: {panel['acquired']}\nAOI on this image: {panel['aoi']}\n"
    if with_guide:
        text += f"How to read this composite: {panel['guide']}\n"
    row = steps.COMPOSITE_MATRIX_ROW.get(acquisition.composite)
    if with_capability:
        text += f"Capability of this sensor ({steps._CAPABILITY_LEGEND}):\n{steps._capability_table([row] if row else [])}\n"
    return text


if image_context(e0.FIRST, True, True) != steps._image_context(e0.FIRST):
    raise RuntimeError("image_context(with_guide, with_capability) no longer matches steps._image_context")

# ---------------------------------------------------------------- probe_datacube (no_tle)


@dataclass
class ProbeRecord:
    """One valid probe: what was asked and how far the nearest real acquisition was."""
    platforms: tuple[str, ...]
    hit: bool
    platform_in_cube: bool          # the cube has any later image of these platforms
    nearest_error_min: float | None  # |guess - nearest later acquisition of these platforms| (min)


@dataclass
class ProbeState:
    """The probes of this run (one run per process)."""
    records: list[ProbeRecord] = field(default_factory=list)


PROBES = ProbeState()


def _parse_utc(text: str) -> datetime:
    """'YYYY-MM-DD HH:MM[:SS]' with optional 'T', 'UTC' or 'Z' -> naive UTC datetime; ValueError otherwise."""
    cleaned = text.strip().upper().removesuffix("UTC").removesuffix("Z").strip()
    return datetime.fromisoformat(cleaned).replace(tzinfo=None)


def probe_datacube(satellite: str, time_utc: str) -> dict:
    reference = e0._lookup(e0.STATE.inspected[-1]) if e0.STATE.inspected else e0.FIRST
    code = satellite.strip().upper().replace("-", "").replace(" ", "").replace("_", "")
    if code not in PLATFORMS:
        return e0._error("probe", f"Unknown satellite '{satellite}'. Use a platform code or family: "
                         f"{', '.join(sorted(PLATFORMS))}.", satellite=satellite, time_utc=time_utc)
    try:
        when = _parse_utc(time_utc)
    except ValueError:
        return e0._error("probe", f"time_utc '{time_utc}' is not 'YYYY-MM-DD HH:MM' (UTC).",
                         satellite=satellite, time_utc=time_utc)
    if when < reference.acquired:
        return e0._error("probe", f"Time only moves forward: {time_utc} is before the latest image "
                         f"{reference.id} ({reference.acquired.strftime(TIME_FORMAT)}).",
                         satellite=satellite, time_utc=time_utc)
    if len(PROBES.records) >= PROBE_BUDGET:
        return e0._error("probe", f"The budget of {PROBE_BUDGET} probes is used up: inspect an image "
                         "you already have an id for, or give your final decision.",
                         satellite=satellite, time_utc=time_utc)

    platforms = PLATFORMS[code]
    later = [a for a in e0.ACQUISITIONS if a.satellite in platforms and a.id not in e0.STATE.inspected
             and (a.acquired, a.id) >= (reference.acquired, reference.id)]
    hits = [a for a in later if abs(a.acquired - when) <= PROBE_TOLERANCE]
    nearest_error_min = min((abs(a.acquired - when).total_seconds() / 60 for a in later), default=None)
    PROBES.records.append(ProbeRecord(platforms, bool(hits), bool(later), nearest_error_min))
    e0.STATE.timeline.append("tle")   # a lookup of the next acquisition, so E0's tle_before_next_image stays comparable
    e0._log({"stage": "probe", "satellite": code, "time_utc": when.strftime(TIME_FORMAT),
             "hits": [a.id for a in hits], "nearest_error_min": nearest_error_min,
             "probes_used": len(PROBES.records)})
    probes_left = PROBE_BUDGET - len(PROBES.records)
    if not hits:
        return {"images": [], "probes_left": probes_left,
                "note": f"no image of {code} within {PROBE_TOLERANCE_MIN} min of {when.strftime(TIME_FORMAT)}"}
    return {"images": [{"image_id": a.id, "sensor": a.label, "acquired_utc": a.acquired.strftime(TIME_FORMAT)}
                       for a in hits], "probes_left": probes_left}


probe_datacube.__doc__ = f"""Check whether the datacube holds an image of the AOI from one satellite near a time you give.

    There is no overpass prediction: choose the time from what you know of the satellite's
    orbit. Every valid call uses one probe of the run's budget of {PROBE_BUDGET}.

    Args:
        satellite: A platform code (e.g. S3A, S2B, MSG4, MTI1, SNPP) or a family
            ({', '.join(PLATFORM_FAMILIES)}).
        time_utc: When you expect that satellite to observe the AOI, "YYYY-MM-DD HH:MM" UTC,
            not earlier than the latest inspected image.

    Returns:
        dict with `images` (every image of that satellite acquired within {PROBE_TOLERANCE_MIN} min of
        time_utc: image_id, sensor, acquired_utc; empty on a miss) and probes_left; or `error`
        for an invalid call or when the budget is used up.
    """


def _probe_metrics() -> dict:
    """How well the supervisor predicted acquisitions without the TLE agent (no_tle only)."""
    records = PROBES.records
    errors = [r.nearest_error_min for r in records if r.nearest_error_min is not None]
    return {"probes_used": len(records), "probe_hits": sum(r.hit for r in records),
            "probe_hit_rate": round(sum(r.hit for r in records) / len(records), 3) if records else None,
            "probes_absent_platform": sum(not r.platform_in_cube for r in records),
            "median_probe_error_min": round(statistics.median(errors), 1) if errors else None}

# ---------------------------------------------------------------- wiring and run


def _apply(prompts: ScenarioPrompts) -> None:
    """Point E0's agents, VLM context and log paths at this scenario. E0 reads every one of these at
    call time, so overriding them here is enough; nothing else of E0 changes."""
    e0.supervisor.instruction = e0._SUPERVISOR_PROMPT = prompts.supervisor
    e0.vlm_agent.instruction = prompts.vlm_system
    e0.tle_agent.instruction = prompts.tle
    e0.VLM_STRUCTURED_CHANGE_REQUEST = prompts.change_request
    e0._vlm_context = functools.partial(image_context, with_guide=prompts.with_guide,
                                        with_capability=prompts.with_capability)
    e0.PROMPT_VERSION = PROMPT_VERSION
    e0.LOG_PATH, e0.RESULT_PATH = LOG_PATH, RESULT_PATH
    if prompts.uses_tle:
        return

    @functools.wraps(e0.inspect_image)
    async def inspect_image(image_id: str) -> dict:
        return await e0.inspect_image(image_id)
    inspect_image.__doc__ = prompts.inspect_doc   # ADK shows the docstring to the supervisor: no tle_agent in it
    e0.supervisor.tools = [inspect_image, e0.compare_images, e0.update_belief, probe_datacube]


def render_prompts(prompts: ScenarioPrompts, scenario: str) -> str:
    """Every text one scenario's agents see, with a sample VLM context, for review."""
    sections = {"SUPERVISOR": prompts.supervisor, "VLM SYSTEM": prompts.vlm_system,
                "VLM CONTEXT (first image)": image_context(e0.FIRST, prompts.with_guide, prompts.with_capability),
                "VLM INSPECT REQUEST": e0.VLM_STRUCTURED_REQUEST, "VLM CHANGE REQUEST": prompts.change_request,
                "TLE AGENT": prompts.tle if prompts.uses_tle else "(no TLE agent in this scenario)",
                "PROBE TOOL DOC": "(not available)" if prompts.uses_tle else probe_datacube.__doc__,
                "INSPECT TOOL DOC": prompts.inspect_doc}
    return f"#### {scenario} ({e0.alert.EVENT_ID}, {PROMPT_VERSION})\n\n" + "\n".join(
        f"=== {title}\n{text}\n" for title, text in sections.items())


async def run_e1_task() -> dict:
    """One E0 investigation under this scenario's prompts; adds the scenario (and probe metrics for
    no_tle) to the result, which is written to RESULT_PATH."""
    prompts = build_prompts(SCENARIO)
    _apply(prompts)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROMPTS_PATH.write_text(render_prompts(prompts, SCENARIO))
    result = {"scenario": SCENARIO, **await e0.run_e0_task()}
    if not prompts.uses_tle:
        result.update(_probe_metrics())
    RESULT_PATH.write_text(json.dumps(result, indent=2, default=str))
    print(f"E1 {SCENARIO}: stop {result['stop_reason']}  (result: {RESULT_PATH})", flush=True)
    return result


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--render":
        out_dir = Path(sys.argv[2])
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in SCENARIOS:
            (out_dir / f"{name}.txt").write_text(render_prompts(build_prompts(name), name))
        print(f"wrote {len(SCENARIOS)} prompt sets to {out_dir}")
    else:
        asyncio.run(run_e1_task())
