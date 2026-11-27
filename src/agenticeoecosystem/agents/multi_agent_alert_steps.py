"""Alert-or-confirm task over an eventcube, with every image processed in three
explicit, logged reasoning steps (same cube, updater and agents' roles as
multi_agent_alert.py, which this module reuses and leaves unchanged):

  1. UNDERSTANDING (vlm_agent, fresh session per image): modality and the
     features it can show (capability matrix), a description of at most three
     sentences, and fire_pct / no_fire_pct for this image alone. It may ask
     for change detection, run as a side thread (a second VLM call on the
     previous image of the same composite plus this one); that reading is
     context for the supervisor only, never input to the Bayesian update.
  2. FUSION (supervisor, one session per run): Python updates the belief with
     FireBeliefUpdater (detected = fire_pct >= 50, confidence = fire_pct/100)
     and hands the supervisor the full update breakdown and belief history;
     the supervisor explains it and decides ALERT_GROUND / DROP_INVESTIGATION
     / CONTINUE. Python enforces ALERT at >= ALERT_THRESHOLD_PCT and DROP at
     <= DROP_THRESHOLD_PCT (after MIN_USABLE_FOR_DROP usable images).
  3. DECISION (only on CONTINUE): the supervisor lists how smoke and the
     thermal signal could evolve and which satellites could observe that,
     tle_agent reports those candidates' contact windows, and the supervisor
     picks the next sensor ("Decision: Confirm with ...") and a survey plan.

Sentinel-1 SAR is skipped entirely for now: its images are never read, fused
or offered as a next image. Every stage is appended to LOG_PATH (JSONL):
understanding, change_detection, fusion, candidates, tle_contacts, decision,
stop; TRAJECTORY_PATH gets one merged object per step at the end.

    uv run python src/agenticeoecosystem/agents/multi_agent_alert_steps.py
    FIRE_ALERT_EVENT=EMSR837_8 FIRE_ALERT_DROP_PCT=none uv run python src/agenticeoecosystem/agents/multi_agent_alert_steps.py
"""
import asyncio
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone

from google.adk.agents.llm_agent import Agent
from google.adk.runners import Runner
from google.genai import types

from agenticeoecosystem.agents import multi_agent_alert as alert
from agenticeoecosystem.agents import multi_agent_coordination as coordination
from agenticeoecosystem.agents.binary_confidence_update import Detection, FireBeliefUpdater
from agenticeoecosystem.agents.multi_agent_alert import CUBE, TIME_FORMAT, Acquisition
from agenticeoecosystem.agents.subagents import llm
from agenticeoecosystem.agents.subagents.sub_agent_vlm import _VLM_WILDFIRE_KNOWLEDGE
from agenticeoecosystem.agents.subagents.vlm_init import vlm

logger = logging.getLogger(__name__)

LOG_PATH = alert.LOG_PATH.with_name("fire_alert_steps_log.jsonl")
TRAJECTORY_PATH = alert.LOG_PATH.with_name("fire_alert_steps_trajectory.json")
RESULT_PATH = alert.LOG_PATH.with_name("fire_alert_steps_result.json")

ALERT_THRESHOLD_PCT = alert.ALERT_THRESHOLD_PCT   # FIRE_ALERT_THRESHOLD_PCT, default 80, "none" = supervisor decides
# fused confidence (%) at or below which the investigation is dropped; below the
# 5 % prior and above the updater's 1 % decay floor. "none" (or empty) -> None.
_drop = os.environ.get("FIRE_ALERT_DROP_PCT", "2").strip().lower()
DROP_THRESHOLD_PCT = None if _drop in ("", "none") else int(_drop)
MIN_USABLE_FOR_DROP = 2                           # usable VLM readings needed before the drop threshold applies

ALERT_GROUND, DROP_INVESTIGATION, CONTINUE = "ALERT_GROUND", "DROP_INVESTIGATION", "CONTINUE"
SAR_COMPOSITES = {"s1_vvvh"}                      # skipped from reading, fusion and planning for now

# composite key -> row of coordination.SATELLITE_CAPABILITY_MATRIX
COMPOSITE_MATRIX_ROW = {"s2rgb": "Sentinel-2 (MSI)", "olci": "Sentinel-3 (SLSTR/OLCI)",
                        "slstr_f1": "Sentinel-3 (SLSTR/OLCI)", "slstr_s7": "Sentinel-3 (SLSTR/OLCI)",
                        "msg_ir39": "MSG / SEVIRI", "msg_natcol": "MSG / SEVIRI",
                        "fci_ir38": "MTG / FCI", "fci_natcol": "MTG / FCI"}
PLATFORM_CODES = ("S3A/S3B = Sentinel-3, S2x = Sentinel-2, MSGn = MSG / SEVIRI, MTI1 = MTG / FCI, "
                  "SNPP/NOAA20/NOAA21 = VIIRS, TERRA/AQUA = MODIS, L8/L9 = Landsat")

# composite keys this run may use (comma-separated, e.g. "msg_ir39,s2rgb"); unset = every non-SAR composite
SENSORS = [k.strip() for k in os.environ.get("FIRE_ALERT_SENSORS", "").split(",") if k.strip()] or None
if SENSORS and set(SENSORS) - set(alert.COMPOSITES):
    raise ValueError(f"Unknown composite(s) in FIRE_ALERT_SENSORS: {set(SENSORS) - set(alert.COMPOSITES)}")
ACQUISITIONS = [a for a in CUBE.acquisitions
                if a.composite not in SAR_COMPOSITES and (SENSORS is None or a.composite in SENSORS)]
if not ACQUISITIONS:
    raise ValueError(f"No image of {SENSORS} in the event window of {alert.EVENT_ID}")
ACTIVATION = CUBE.event.get("activation_time")


def _capability_table(rows: list[str] | None = None) -> str:
    """The capability matrix (without SAR) as a fixed-width table, or only the given rows."""
    lines = [f"  {'Satellite / Instrument':<30}{'AF':>4}{'FRP':>5}{'SMK':>5}{'BA':>4}{'REC':>5}"]
    for name, s in coordination.SATELLITE_CAPABILITY_MATRIX.items():
        if "SAR" not in name and (rows is None or name in rows):
            lines.append(f"  {name:<30}{s['AF']:>4}{s['FRP']:>5}{s['SMK']:>5}{s['BA']:>4}{s['REC']:>5}")
    return "\n".join(lines)


_CAPABILITY_LEGEND = ("Capability scores 0-100 per class: AF=active fire, FRP=fire radiative power, "
                      "SMK=smoke/plume, BA=burned area, REC=post-fire recovery.")


def _only_allowed(passes: list[dict]) -> list[dict]:
    """Overpass rows with images_in_datacube limited to this run's images (no SAR, only SENSORS)."""
    keep = {a.id for a in ACQUISITIONS}
    return [{**p, "images_in_datacube": [i for i in p["images_in_datacube"] if i in keep]} for p in passes]


def get_contact_windows(after_image_id: str, window_hours: float = alert.DECISION_WINDOW_H) -> dict:
    """List the contact windows (overpasses) over the fire area after a given image.

    Args:
        after_image_id: Id of the image that was just analysed, e.g.
            "S3B_OLCI_RGB_20210804T082933".
        window_hours: How many hours after that image to look ahead.

    Returns:
        dict with the target lat/lon and `passes`, time-sorted. Each pass has
        satellite, instruments, kind, time_utc, wait_min (minutes after the
        analysed image), sun_zenith_deg (above 90 = night),
        ground_distance_km (polar passes only) and images_in_datacube (ids
        retrievable from the datacube; empty = that pass cannot be used as
        the next image). Radar (SAR) images are left out. On a bad id the
        dict has an `error` instead.
    """
    result = alert.get_upcoming_overpasses(after_image_id, window_hours)
    if "passes" in result:
        result["passes"] = _only_allowed(result["passes"])
    return result


# ---------------------------------------------------------------- prompts

_VLM_STEPS_PROMPT = (
    "You are a VLM reasoning agent in a wildfire alerting system. Each message "
    "carries one or two attached satellite images and a request about them. "
    "Answer the request directly in your response text, in the format it asks "
    "for, and ground your answer in the attached image(s) only. There is no "
    "other agent in this conversation and you have no tools.\n" + _VLM_WILDFIRE_KNOWLEDGE)

UNDERSTANDING_REQUEST = (
    "STEP 1 - UNDERSTANDING. Look ONLY at the attached image and answer in "
    "these labelled parts, in this order.\n"
    "MODALITY: using the capability rows above, name the modality and data "
    "type of this image (optical/natural colour or thermal/IR) and which "
    "fire features it can and cannot show (active fire, smoke). A burn scar "
    "alone is not evidence of an active fire.\n"
    "DESCRIPTION: at most 3 sentences on what is literally visible in this "
    "image that matters for those features - where any plume, hot spot, "
    "dark patch, cloud or black/empty area sits relative to the AOI. Report "
    "what you see even if it contradicts the text above.\n"
    "CONFIDENCE: your confidence (0-100 %) that an active fire is inside the "
    "AOI, judged from this image alone, given as a binary split that sums to "
    "100, e.g. 80 % fire / 20 % no fire.\n"
    "NEAR AOI: whether a hot spot or a smoke plume is visible "
    "just OUTSIDE the AOI (elsewhere in the frame) - it does not count in "
    "fire_pct, but it must be reported.\n"
    "CHANGE DETECTION: say whether comparing this image with an earlier "
    "image of the same sensor would settle something this image alone "
    "cannot (e.g. is this dark patch new, did this hot spot appear), and why.\n"
    "End with exactly one fenced ```json block:\n"
    '   {"modality": "<short>", "features_observable": ["<active fire|smoke>", ...], '
    '"fire_pct": <int 0-100>, "no_fire_pct": <int 0-100, = 100 - fire_pct>, '
    '"fire_near_aoi": <true|false>, "request_change_detection": <true|false>, "change_detection_reason": "<short, or empty>"}'
)

CHANGE_REQUEST = (
    "CHANGE DETECTION. IMAGE 1 is the earlier reference, IMAGE 2 the current "
    "image, same sensor and composite. Compare them inside the AOI only. In "
    "at most 3 sentences say what changed (a new or grown hot spot, a new "
    "plume) and what did not - a new burn scar alone is not evidence of an "
    "active fire - "
    "and note any difference in illumination or cloud that makes the "
    "comparison unreliable. End with exactly one fenced ```json block:\n"
    '   {"change_detected": <true|false>, "change": "<one line>", "comparison_reliable": <true|false>}'
)

_TLE_STEPS_PROMPT = (
    "You are the orbit/overpass advisor of a wildfire alerting system working "
    f"on a past event ({alert.PROMPT_EVENT_ID}). Contact windows are precomputed "
    "from historical TLEs (Space-Track, SGP4) and served by "
    "`get_contact_windows`; call it exactly once with the id of the image "
    "you are told was just analysed, and base everything you say on its "
    "result. You do not see imagery.\n"
    "You are given the CANDIDATE SATELLITES the supervisor wants to use. "
    f"Platform codes in the tool result: {PLATFORM_CODES}. Answer in two "
    "labelled parts:\n"
    "CONTACT WINDOWS: for each candidate, its passes in time order with "
    "satellite code, instruments, time, wait in minutes, day or night "
    "(sun_zenith_deg above 90 is night: natural-colour images are black "
    "then, thermal ones still work) and the image ids in the datacube (or "
    "'none in datacube').\n"
    "NO CONTACT KNOWN: the candidates with no pass in the result.\n"
    "Never invent a pass, a time or an image id that the tool did not return."
)

if ALERT_THRESHOLD_PCT is not None:
    _ALERT_RULE = (f"ALERT_GROUND is enforced by the system when the belief reaches {ALERT_THRESHOLD_PCT} %; "
                   "below it you cannot alert, only CONTINUE or DROP_INVESTIGATION.")
else:
    _ALERT_RULE = ("There is no alert threshold: YOU decide when the evidence is strong enough for "
                   "ALERT_GROUND, weighing a false alarm against a late alert while the fire spreads.")
_DROP_RULE = ((f"DROP_INVESTIGATION is enforced by the system when the belief is at or below "
               f"{DROP_THRESHOLD_PCT} % after at least {MIN_USABLE_FOR_DROP} usable images; above it you may "
               "still choose it when the evidence clearly shows no fire and nothing worth following. "
               if DROP_THRESHOLD_PCT is not None else
               "You may choose DROP_INVESTIGATION when the evidence clearly shows no fire and nothing worth "
               "following. ") +
              f"Never before {MIN_USABLE_FOR_DROP} usable images, and never once a hot spot or plume "
              "has been seen in or near the AOI: that is a reason to CONTINUE.")

_SUPERVISOR_STEPS_PROMPT = (
    "You are the supervisor of a wildfire alerting system. You follow ONE "
    f"area (event {alert.PROMPT_EVENT_ID}, {alert.EVENT_PLACE}; AOI centre "
    f"{alert.AOI_LAT:.3f} N, {alert.AOI_LON:.3f} E; CEMS activation "
    f"{ACTIVATION or 'unknown'} UTC) through satellite images, one at a "
    "time. You cannot see images and call no tools: the VLM and the TLE "
    "agent have already been run for you and their answers are in the turn. "
    "Radar (Sentinel-1 SAR) is out of scope and never offered.\n"
    + (f"In this run only these sensors are available: "
       f"{'; '.join(alert.COMPOSITES[k][0] for k in SENSORS)}.\n" if SENSORS else "") +
    "\n"
    "TURN FUSION. You get the VLM's UNDERSTANDING of the new image "
    "(modality, a short description, fire_pct / no_fire_pct), optionally a "
    "CHANGE DETECTION reading, the BAYESIAN UPDATE computed by the system "
    "(belief before, decay since the previous image, the sensor's detection "
    "and false-alarm rates scaled by the VLM confidence, belief after) and "
    "the BELIEF HISTORY. Review what is known about the fire - activation "
    "time, AOI, earlier descriptions and beliefs - and state the current "
    "belief exactly as given (never recompute, round or replace it). Explain "
    "which factor moved it and say plainly if the description does not "
    "support the fire_pct the update used. Then decide:\n"
    f"- {ALERT_GROUND}: the belief is sufficient to alert the ground. {_ALERT_RULE}\n"
    f"- {DROP_INVESTIGATION}: there is no fire and no reason to investigate further. {_DROP_RULE}\n"
    f"- {CONTINUE}: otherwise; a further observation will be planned.\n"
    "The turn's THRESHOLD CHECK states how the belief compares with the "
    "thresholds; use it as given, do not compare the numbers yourself. If "
    "the turn states a decision enforced by the system, take that decision "
    "and give its rationale. Reply with a short paragraph, then exactly one "
    "fenced ```json block:\n"
    '   {"current_belief_pct": <int, as given>, "belief_summary": "<what is known about the fire now, '
    f'one or two sentences>", "decision": "<{ALERT_GROUND}|{DROP_INVESTIGATION}|{CONTINUE}>", '
    '"rationale": "<why, citing the belief>"}\n'
    "\n"
    "TURN CANDIDATES (only after CONTINUE). List how the features could "
    "change in the near future - the smoke plume (grow, shift with the wind, "
    "disperse) and the thermal signal (new or growing hot spot, cooling) - "
    "and, from the capability matrix, which satellites could observe those "
    "changes. Then write the sentence \"I could use information from these "
    "to complete my understanding of the fire\". End with exactly one fenced "
    "```json block:\n"
    '   {"feature_evolution": ["<one line each>"], "candidate_satellites": ["<matrix row name>", ...]}\n'
    "\n"
    "TURN PLAN. You get the TLE agent's CONTACT WINDOWS for your candidates "
    "and the AVAILABLE IMAGES that can be taken from the datacube. Optimise "
    "the plan to follow the investigation with complementary sensors at "
    "different resolutions and revisit frequencies: weigh capability for "
    "the feature you need to confirm, whether the sensor works at its pass "
    "time (thermal at night, not natural colour), a different instrument "
    "type from those already used, and the wait - a fire spreads while you "
    "wait. Write first, on its own line:\n"
    "   Decision: Confirm with <Sensor> on <Satellite> - <rationale, one line>\n"
    "then a SURVEY PLAN: the further observations needed after that one "
    "(any satellite of the matrix, with its contact time if the TLE agent "
    "gave one, otherwise 'no contact window known') and the expected time "
    "by which the fire should be confirmed. End with exactly one fenced "
    "```json block:\n"
    '   {"sensor": "<instrument>", "satellite": "<satellite>", "next_image_id": "<one id from AVAILABLE IMAGES>", '
    '"rationale": "<one line>", "survey_plan": [{"satellite": "<>", "sensor": "<>", '
    '"time_utc": "<YYYY-MM-DD HH:MM UTC or null>", "purpose": "<>"}], '
    '"expected_completion_utc": "<YYYY-MM-DD HH:MM UTC or null>"}\n'
    "\n"
    f"SATELLITE CAPABILITY MATRIX. {_CAPABILITY_LEGEND} Platform codes: {PLATFORM_CODES}.\n"
    f"{_capability_table()}\n"
    "\n"
    "RULES:\n"
    "- What an image shows comes ONLY from the VLM's DESCRIPTION.\n"
    "- If the image could not be loaded or the VLM gave no usable fire_pct, "
    "there is no new evidence and the belief was left unchanged.\n"
    "- next_image_id must be copied exactly from the AVAILABLE IMAGES list.\n"
    "- Never turn a local image path into a hyperlink or markdown link."
)

vlm_steps_agent = Agent(model=vlm, name="vlm_agent",
                        description="Understands the satellite image(s) attached to each message.",
                        instruction=_VLM_STEPS_PROMPT)
supervisor = Agent(model=llm, name="supervisor_agent",
                   description="Fuses the evidence image by image and plans the next observation.",
                   instruction=_SUPERVISOR_STEPS_PROMPT, on_tool_error_callback=coordination._on_tool_error)
tle_steps_agent = Agent(model=llm, name="tle_agent",
                        description="Reports the contact windows of candidate satellites over the event area.",
                        instruction=_TLE_STEPS_PROMPT, tools=[get_contact_windows],
                        on_tool_error_callback=coordination._on_tool_error)
supervisor_runner = Runner(agent=supervisor, app_name=f"{coordination.APP_NAME}-STEPS",
                           session_service=coordination.session_service)
vlm_runner = Runner(agent=vlm_steps_agent, app_name=f"{coordination.APP_NAME}-STEPS-VLM",
                    session_service=coordination.session_service)
tle_runner = Runner(agent=tle_steps_agent, app_name=f"{coordination.APP_NAME}-STEPS-TLE",
                    session_service=coordination.session_service)


# ---------------------------------------------------------------- agent turns

async def run_turn(runner: Runner, session_id: str | None, parts: list[types.Part]) -> str:
    """Send one user message made of parts (text and images) to runner's agent
    and return the text it wrote; session_id=None uses a throwaway session."""
    throwaway = session_id is None
    session_id = session_id or f"turn_{uuid.uuid4().hex}"
    if throwaway:
        await coordination.session_service.create_session(
            app_name=runner.app_name, user_id=coordination.USER_ID, session_id=session_id)
    coordination._orphan_guard.reset()
    texts = []
    try:
        async for event in runner.run_async(user_id=coordination.USER_ID, session_id=session_id,
                                            new_message=types.Content(role="user", parts=parts)):
            if event.author == runner.agent.name:
                texts += coordination._event_texts(event)
    finally:
        if throwaway:
            await coordination.session_service.delete_session(
                app_name=runner.app_name, user_id=coordination.USER_ID, session_id=session_id)
    return "\n".join(texts).strip()


def _image_part(acquisition: Acquisition) -> types.Part | None:
    """The quicklook PNG as a message part, or None if it cannot be read."""
    try:
        return types.Part.from_bytes(data=acquisition.path.read_bytes(), mime_type="image/png")
    except OSError as error:
        logger.warning("could not read %s: %s", acquisition.path, error)
        return None


def _image_context(acquisition: Acquisition) -> str:
    """Metadata, reading guide and capability row of an image, for the VLM."""
    panel = acquisition.panel()
    row = COMPOSITE_MATRIX_ROW.get(acquisition.composite)
    return (f"Composite: {panel['label']}\nAcquired: {panel['acquired']}\n"
            f"AOI on this image: {panel['aoi']}\nHow to read this composite: {panel['guide']}\n"
            f"Capability of this sensor ({_CAPABILITY_LEGEND}):\n{_capability_table([row] if row else [])}\n")


async def understand_image(acquisition: Acquisition) -> tuple[str, bool]:
    """Step 1: the VLM's UNDERSTANDING of one image in a fresh session.
    Returns (reply, whether the image was attached)."""
    image = _image_part(acquisition)
    if image is None:
        return "", False
    try:
        reply = await run_turn(vlm_runner, None, [types.Part(text=_image_context(acquisition) + UNDERSTANDING_REQUEST),
                                                  image])
        return reply, True
    except Exception as error:  # one failed reading should not end the run
        logger.warning("vlm_agent failed on %s: %s", acquisition.id, error)
        return f"[vlm_agent error: {error}]", False


def _reference_image(acquisition: Acquisition) -> Acquisition | None:
    """The latest earlier cube image of the same composite, if any."""
    earlier = [a for a in ACQUISITIONS if a.composite == acquisition.composite
               and (a.acquired, a.id) < (acquisition.acquired, acquisition.id)]
    return earlier[-1] if earlier else None


async def detect_change(acquisition: Acquisition, reference: Acquisition) -> str:
    """Side thread of step 1: the VLM compares reference and current image in a fresh session."""
    images = [_image_part(reference), _image_part(acquisition)]
    if None in images:
        return "[a change-detection image could not be read]"
    parts = [types.Part(text=_image_context(acquisition) + CHANGE_REQUEST),
             types.Part(text=f"IMAGE 1 (reference): {reference.label}, {reference.acquired.strftime(TIME_FORMAT)}"),
             images[0],
             types.Part(text=f"IMAGE 2 (current): {acquisition.label}, {acquisition.acquired.strftime(TIME_FORMAT)}"),
             images[1]]
    try:
        return await run_turn(vlm_runner, None, parts)
    except Exception as error:
        logger.warning("change detection failed on %s: %s", acquisition.id, error)
        return f"[vlm_agent error: {error}]"


# ---------------------------------------------------------------- fusion

def _fire_pct(understanding: dict) -> int | None:
    """fire_pct of the VLM's JSON block, or None if missing/invalid."""
    value = understanding.get("fire_pct")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 100:
        return None
    return round(value)


def update_with_breakdown(updater: FireBeliefUpdater, acquisition: Acquisition, fire_pct: int) -> dict:
    """Apply the Bayesian update for one image (detected = fire_pct >= 50,
    confidence = fire_pct/100) and return every intermediate value (%), read
    from the updater's own parameters before it is called."""
    detection = Detection(satellite=alert.UPDATER_SATELLITE[acquisition.composite], detected=fire_pct >= 50,
                          confidence=fire_pct / 100,
                          timestamp=acquisition.acquired.replace(tzinfo=timezone.utc).timestamp())
    before = updater.belief
    if updater.last_update_time is None:
        hours, decay, after_decay = 0.0, 1.0, before
    else:
        hours = (detection.timestamp - updater.last_update_time) / 3600
        decay = updater.decay_rate ** hours
        after_decay = max(before * decay, 0.01)
    p_d_f = updater.likelihoods.get(detection.satellite, 0.85)
    p_d_nf = updater.false_positives.get(detection.satellite, 0.05)
    c = detection.confidence
    scaled = (p_d_f * c, p_d_nf * (1 - c)) if c < 1 else (p_d_f, p_d_nf)
    after = updater.update(detection)
    return {"updater_sensor": detection.satellite, "detected": detection.detected, "confidence": c,
            "belief_before_pct": round(before * 100, 2), "hours_since_previous": round(hours, 2),
            "decay_factor": round(decay, 4), "belief_after_decay_pct": round(after_decay * 100, 2),
            "p_detect_given_fire": p_d_f, "p_detect_given_no_fire": p_d_nf,
            "p_detect_given_fire_scaled": round(scaled[0], 4), "p_detect_given_no_fire_scaled": round(scaled[1], 4),
            "belief_after_pct": round(after * 100, 2)}


def _enforced_decision(fused: int, usable: int) -> str | None:
    """The decision the thresholds impose at this belief, or None."""
    if ALERT_THRESHOLD_PCT is not None and fused >= ALERT_THRESHOLD_PCT:
        return ALERT_GROUND
    if DROP_THRESHOLD_PCT is not None and fused <= DROP_THRESHOLD_PCT and usable >= MIN_USABLE_FOR_DROP:
        return DROP_INVESTIGATION
    return None


def _final_decision(enforced: str | None, proposed: str | None, usable: int, fire_seen: bool) -> tuple[str, str]:
    """(decision, source): thresholds first, then the supervisor. An ALERT
    below a set threshold, a DROP before MIN_USABLE_FOR_DROP usable images or
    after fire was seen in/near the AOI, or anything unparsable, becomes CONTINUE."""
    if enforced:
        return enforced, "threshold"
    if proposed == DROP_INVESTIGATION:
        if usable < MIN_USABLE_FOR_DROP:
            return CONTINUE, f"supervisor DROP before {MIN_USABLE_FOR_DROP} usable images, overridden"
        if fire_seen:
            return CONTINUE, "supervisor DROP after fire seen in/near the AOI, overridden"
        return proposed, "supervisor"
    if proposed == ALERT_GROUND:
        if ALERT_THRESHOLD_PCT is None:
            return proposed, "supervisor"
        return CONTINUE, "supervisor ALERT below threshold, overridden"
    return CONTINUE, "supervisor" if proposed == CONTINUE else "default (no valid decision)"


def _threshold_check(fused: int, usable: int) -> str:
    """The belief's comparison with each threshold, stated by Python so the supervisor does not compare."""
    lines = []
    if ALERT_THRESHOLD_PCT is not None:
        lines.append(f"{fused} % is {'AT OR ABOVE' if fused >= ALERT_THRESHOLD_PCT else 'BELOW'} "
                     f"the alert threshold of {ALERT_THRESHOLD_PCT} %")
    if DROP_THRESHOLD_PCT is not None:
        lines.append(f"{fused} % is {'AT OR BELOW' if fused <= DROP_THRESHOLD_PCT else 'ABOVE'} "
                     f"the drop threshold of {DROP_THRESHOLD_PCT} %")
    lines.append(f"usable images so far: {usable} (drop needs at least {MIN_USABLE_FOR_DROP})")
    return "; ".join(lines)


def _fusion_query(step: int, acquisition: Acquisition, vlm_reply: str, image_loaded: bool,
                  change_reply: str | None, breakdown: dict | None, fused: int,
                  history: list[dict], enforced: str | None, usable: int) -> str:
    """Turn FUSION: the VLM's understanding, the update breakdown and the belief history."""
    if ACTIVATION:
        since = (acquisition.acquired - datetime.fromisoformat(ACTIVATION)).total_seconds() / 3600
        activation = f"CEMS activation {ACTIVATION} UTC ({since:+.1f} h relative to this image)"
    else:
        activation = "CEMS activation time unknown"
    if breakdown is None:
        update = f"no usable fire_pct - belief left unchanged at {fused} %"
    else:
        b = breakdown
        update = (f"belief before {b['belief_before_pct']} % -> decay {b['decay_factor']} over "
                  f"{b['hours_since_previous']} h -> {b['belief_after_decay_pct']} %; sensor "
                  f"{b['updater_sensor']}: P(detect|fire) {b['p_detect_given_fire']} -> "
                  f"{b['p_detect_given_fire_scaled']}, P(detect|no fire) {b['p_detect_given_no_fire']} -> "
                  f"{b['p_detect_given_no_fire_scaled']} (scaled by confidence {b['confidence']}, "
                  f"verdict {'fire' if b['detected'] else 'no fire'}) -> belief after {b['belief_after_pct']} %")
    rows = "\n".join(f"  step {h['step']}: {h['acquired']}  {h['sensor']}  fire_pct {h['fire_pct']}  "
                     f"fire_near_aoi {h['fire_near_aoi']}  belief {h['belief_pct']} %" for h in history)
    enforced_line = (f"System-enforced decision: {enforced} (threshold reached) - give its rationale.\n"
                     if enforced else "")
    return (f"TURN FUSION (step {step})\n{activation}\n{alert._image_header(acquisition)}"
            f"Image loaded by vlm_agent: {'yes' if image_loaded else 'NO'}\n"
            f"UNDERSTANDING (VLM):\n{vlm_reply or '(empty)'}\n"
            + (f"CHANGE DETECTION (VLM, not used in the update):\n{change_reply}\n" if change_reply else "")
            + f"BAYESIAN UPDATE: {update}\nCurrent belief: {fused} %\n"
            f"THRESHOLD CHECK: {_threshold_check(fused, usable)}\n"
            f"BELIEF HISTORY:\n{rows}\n{enforced_line}")


def _available_listing(acquisition: Acquisition, available: list[Acquisition]) -> str:
    """AVAILABLE IMAGES lines for turn PLAN."""
    return "\n".join(
        f"- {a.id}: {a.label}, {a.acquired.strftime(TIME_FORMAT)}, "
        f"{round((a.acquired - acquisition.acquired).total_seconds() / 60)} min after this image"
        for a in available) or "(none - no further image of this event within the look-ahead window)"


# ---------------------------------------------------------------- logging

def _log(record: dict, trajectory: dict) -> None:
    """Append one stage record to LOG_PATH, merge it into the step's trajectory entry, echo it."""
    with LOG_PATH.open("a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
    trajectory.setdefault(record["step"], {"step": record["step"], "image_id": record["image_id"]})[
        record["stage"]] = {k: v for k, v in record.items() if k not in ("step", "stage", "image_id")}
    shown = {k: v for k, v in record.items() if k not in ("step", "stage", "image_id", "raw_reply")}
    print(f"\n--- step {record['step']} | {record['stage']} | {record['image_id']}\n"
          f"{json.dumps(shown, indent=2, default=str)}")


# ---------------------------------------------------------------- loop

async def run_steps_task(max_steps: int = alert.MAX_STEPS) -> list[dict]:
    """Run UNDERSTANDING -> FUSION -> DECISION image by image from the first
    non-SAR image of the event window until ALERT_GROUND, DROP_INVESTIGATION,
    no further image, or max_steps. Returns the per-step summaries."""
    started = time.monotonic()
    session_id = f"steps_{uuid.uuid4().hex}"
    await coordination.session_service.create_session(
        app_name=supervisor_runner.app_name, user_id=coordination.USER_ID, session_id=session_id)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("")

    updater = FireBeliefUpdater(prior=alert.PRIOR_FIRE_PROBABILITY, decay_rate=alert.BELIEF_DECAY_PER_HOUR)
    fused, usable = round(updater.belief * 100), 0
    history, summaries, trajectory = [], [], {}
    acquisition, stop_reason = ACQUISITIONS[0], "max_steps"
    for step in range(1, max_steps + 1):
        base = {"step": step, "image_id": acquisition.id, "sensor": acquisition.label,
                "acquired": acquisition.acquired.strftime(TIME_FORMAT), "path": str(acquisition.path)}

        # 1. UNDERSTANDING (+ optional change-detection side thread)
        vlm_reply, image_loaded = await understand_image(acquisition)
        understanding = coordination._parse_confidence_block(vlm_reply) or {}
        fire_pct = _fire_pct(understanding) if image_loaded else None
        _log({**base, "stage": "understanding", "image_loaded": image_loaded, "parse_ok": fire_pct is not None,
              "fire_pct": fire_pct, **{k: understanding.get(k) for k in
                                       ("no_fire_pct", "fire_near_aoi", "modality", "features_observable",
                                        "request_change_detection", "change_detection_reason")},
              "raw_reply": vlm_reply}, trajectory)
        change_reply = None
        if image_loaded and understanding.get("request_change_detection") is True:
            reference = _reference_image(acquisition)
            if reference is None:
                change_reply = "(requested, but the cube has no earlier image of this composite)"
            else:
                change_reply = await detect_change(acquisition, reference)
            change = coordination._parse_confidence_block(change_reply) or {}
            _log({**base, "stage": "change_detection", "reference_image_id": reference.id if reference else None,
                  **{k: change.get(k) for k in ("change_detected", "change", "comparison_reliable")},
                  "raw_reply": change_reply}, trajectory)

        # 2. FUSION
        previous = fused
        breakdown = None
        if fire_pct is not None:   # no usable reading leaves the belief as it was
            breakdown = update_with_breakdown(updater, acquisition, fire_pct)
            fused, usable = round(updater.belief * 100), usable + 1
        near = understanding.get("fire_near_aoi") is True
        history.append({"step": step, "acquired": base["acquired"], "sensor": acquisition.label,
                        "fire_pct": fire_pct, "fire_near_aoi": near, "belief_pct": fused})
        fire_seen = any(h["fire_near_aoi"] or (h["fire_pct"] or 0) >= 50 for h in history)
        enforced = _enforced_decision(fused, usable)
        reply = await run_turn(supervisor_runner, session_id, [types.Part(text=_fusion_query(
            step, acquisition, vlm_reply, image_loaded, change_reply, breakdown, fused, history, enforced, usable))])
        fusion = coordination._parse_confidence_block(reply) or {}
        decision, source = _final_decision(enforced, fusion.get("decision"), usable, fire_seen)
        _log({**base, "stage": "fusion", "prev_fused_confidence": previous, "fused_confidence": fused,
              "update_breakdown": breakdown, "alert_threshold": ALERT_THRESHOLD_PCT,
              "drop_threshold": DROP_THRESHOLD_PCT, "enforced_decision": enforced,
              "supervisor_decision": fusion.get("decision"), "decision": decision, "decision_source": source,
              **{k: fusion.get(k) for k in ("current_belief_pct", "belief_summary", "rationale")},
              "parse_ok": bool(fusion), "raw_reply": reply}, trajectory)
        summary = {**base, "fire_pct": fire_pct, "prev_fused_confidence": previous,
                   "fused_confidence": fused, "decision": decision, "next_image_id": None}
        if decision != CONTINUE:
            summaries.append(summary)
            stop_reason = decision.lower()
            break

        # 3. DECISION: candidates -> contact windows -> plan
        reply = await run_turn(supervisor_runner, session_id, [types.Part(text=(
            f"TURN CANDIDATES (step {step})\nImage just fused: {acquisition.id}\nCurrent belief: {fused} %"))])
        candidates = coordination._parse_confidence_block(reply) or {}
        _log({**base, "stage": "candidates",
              **{k: candidates.get(k) for k in ("feature_evolution", "candidate_satellites")},
              "parse_ok": bool(candidates), "raw_reply": reply}, trajectory)

        passes = _only_allowed(CUBE.upcoming_overpasses(acquisition.id))
        available = [CUBE.acquisition(i) for p in passes for i in p["images_in_datacube"]]
        tle_reply = await run_turn(tle_runner, None, [types.Part(text=(
            f"Image just analysed: {acquisition.id} ({acquisition.label}, "
            f"acquired {base['acquired']}).\nCANDIDATE SATELLITES: "
            f"{', '.join(candidates.get('candidate_satellites') or []) or '(none given - report every pass)'}\n"
            f"Look {alert.DECISION_WINDOW_H:g} hours ahead and report their contact windows."))])
        _log({**base, "stage": "tle_contacts", "passes": passes, "raw_reply": tle_reply}, trajectory)

        reply = await run_turn(supervisor_runner, session_id, [types.Part(text=(
            f"TURN PLAN (step {step})\nImage just fused: {acquisition.id}\nCurrent belief: {fused} %\n"
            f"CONTACT WINDOWS (TLE agent):\n{tle_reply or '(empty)'}\n"
            f"AVAILABLE IMAGES (the only valid values for next_image_id):\n"
            f"{_available_listing(acquisition, available)}"))])
        plan = coordination._parse_confidence_block(reply) or {}
        line = re.search(r"^\W*Decision:\s*(.+)$", reply, re.M)
        chosen = next((a for a in available if a.id == plan.get("next_image_id")), None)
        used_fallback = chosen is None and bool(available)   # invalid choice -> earliest image, flagged
        next_acquisition = available[0] if used_fallback else chosen
        _log({**base, "stage": "decision", "decision": CONTINUE,
              "decision_line": line.group(1).strip() if line else None,
              **{k: plan.get(k) for k in ("sensor", "satellite", "next_image_id", "rationale",
                                          "survey_plan", "expected_completion_utc")},
              "next_image_resolved": next_acquisition.id if next_acquisition else None,
              "next_image_fallback": used_fallback, "parse_ok": bool(plan), "raw_reply": reply}, trajectory)

        summaries.append({**summary, "next_image_id": next_acquisition.id if next_acquisition else None})
        if next_acquisition is None:
            stop_reason = "no_more_data"
            break
        acquisition = next_acquisition

    # TTA = t_last - t_activation + t_processing (hours); t_last = acquisition of the last image used
    processing_h = (time.monotonic() - started) / 3600
    t_last = acquisition.acquired
    tta_h = ((t_last - datetime.fromisoformat(ACTIVATION)).total_seconds() / 3600 + processing_h
             if ACTIVATION else None)
    result = {"event": alert.EVENT_ID, "sensors": SENSORS, "stop_reason": stop_reason,
              "alerted": stop_reason == "alert_ground", "steps": len(summaries), "final_fused_confidence": fused,
              "belief_trajectory": [h["belief_pct"] for h in history], "t_activation": ACTIVATION,
              "t_last": t_last.isoformat(), "t_processing_h": round(processing_h, 4),
              "tta_h": round(tta_h, 3) if tta_h is not None else None}
    _log({"step": len(summaries), "stage": "stop", "image_id": summaries[-1]["image_id"],
          "reason": stop_reason, "final_fused_confidence": fused,
          **{k: result[k] for k in ("t_last", "t_processing_h", "tta_h")}}, trajectory)
    TRAJECTORY_PATH.write_text(json.dumps(list(trajectory.values()), indent=2, default=str))
    RESULT_PATH.write_text(json.dumps(result, indent=2))

    print(f"\n{'=' * 100}\nSTEPS TASK  stop: {stop_reason}  final {fused} %  TTA {result['tta_h']} h  "
          f"(log: {LOG_PATH}, trajectory: {TRAJECTORY_PATH})\n"
          f"{'=' * 100}")
    print(f"  {'#':>2}  {'acquired':<20} {'image':<34} {'fire%':>5} {'belief%':>9}  {'decision':<18} next")
    for s in summaries:
        print(f"  {s['step']:>2}  {s['acquired']:<20} {s['image_id']:<34} {str(s['fire_pct']):>5} "
              f"{s['prev_fused_confidence']:>3}->{s['fused_confidence']:<3}  {s['decision']:<18} "
              f"{s['next_image_id'] or '-'}")
    return summaries


if __name__ == "__main__":
    asyncio.run(run_steps_task())
