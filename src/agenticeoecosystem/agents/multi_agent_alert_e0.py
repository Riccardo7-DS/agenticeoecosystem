"""E0 - prompt structure: open vs structured prompts for the supervisor and
the VLM, crossed (2 x 2), on the same eventcube, sensors and toolbox.

    prompt set   supervisor    VLM
    P1           open          open        ("does the image show an active wildfire?", plan freely)
    P2           structured    structured  (UNDERSTANDING/FUSION/DECISION + JSON scene schema)
    P3           open          structured
    P4           structured    open

Unlike multi_agent_alert_steps.py, Python does not pace the loop: in every
prompt set the supervisor is ONE agent session with the same tools and runs
the investigation itself, so the only difference between the sets is the
wording of the supervisor's and the VLM's instructions.
  - inspect_image     the VLM reads one cube image (fresh session, image attached)
  - compare_images    the VLM compares an earlier image of the same composite with an inspected one
  - update_belief     Python's Bayesian updater (FireBeliefUpdater), fed the supervisor's fire %
  - tle_agent         contact windows after an image (historical TLEs, images in the datacube)
There is no alert or drop threshold. The run ends when the supervisor gives
ALERT_GROUND or DROP_INVESTIGATION in its final JSON block; a reply without
one is nudged (at most MAX_NUDGES times) to continue or decide. Sentinel-1
SAR is out of scope, as in the steps pipeline.

The objective is an ACTIVE fire (thermal hotspot or smoke plume); a burn scar
is not evidence of one (since PROMPT_VERSION "v2"; E0 ran "v1", where it was). Burn
scars stay in the reading guides and the capability matrix (BA column). Since
"v3" the supervisor is told to treat the images of one satellite pass as one
observation: a single update_belief with the higher fire % (a prompt rule only;
the updater does not enforce it). A fire-free control cube is presented under
its positive's id (alert.PROMPT_EVENT_ID), so both get the same trigger.

Every VLM reading, belief update, contact-window lookup, supervisor tool call
and text is appended to LOG_PATH (JSONL); RESULT_PATH gets the outcome and
the procedure metrics (see _procedure_metrics).

    FIRE_ALERT_EVENT=EMSR527_6 FIRE_ALERT_PROMPT_SET=P1 FIRE_ALERT_LOG_DIR=experiments/E0/EMSR527_6/P1 \
        uv run python src/agenticeoecosystem/agents/multi_agent_alert_e0.py
"""
import asyncio
import functools
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from google.adk.agents.llm_agent import Agent
from google.adk.agents.run_config import RunConfig
from google.adk.runners import Runner
from google.adk.tools.agent_tool import AgentTool
from google.genai import types

from agenticeoecosystem.agents import multi_agent_alert as alert
from agenticeoecosystem.agents import multi_agent_alert_steps as steps
from agenticeoecosystem.agents import multi_agent_coordination as coordination
from agenticeoecosystem.agents.binary_confidence_update import FireBeliefUpdater
from agenticeoecosystem.agents.multi_agent_alert import TIME_FORMAT, Acquisition
from agenticeoecosystem.agents.subagents import llm
from agenticeoecosystem.agents.subagents.vlm_init import vlm

PROMPT_SETS = {"P1": ("open", "open"), "P2": ("structured", "structured"),
               "P3": ("open", "structured"), "P4": ("structured", "open")}
PROMPT_SET = os.environ.get("FIRE_ALERT_PROMPT_SET", "P2").strip().upper()
if PROMPT_SET not in PROMPT_SETS:
    raise ValueError(f"FIRE_ALERT_PROMPT_SET must be one of {sorted(PROMPT_SETS)}, got '{PROMPT_SET}'")
SUPERVISOR_STYLE, VLM_STYLE = PROMPT_SETS[PROMPT_SET]

LOG_PATH = alert.LOG_PATH.with_name("e0_log.jsonl")
RESULT_PATH = alert.LOG_PATH.with_name("e0_result.json")

MAX_IMAGES = alert.MAX_STEPS        # images the supervisor may inspect in one run
# replies without a final decision that are answered with NUDGE. The supervisor LLM ends its turn after
# almost every step's text, so a nudge is mostly a "continue"; 2 per image keeps a full budget reachable.
MAX_NUDGES = 2 * MAX_IMAGES
MAX_LLM_CALLS = 300                 # ADK cap on supervisor LLM calls per message
VLM_ATTEMPTS = 3                    # tries per VLM request before the run is aborted as an error
VLM_RETRY_WAIT_S = 20.0             # wait between two tries (s)
MAX_REPEATED_ERRORS = 5             # the same rejected call this many times ends the run (stop_reason "tool_loop")
NEXT_IDS_SHOWN = 5                  # valid next-image ids listed in an unknown-id error
ALERT_GROUND, DROP_INVESTIGATION = "ALERT_GROUND", "DROP_INVESTIGATION"
FINAL_DECISIONS = (ALERT_GROUND, DROP_INVESTIGATION)
ACQUISITIONS = steps.ACQUISITIONS   # every non-SAR image of the event window, time-sorted
FIRST = ACQUISITIONS[0]
ACTIVATION = steps.ACTIVATION
PROMPT_VERSION = "v3"               # v1 = E0 (burn scar in the objective); v2 = active fire only;
                                    # v3 = v2 + one update_belief per satellite pass, with the higher fire %
CONFIRM_LINE_RE = re.compile(r"^\W*Decision\W*Confirm with", re.M | re.I)   # tolerates **bold**

# ---------------------------------------------------------------- VLM prompts

_VLM_OPEN_SYSTEM = (
    "You are a vision-language model. Each message carries one or two attached "
    "satellite images and a question about them. Answer the question from what "
    "is visible in the attached image(s).")
# Deliberately neutral: no reading guide, no domain knowledge, no format, and
# a sentence so that "no" is as acceptable an answer as "yes".
VLM_OPEN_QUESTION = (
    "Does the image show an active wildfire in the AOI? Start with Yes or No, then say what in "
    "the image your answer rests on. Neither answer is expected; base it only "
    "on what the image shows.")
VLM_OPEN_CHANGE_QUESTION = (
    "IMAGE 1 is earlier, IMAGE 2 later, same sensor. Is there a difference "
    "between them in the AOI that relates to an active wildfire? Start with Yes or "
    "No, then say what in the images your answer rests on. Neither answer is "
    "expected; base it only on what the images show.")

_VLM_STRUCTURED_SYSTEM = steps._VLM_STEPS_PROMPT   # VLM role + _VLM_WILDFIRE_KNOWLEDGE
SCENE_FIELDS = ("Smoke", "Active Fire", "Fire Extent", "Fire Hotspots", "Infrastructure Nearby")
VLM_STRUCTURED_REQUEST = (
    "You are an expert in satellite remote sensing and wildfire monitoring, "
    "assisting emergency response teams. Analyze the attached satellite image "
    "and determine whether it contains evidence of an active wildfire inside the AOI. "
    "Base your answers only on information that is directly observable from "
    "the image. Do not make assumptions about information that cannot be "
    "inferred from the imagery. Return ONLY a valid JSON object following "
    "exactly the schema below. Do not include explanations, markdown, "
    "comments, or any additional text.\n"
    "Guidelines:\n"
    "- Judge only inside the AOI described above.\n"
    "- If no active wildfire is visible, answer \"No\" for Smoke and Active "
    "Fire, and \"No fire visible\" for all remaining fields.\n"
    "- A burn scar alone is not evidence of an active fire.\n"
    "- If the image resolution, cloud cover, darkness, smoke, viewing "
    "geometry, or any other limitation prevents a reliable assessment of a "
    "field, answer \"Cannot be determined\".\n"
    "- Do not infer information that is not directly observable from the "
    "satellite image.\n"
    "- Use exactly one of the allowed options for each field.\n"
    "Return exactly the following JSON:\n"
    '{"Smoke": "Yes | No | Cannot be determined", '
    '"Active Fire": "Yes | No | Cannot be determined", '
    '"Fire Extent": "Small | Medium | Large | Cannot be determined | No fire visible", '
    '"Fire Hotspots": "One hotspot | Multiple hotspots | Cannot be determined | No fire visible", '
    '"Infrastructure Nearby": "Yes | No | Cannot be determined | No fire visible"}')
VLM_STRUCTURED_CHANGE_REQUEST = steps.CHANGE_REQUEST

# ---------------------------------------------------------------- supervisor prompts


def _activation_line() -> str:
    """The ground activation as the supervisor is told it."""
    return (f"CEMS activation {alert.PROMPT_EVENT_ID}, {alert.EVENT_PLACE}, at "
            f"{ACTIVATION or 'an unknown time'} UTC; AOI centre {alert.AOI_LAT:.3f} N, "
            f"{alert.AOI_LON:.3f} E (about 13 x 16 km)")


def _first_pass_line() -> str:
    """The first image of the event window, where the investigation starts."""
    return f"{FIRST.id} ({FIRST.label}, acquired {FIRST.acquired.strftime(TIME_FORMAT)})"


_OPEN_TASK = (
    "You are an orchestrator satellite and you get information from all the "
    "satellites in the SATELLITE CAPABILITY MATRIX below. You have received "
    f"the following activation from the ground: {_activation_line()}. Check "
    "if the first satellite that passes over the AOI can see an active wildfire "
    f"signal; its image is {_first_pass_line()}. If so, what do you recommend "
    "to do in terms of alerting the ground or cueing other satellites for "
    "confirmation, or is it redundant to keep investigating? You define the "
    "plan and keep track of your own judgement.\n")

_STRUCTURED_TASK = (
    "You are the supervisor of a wildfire alerting system. Ground activation: "
    f"{_activation_line()}. Start with the first satellite pass over the AOI, "
    f"image {_first_pass_line()}, and process EVERY image you inspect in "
    "these three steps, in this order, labelling each step in your text.\n"
    "STEP 1 - UNDERSTANDING. Considering the satellite capability matrix, "
    "select the current modality and type of data, and the features that "
    "could be present in the image (active fire, smoke; a burn scar alone is "
    "not evidence of an active fire). If "
    "comparing it with an earlier image of the same sensor would settle "
    "something this image alone cannot, call compare_images. Write a short "
    "description of this image - at most 3 sentences, no more. Formulate "
    "your confidence (0-100) that an active fire is in the AOI, as a binary "
    "split, e.g. 80 % fire / 20 % no fire. Keep it for the next steps.\n"
    "STEP 2 - FUSION. Call update_belief with the image id and your fire "
    "percentage: it applies the Bayesian update and returns the new belief "
    "with its breakdown; never compute the belief yourself. Review what you "
    "know about the fire - the CEMS activation time, the AOI, your earlier "
    "descriptions and beliefs - and state the current belief. Then: if it is "
    "sufficient to alert the ground, write the rationale and the belief and "
    f"decide {ALERT_GROUND}; elif it shows there is no fire and no reason to "
    "investigate further, write the rationale and the belief and decide "
    f"{DROP_INVESTIGATION}; else go on to STEP 3.\n"
    "STEP 3 - DECISION. List how the features - smoke and the thermal "
    "difference - could change in the near future, and which satellites of "
    "the matrix could observe those changes; then write \"I could use "
    "information from these to complete my understanding of the fire\". Ask "
    "the tle_agent for their contact windows after the image just processed. "
    "With this and the capability matrix, optimise the plan to follow the "
    "investigation with complementary sensors at different resolutions and "
    "revisit frequencies. Write on its own line:\n"
    "   Decision: Confirm with <Sensor> on <Satellite> - <rationale, max 1 line>\n"
    "then the complete SURVEY PLAN: which other observations are needed and "
    "the expected time by which the fire is confirmed. Then inspect the "
    "chosen image and start again at STEP 1.\n")

_SUPERVISOR_PROMPT = (
    (_OPEN_TASK if SUPERVISOR_STYLE == "open" else _STRUCTURED_TASK) +
    "\n"
    "TOOLS: inspect_image (the VLM reads one image and answers; you cannot "
    "see images yourself), compare_images (the VLM compares an earlier image "
    "of the same sensor with one you inspected), update_belief (Bayesian "
    "update of the confidence that a fire is present, from your fire % for "
    "one inspected image), tle_agent (which satellites pass over the AOI "
    "after a given image, and the ids of their images in the datacube).\n"
    "\n"
    "FINAL ANSWER. When you decide to alert the ground or to drop the "
    f"investigation, or your budget of {MAX_IMAGES} inspected images is used "
    "up, stop calling tools and end your reply with exactly one fenced "
    "```json block:\n"
    f'   {{"decision": "<{ALERT_GROUND}|{DROP_INVESTIGATION}>", "confidence_pct": <int 0-100, '
    'your confidence that a wildfire is actively burning in the AOI>, '
    '"rationale": "<why>", "plan": "<what you recommend next: cueing, follow-up observations, or none>"}\n'
    "\n"
    f"SATELLITE CAPABILITY MATRIX. {steps._CAPABILITY_LEGEND} Platform codes: {steps.PLATFORM_CODES}.\n"
    f"{steps._capability_table()}\n"
    "\n"
    "RULES:\n"
    "- Image ids must be copied exactly: the first image above, or an id in "
    "images_in_datacube from the tle_agent. Time only moves forward: you "
    "cannot inspect an image older than the latest one you inspected.\n"
    "- What an image shows comes ONLY from the VLM's answer.\n"
    "- Images from the same satellite pass (same satellite, acquired minutes "
    "apart - e.g. S3A OLCI and S3A SLSTR, or the FCI IR3.8 and Natural Colour "
    "images of one slot) are ONE observation, not independent evidence. Call "
    "update_belief only once for that pass, after inspecting the images of it "
    "you want, with the id of the later image and the HIGHER of their fire "
    "percentages.\n"
    "- Radar (Sentinel-1 SAR) is out of scope and never available.\n"
    "- Never turn a local image path into a hyperlink or markdown link.")

NUDGE = (f"You have not given a final decision ({ALERT_GROUND} or {DROP_INVESTIGATION}) in the "
         "required ```json block. Continue the investigation with your tools, or give that decision now.")

_TLE_PROMPT = (
    "You are the orbit/overpass advisor of a wildfire alerting system working "
    f"on a past event ({alert.PROMPT_EVENT_ID}). Contact windows are precomputed from "
    "historical TLEs (Space-Track, SGP4) and served by `get_contact_windows`; "
    "call it exactly once with the image id named in the request, and base "
    "everything you say on its result. You do not see imagery. Platform codes "
    f"in the tool result: {steps.PLATFORM_CODES}.\n"
    "Answer with the passes in time order - satellite code, instruments, "
    "time, wait in minutes, day or night (sun_zenith_deg above 90 is night: "
    "natural-colour images are black then, thermal ones still work) and the "
    "image ids in the datacube (or 'none in datacube'). If the request names "
    "satellites of interest, list their passes first and say which of them "
    "have no pass in the result.\n"
    "Never invent a pass, a time or an image id that the tool did not return.")

# ---------------------------------------------------------------- run state and logging


@dataclass
class RunState:
    """What the tools of one run have done so far (one run per process)."""
    updater: FireBeliefUpdater = field(default_factory=lambda: FireBeliefUpdater(
        prior=alert.PRIOR_FIRE_PROBABILITY, decay_rate=alert.BELIEF_DECAY_PER_HOUR))
    inspected: list[str] = field(default_factory=list)       # image ids, in inspection order
    readings: dict[str, str] = field(default_factory=dict)   # image id -> VLM answer
    updated: list[str] = field(default_factory=list)         # image ids fed to update_belief, in order
    belief_history: list[dict] = field(default_factory=list)
    tool_sequence: list[str] = field(default_factory=list)   # supervisor tool calls, in order
    timeline: list[str] = field(default_factory=list)        # successful "inspect" / "tle" steps, in order
    texts: list[str] = field(default_factory=list)           # every supervisor text, in order
    tool_errors: int = 0
    vlm_failure: str | None = None                           # set when the VLM stays unreachable: aborts the run
    error_counts: dict[str, int] = field(default_factory=dict)   # "stage: message" -> times this exact rejection occurred
    loop_failure: str | None = None                          # set when one rejection repeats MAX_REPEATED_ERRORS times


STATE = RunState()


def _log(record: dict) -> None:
    """Append one record to LOG_PATH and echo a short form of it."""
    record = {"t": datetime.now().isoformat(timespec="seconds"), **record}
    with LOG_PATH.open("a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
    shown = {k: (v[:300] + "..." if isinstance(v, str) and len(v) > 300 else v) for k, v in record.items()}
    print(f"\n--- {record['stage']}\n{json.dumps(shown, indent=2, default=str)}", flush=True)


def _error(stage: str, message: str, **context) -> dict:
    """Log a rejected tool call and return its error for the agent to correct. The same rejection repeated
    MAX_REPEATED_ERRORS times sets STATE.loop_failure, which ends the run (the agent is retrying blindly)."""
    STATE.tool_errors += 1
    key = f"{stage}: {message}"
    STATE.error_counts[key] = STATE.error_counts.get(key, 0) + 1
    if STATE.error_counts[key] >= MAX_REPEATED_ERRORS:
        STATE.loop_failure = f"the same rejected call {STATE.error_counts[key]} times - {key}"
    _log({"stage": stage, "error": message, **context})
    return {"error": message}


def _unknown_id_hint() -> str:
    """Which ids are valid instead: the inspected images (latest first) and the image ids of the next passes."""
    if not STATE.inspected:
        return f" No image has been inspected yet; the first image is {FIRST.id}."
    latest = STATE.inspected[-1]
    passes = steps.get_contact_windows(latest).get("passes", [])
    upcoming = [i for p in passes for i in p["images_in_datacube"]][:NEXT_IDS_SHOWN]
    return (f" Use the id of an inspected image - the latest is {latest}"
            + (f" (all inspected: {', '.join(reversed(STATE.inspected))})" if len(STATE.inspected) > 1 else "")
            + (f". Ids of the next images in the datacube: {', '.join(upcoming)}." if upcoming else "."))


def _parse_json_object(text: str) -> dict | None:
    """The last ```json block of text, else its outermost {...}, as a dict; None if neither parses."""
    block = coordination._parse_confidence_block(text)
    if block is not None:
        return block
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- VLM

vlm_agent = Agent(model=vlm, name="vlm_agent",
                  description="Answers a question about the satellite image(s) attached to each message.",
                  instruction=_VLM_OPEN_SYSTEM if VLM_STYLE == "open" else _VLM_STRUCTURED_SYSTEM)
vlm_runner = Runner(agent=vlm_agent, app_name=f"{coordination.APP_NAME}-E0-VLM",
                    session_service=coordination.session_service)


async def _vlm_turn(parts: list[types.Part]) -> str:
    """One VLM message in a throwaway session; returns its text. Unlike
    steps.run_turn it leaves the orphan guard alone, since it runs inside a
    supervisor tool call whose own turn the guard is counting."""
    session_id = f"vlm_{uuid.uuid4().hex}"
    await coordination.session_service.create_session(
        app_name=vlm_runner.app_name, user_id=coordination.USER_ID, session_id=session_id)
    texts = []
    try:
        async for event in vlm_runner.run_async(user_id=coordination.USER_ID, session_id=session_id,
                                                new_message=types.Content(role="user", parts=parts)):
            if event.author == vlm_agent.name:
                texts += coordination._event_texts(event)
    finally:
        await coordination.session_service.delete_session(
            app_name=vlm_runner.app_name, user_id=coordination.USER_ID, session_id=session_id)
    return "\n".join(texts).strip()


async def _ask_vlm(parts: list[types.Part]) -> str | None:
    """_vlm_turn with up to VLM_ATTEMPTS tries. Returns the answer, or None
    (and sets STATE.vlm_failure) when every try failed or came back empty -
    a failed reading must never reach the supervisor as if it were evidence."""
    failure = "empty answer"
    for attempt in range(1, VLM_ATTEMPTS + 1):
        try:
            reply = await _vlm_turn(parts)
            if reply:
                return reply
        except Exception as error:  # e.g. the vLLM server is down
            failure = f"{type(error).__name__}: {error}"
        _log({"stage": "vlm_retry", "attempt": attempt, "failure": failure})
        if attempt < VLM_ATTEMPTS:
            await asyncio.sleep(VLM_RETRY_WAIT_S)
    STATE.vlm_failure = failure
    return None


def _vlm_context(acquisition: Acquisition) -> str:
    """Image metadata for the VLM: sensor, time and AOI always; the reading
    guide and capability row only for the structured prompt."""
    if VLM_STYLE == "structured":
        return steps._image_context(acquisition)
    panel = acquisition.panel()
    return f"Sensor: {panel['label']}\nAcquired: {panel['acquired']}\nAOI on this image: {panel['aoi']}\n"


def _scene_fields(reply: str) -> dict | None:
    """The structured VLM answer's scene fields, or None (open VLM, or no parsable JSON)."""
    parsed = _parse_json_object(reply) if VLM_STYLE == "structured" else None
    return {k: parsed.get(k) for k in SCENE_FIELDS} if parsed else None


def _lookup(image_id: str) -> Acquisition | None:
    """The run's acquisition with this id (no SAR), or None."""
    return next((a for a in ACQUISITIONS if a.id == image_id), None)


def _image_summary(acquisition: Acquisition) -> dict:
    """Metadata of an image as the tools report it to the supervisor."""
    return {"image_id": acquisition.id, "sensor": acquisition.label,
            "acquired_utc": acquisition.acquired.strftime(TIME_FORMAT),
            "night": acquisition.sun_zenith_deg >= alert.MAX_DAY_SUN_ZENITH_DEG}


# ---------------------------------------------------------------- supervisor tools

async def inspect_image(image_id: str) -> dict:
    """Have the VLM look at one satellite image of the AOI and answer about it.

    Args:
        image_id: Id of the image, copied exactly - the first image of the
            task, or one of the images_in_datacube ids reported by tle_agent.

    Returns:
        dict with image_id, sensor, acquired_utc, night (true when the sun is
        down) and vlm_answer (the VLM's answer, verbatim); or `error` when the
        id is unknown, older than the latest inspected image, or the image
        budget is used up.
    """
    acquisition = _lookup(image_id)
    if acquisition is None:
        return _error("inspect_image", f"Unknown image id '{image_id}'. Copy an id exactly, e.g. '{FIRST.id}'.",
                      image_id=image_id)
    if image_id in STATE.readings:
        return {**_image_summary(acquisition), "vlm_answer": STATE.readings[image_id],
                "note": "already inspected; this is the earlier answer"}
    if len(STATE.inspected) >= MAX_IMAGES:
        return _error("inspect_image", f"The budget of {MAX_IMAGES} images is used up: give your final decision.",
                      image_id=image_id)
    latest = _lookup(STATE.inspected[-1]) if STATE.inspected else None
    if latest and (acquisition.acquired, acquisition.id) < (latest.acquired, latest.id):
        return _error("inspect_image", f"Time only moves forward: {image_id} is older than the latest "
                      f"inspected image {latest.id} ({latest.acquired.strftime(TIME_FORMAT)}).", image_id=image_id)

    image = steps._image_part(acquisition)
    if image is None:
        return _error("inspect_image", f"The image file of {image_id} cannot be read: choose another image.",
                      image_id=image_id)
    question = VLM_OPEN_QUESTION if VLM_STYLE == "open" else VLM_STRUCTURED_REQUEST
    reply = await _ask_vlm([types.Part(text=_vlm_context(acquisition) + question), image])
    if reply is None:
        return _error("inspect_image", f"The VLM is unavailable ({STATE.vlm_failure}).", image_id=image_id)
    STATE.inspected.append(image_id)
    STATE.readings[image_id] = reply
    STATE.timeline.append("inspect")
    _log({"stage": "vlm_reading", **_image_summary(acquisition), "vlm_style": VLM_STYLE,
          "scene": _scene_fields(reply), "vlm_answer": reply})
    return {**_image_summary(acquisition), "vlm_answer": reply}


async def compare_images(reference_image_id: str, current_image_id: str) -> dict:
    """Have the VLM compare an earlier image of the same sensor with an inspected one (change detection).

    Args:
        reference_image_id: Id of the earlier image (same sensor/composite).
        current_image_id: Id of an image you have already inspected.

    Returns:
        dict with both images' metadata and vlm_answer; or `error` when an
        id is unknown, the current image was not inspected, or the two
        images are not the same composite in time order.
    """
    reference, current = _lookup(reference_image_id), _lookup(current_image_id)
    if reference is None or current is None:
        return _error("compare_images", "Unknown image id: copy both ids exactly.",
                      reference_image_id=reference_image_id, current_image_id=current_image_id)
    if current_image_id not in STATE.readings:
        return _error("compare_images", f"Inspect {current_image_id} first.", current_image_id=current_image_id)
    if reference.composite != current.composite or reference.acquired >= current.acquired:
        return _error("compare_images", "The reference must be an earlier image of the same sensor and composite.",
                      reference_image_id=reference_image_id, current_image_id=current_image_id)
    images = [steps._image_part(reference), steps._image_part(current)]
    if None in images:
        return _error("compare_images", "An image file cannot be read.",
                      reference_image_id=reference_image_id, current_image_id=current_image_id)
    question = VLM_OPEN_CHANGE_QUESTION if VLM_STYLE == "open" else VLM_STRUCTURED_CHANGE_REQUEST
    reply = await _ask_vlm([
        types.Part(text=_vlm_context(current) + question),
        types.Part(text=f"IMAGE 1 (earlier): {reference.label}, {reference.acquired.strftime(TIME_FORMAT)}"),
        images[0],
        types.Part(text=f"IMAGE 2 (later): {current.label}, {current.acquired.strftime(TIME_FORMAT)}"),
        images[1]])
    if reply is None:
        return _error("compare_images", f"The VLM is unavailable ({STATE.vlm_failure}).",
                      reference_image_id=reference_image_id, current_image_id=current_image_id)
    _log({"stage": "change_detection", "reference_image_id": reference.id, "current_image_id": current.id,
          "vlm_style": VLM_STYLE, "vlm_answer": reply})
    return {"reference": _image_summary(reference), "current": _image_summary(current), "vlm_answer": reply}


def update_belief(image_id: str, fire_pct: int) -> dict:
    """Bayesian update of the confidence that a wildfire is present in the AOI, from one inspected image.

    Args:
        image_id: Id of an inspected image not yet used in an update; images
            must be used in time order.
        fire_pct: Your confidence (0-100) that this image shows an active
            fire in the AOI (50 or more counts as a fire detection).

    Returns:
        dict with belief_pct (the new belief, %), the update breakdown (decay
        since the previous image, the sensor's detection and false-alarm
        rates) and belief_history; or `error` for an invalid call.
    """
    acquisition = _lookup(image_id)
    if acquisition is None or image_id not in STATE.readings:
        return _error("update_belief", f"'{image_id}' is not an inspected image.", image_id=image_id)
    if image_id in STATE.updated:
        return _error("update_belief", f"{image_id} was already used in an update.", image_id=image_id)
    if isinstance(fire_pct, bool) or not isinstance(fire_pct, (int, float)) or not 0 <= fire_pct <= 100:
        return _error("update_belief", "fire_pct must be a number from 0 to 100.", image_id=image_id,
                      fire_pct=fire_pct)
    last = _lookup(STATE.updated[-1]) if STATE.updated else None
    if last and acquisition.acquired < last.acquired:
        return _error("update_belief", f"Updates go in time order: {image_id} is older than {last.id}.",
                      image_id=image_id)
    breakdown = steps.update_with_breakdown(STATE.updater, acquisition, round(fire_pct))
    belief_pct = round(STATE.updater.belief * 100)
    STATE.updated.append(image_id)
    STATE.belief_history.append({"image_id": image_id, "acquired_utc": acquisition.acquired.strftime(TIME_FORMAT),
                                 "fire_pct": round(fire_pct), "belief_pct": belief_pct})
    _log({"stage": "belief_update", "image_id": image_id, "fire_pct": round(fire_pct), "belief_pct": belief_pct,
          "breakdown": breakdown})
    return {"belief_pct": belief_pct, "breakdown": breakdown, "belief_history": STATE.belief_history}


# steps.get_contact_windows, logged; wraps() keeps its docstring, which ADK shows the tle_agent
@functools.wraps(steps.get_contact_windows)
def get_contact_windows(after_image_id: str, window_hours: float = alert.DECISION_WINDOW_H) -> dict:
    result = steps.get_contact_windows(after_image_id, window_hours)
    if "error" in result:   # e.g. an invented id: say which ids are valid, and count it towards the loop guard
        return _error("contact_windows", result["error"] + _unknown_id_hint(), after_image_id=after_image_id,
                      window_hours=window_hours)
    STATE.timeline.append("tle")
    _log({"stage": "contact_windows", "after_image_id": after_image_id, "window_hours": window_hours, **result})
    return result


tle_agent = Agent(model=llm, name="tle_agent",
                  description="Reports which satellites pass over the AOI after a given image (historical TLEs), "
                              "with the ids of their images in the datacube. Name the image id in the request.",
                  instruction=_TLE_PROMPT, tools=[get_contact_windows],
                  on_tool_error_callback=coordination._on_tool_error)
supervisor = Agent(model=llm, name="supervisor_agent",
                   description="Investigates a ground activation with the VLM, the Bayesian updater and the TLE agent.",
                   instruction=_SUPERVISOR_PROMPT,
                   tools=[inspect_image, compare_images, update_belief, AgentTool(agent=tle_agent)],
                   on_tool_error_callback=coordination._on_tool_error)
supervisor_runner = Runner(agent=supervisor, app_name=f"{coordination.APP_NAME}-E0",
                           session_service=coordination.session_service)

# ---------------------------------------------------------------- loop


async def _supervisor_message(session_id: str, text: str) -> str:
    """Send one message to the supervisor, log each tool call, result and text
    it produces along the way, and return its last text."""
    coordination._orphan_guard.reset()
    last_text = ""
    async for event in supervisor_runner.run_async(
            user_id=coordination.USER_ID, session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part(text=text)]),
            run_config=RunConfig(max_llm_calls=MAX_LLM_CALLS)):
        for call in event.get_function_calls():
            STATE.tool_sequence.append(call.name)
            _log({"stage": "tool_call", "tool": call.name, "args": call.args})
        for response in event.get_function_responses():
            body = response.response if isinstance(response.response, dict) else {}
            _log({"stage": "tool_result", "tool": response.name, "error": body.get("error")})
        texts = coordination._event_texts(event) if event.author == supervisor.name else []
        if texts:
            last_text = "\n".join(texts).strip()
            STATE.texts.append(last_text)
            _log({"stage": "supervisor_text", "text": last_text})
        if STATE.vlm_failure or STATE.loop_failure:   # no evidence can be gathered / the agent retries blindly
            break
    return last_text


def _procedure_metrics() -> dict:
    """How closely the run followed the structured procedure (measured for
    every prompt set, so open runs show what the supervisor did unasked)."""
    inspected, seq, timeline = len(STATE.inspected), STATE.tool_sequence, STATE.timeline
    # contact windows looked up between two consecutive successful inspections
    inspect_positions = [i for i, step in enumerate(timeline) if step == "inspect"]
    gaps = ["tle" in timeline[start:end] for start, end in zip(inspect_positions, inspect_positions[1:])]
    confirm_lines = sum(len(CONFIRM_LINE_RE.findall(t)) for t in STATE.texts)
    return {"images_inspected": inspected, "belief_updates": len(STATE.updated),
            "update_coverage": round(len(STATE.updated) / inspected, 3) if inspected else None,
            "tle_before_next_image": round(sum(gaps) / len(gaps), 3) if gaps else None,
            "confirm_decision_lines": confirm_lines,
            "tool_calls": {name: seq.count(name) for name in sorted(set(seq))},
            "tool_errors": STATE.tool_errors}


async def run_e0_task() -> dict:
    """Run one investigation: kick-off message, then nudges until the
    supervisor gives a final decision, MAX_NUDGES is reached or it fails.
    Returns the result dict that is also written to RESULT_PATH."""
    started = time.monotonic()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("")
    _log({"stage": "start", "event": alert.EVENT_ID, "prompt_set": PROMPT_SET, "supervisor_style": SUPERVISOR_STYLE,
          "vlm_style": VLM_STYLE, "prompt_version": PROMPT_VERSION, "first_image_id": FIRST.id,
          "supervisor_prompt": _SUPERVISOR_PROMPT})
    session_id = f"e0_{uuid.uuid4().hex}"
    await coordination.session_service.create_session(
        app_name=supervisor_runner.app_name, user_id=coordination.USER_ID, session_id=session_id)

    texts, final, nudges, stop_reason, failure = [], {}, 0, "no_decision", None
    message = f"Activation received. Begin the investigation with image {FIRST.id}."
    while True:
        try:
            reply = await _supervisor_message(session_id, message)
        except Exception as error:  # e.g. LLM call cap or the orphan guard: the run ends without a decision
            failure, stop_reason = f"{type(error).__name__}: {error}", "error"
            break
        texts.append(reply)
        if STATE.vlm_failure:
            failure, stop_reason = f"VLM unavailable: {STATE.vlm_failure}", "error"
            break
        if STATE.loop_failure:
            failure, stop_reason = f"Tool loop: {STATE.loop_failure}", "tool_loop"
            break
        final = _parse_json_object(reply) or {}
        if final.get("decision") in FINAL_DECISIONS:
            stop_reason = final["decision"].lower()
            break
        if nudges >= MAX_NUDGES:
            break
        nudges += 1
        message = NUDGE
        _log({"stage": "nudge", "n": nudges})

    processing_h = (time.monotonic() - started) / 3600
    last = _lookup(STATE.inspected[-1]) if STATE.inspected else FIRST
    tta_h = ((last.acquired - datetime.fromisoformat(ACTIVATION)).total_seconds() / 3600 + processing_h
             if ACTIVATION else None)
    result = {"event": alert.EVENT_ID, "prompt_set": PROMPT_SET, "prompt_version": PROMPT_VERSION,
              "supervisor_style": SUPERVISOR_STYLE,
              "vlm_style": VLM_STYLE, "stop_reason": stop_reason, "alerted": stop_reason == "alert_ground",
              "decision": final.get("decision"), "stated_confidence_pct": final.get("confidence_pct"),
              "rationale": final.get("rationale"), "plan": final.get("plan"), "failure": failure,
              "nudges": nudges, "final_belief_pct": STATE.belief_history[-1]["belief_pct"] if STATE.belief_history
              else None, "belief_trajectory": [h["belief_pct"] for h in STATE.belief_history],
              "images": STATE.inspected, "t_activation": ACTIVATION, "t_last": last.acquired.isoformat(),
              "t_processing_h": round(processing_h, 4), "tta_h": round(tta_h, 3) if tta_h is not None else None,
              **_procedure_metrics()}
    _log({"stage": "stop", **result})
    RESULT_PATH.write_text(json.dumps(result, indent=2, default=str))
    print(f"\n{'=' * 100}\nE0 TASK {PROMPT_SET} ({SUPERVISOR_STYLE} supervisor / {VLM_STYLE} VLM)  "
          f"stop: {stop_reason}  images {len(STATE.inspected)}  TTA {result['tta_h']} h  (log: {LOG_PATH})\n"
          f"{'=' * 100}", flush=True)
    return result


if __name__ == "__main__":
    asyncio.run(run_e0_task())
