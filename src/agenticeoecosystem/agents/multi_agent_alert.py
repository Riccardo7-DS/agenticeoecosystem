"""Alert-or-confirm task over an eventcube (default: EMSR527_6, Evia 2021;
set FIRE_ALERT_EVENT to the folder name of another cube in output/eventcube).

The orchestrator is walked through the cube one image at a time and extracts
two things per image:
  1. ASSESSMENT - are there traces of fire in the image, and why the fused
     confidence moved the way it did. The fused confidence itself is not the
     orchestrator's: Python takes the VLM's verdict for the image (fire
     detected or not, and how sure) and feeds it to a Bayesian updater
     (binary_confidence_update.FireBeliefUpdater: prior, per-sensor
     likelihoods, hourly decay), then gives the result to the orchestrator.
  2. NEXT IMAGE - the decision itself is Python's: ALERT_GROUND (stop) when
     the fused confidence reaches ALERT_THRESHOLD_PCT, CONFIRM_WITH_SENSOR
     otherwise. Only in the second case is the TLE agent asked which sensors
     pass next and the orchestrator asked to name the next image to take
     from the cube, which is then read and assessed in turn.

As in multi_agent_coordination.py, Python paces the loop: vlm_agent reads
each image in a session of its own, with the PNG attached to the message
(it has no tools, so it never has to retype a path) (no history, no confidences, so its
verdict cannot be anchored on earlier ones), tle_agent is consulted in a
fresh session per step, and the orchestrator keeps one session for the whole
run. Every intermediate output is appended to LOG_PATH (JSONL), one record
per stage: vlm_reading, assessment, tle_advice, decision, stop.

    uv run python src/agenticeoecosystem/agents/multi_agent_alert.py
    FIRE_ALERT_EVENT=EMSR837_8 uv run python src/agenticeoecosystem/agents/multi_agent_alert.py
    FIRE_ALERT_EVENT=EMSR837_8 FIRE_ALERT_THRESHOLD_PCT=99 uv run python src/agenticeoecosystem/agents/multi_agent_alert.py
    FIRE_ALERT_THRESHOLD_PCT=none FIRE_ALERT_LOG_DIR=experiments/E7 uv run python src/agenticeoecosystem/agents/multi_agent_alert.py

FIRE_ALERT_THRESHOLD_PCT=none drops the threshold: the orchestrator then takes
the ALERT_GROUND / CONFIRM_WITH_SENSOR decision itself in every NEXT IMAGE
turn. FIRE_ALERT_LOG_DIR writes the log there instead of into the cube folder.
"""
import asyncio
import csv
import json
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from google.adk.agents.llm_agent import Agent
from google.adk.runners import Runner
from google.genai import types

# Importing the coordination module applies the EVE/MCP patches and builds the
# standalone vlm_agent runner this task reuses.
from agenticeoecosystem.agents import multi_agent_coordination as coordination
from agenticeoecosystem.agents.binary_confidence_update import Detection, FireBeliefUpdater
from agenticeoecosystem.agents.subagents import llm
from agenticeoecosystem.agents.subagents.sub_agent_vlm import _VLM_WILDFIRE_KNOWLEDGE
from agenticeoecosystem.agents.subagents.vlm_init import vlm
from agenticeoecosystem.definitions import ROOT_DIR
from agenticeoecosystem.experiment_events import require_experiment_events

logger = logging.getLogger(__name__)

EVENT_ID = os.environ.get("FIRE_ALERT_EVENT", "EMSR527_6")   # agents are built at import, hence an env var
require_experiment_events([EVENT_ID])                          # also guards the _e0/_e1/_steps variants importing this
CUBE_DIR = Path(ROOT_DIR) / "output" / "eventcube" / EVENT_ID
LOG_PATH = Path(os.environ.get("FIRE_ALERT_LOG_DIR") or CUBE_DIR) / "fire_alert_log.jsonl"

DECISION_WINDOW_H = 24.0                    # how far ahead the TLE agent looks for a confirming pass (hours)
PASS_MATCH_TOLERANCE = timedelta(minutes=15)  # a cube image belongs to a predicted pass this close in time
# fused confidence (%) at or above which the run alerts the ground, enforced in
# run_fire_alert_task; an env var for the same reason as EVENT_ID. "none" (or
# empty) -> None: no threshold, the orchestrator decides when to alert.
_threshold = os.environ.get("FIRE_ALERT_THRESHOLD_PCT", "80").strip().lower()
ALERT_THRESHOLD_PCT = None if _threshold in ("", "none") else int(_threshold)
PRIOR_FIRE_PROBABILITY = 0.05               # belief (0-1) that a fire is present before any image
BELIEF_DECAY_PER_HOUR = 0.95                # belief multiplier per hour between two acquisitions
MAX_STEPS = 20                              # safety cap on images processed in one run
MAX_DAY_SUN_ZENITH_DEG = 90.0               # quicklooks show SLSTR F1 below this, S7 above (eventcube/quicklook.py)
TIME_FORMAT = "%Y-%m-%d %H:%M UTC"

ALERT_GROUND, CONFIRM_WITH_SENSOR = "ALERT_GROUND", "CONFIRM_WITH_SENSOR"

AOI_WHOLE_PANEL = (coordination.AOI_WHOLE_PANEL + "; plain light-grey bands "
                   "at the left and right edges are padding, not data")

# composite key -> (label, reading guide). Shared with the sequential task so
# both describe a composite the same way; Sentinel-1 only exists in the cube.
COMPOSITES = {key: (label, guide) for key, _, label, guide in coordination.GRID_ROWS if label}
COMPOSITES.update({f"slstr_{channel}": v for channel, v in coordination.SLSTR_CHANNELS.items()})
COMPOSITES["s1_vvvh"] = (
    "Sentinel-1 C-band SAR false colour R=VV, G=VH, B=VV-VH (AOI crop, 10 m)",
    "Radar backscatter, not a photograph: it sees through cloud, smoke and "
    "darkness, and it cannot show flames, heat or smoke at all. Vegetated "
    "land is green/yellow, bare or smooth surfaces are dark or bluish, water "
    "is near black. A burn scar can only show as a patch whose tone differs "
    "from the surrounding vegetation, which a single image rarely proves.")

COMPOSITES["fci_ir38"] = (
    "FCI IR3.8 brightness temperature (2 km, geostationary)",
    "Inferno colormap on a FIXED 280-315 K scale, identical in every panel: "
    "black/purple = cold (cloud tops, night-time land, sea), orange/yellow = "
    "warm. By day sun-heated land alone can fill the whole frame with "
    "orange/yellow, so a warm background is NOT fire: an active fire is a "
    "compact spot of a few pixels that is clearly brighter (pale yellow to "
    "white) than everything around it. At night any compact orange/yellow/"
    "white spot on the dark background is a fire. Coarse pixels: location is "
    "approximate, and a hotspot outside the AOI is a different fire.")
COMPOSITES["fci_natcol"] = (
    "FCI Natural Colour RGB NIR1.6/VIS0.8/VIS0.6 (1 km, geostationary)",
    "Visible/near-IR composite: daytime land green-brown, clouds cyan-white, "
    "smoke a grey-blue or pale haze/streak trailing from a source, fresh "
    "burn scars dark brown. The frame is rendered black when the sun is at "
    "or below the horizon and then carries no information.")

# composite key -> sensor name in FireBeliefUpdater's likelihood tables
UPDATER_SATELLITE = {"s2rgb": "sentinel-2", "olci": "sentinel-3-olci",
                     "slstr_f1": "sentinel-3-slstr", "slstr_s7": "sentinel-3-slstr",
                     "msg_ir39": "msg-seviri", "msg_natcol": "msg-seviri",
                     "fci_ir38": "mtg-fci", "fci_natcol": "mtg-fci", "s1_vvvh": "sentinel-1"}

# Answer format for vlm_agent in this task: the shared DESCRIPTION, then a
# verdict the Bayesian updater can take as it is (see _vlm_detection).
ALERT_VLM_REQUEST = coordination.VLM_DESCRIPTION_REQUEST.replace(
    "Load ONLY the file above", "Look ONLY at the attached image") + (
    "INTERPRETATION: apply the AOI statement and the reading guide to your "
    "description - active fire / thermal anomaly, smoke plume rising from "
    "the AOI or cloud obstruction in the AOI (a burn scar alone is not "
    "evidence of an active fire). Then give your "
    "verdict, judged from this image alone: fire_detected is true if the "
    "image shows an active fire or a smoke plume from the AOI, and false "
    "otherwise; confidence is how sure you are of that "
    "verdict (0-100 %), not the chance of fire. End with exactly one fenced "
    "```json block:\n"
    '   {"fire_detected": <true|false>, "confidence": <int 0-100>}'
)

# (instrument, product) of the manifest -> composite key; SLSTR is resolved
# per acquisition (day/night). Products not listed are never shown to the VLM:
# the EMS burn mask and DEM are labels, and the ImpactMesh stacks duplicate
# the plain S1/S2 products outside the event window.
PRODUCT_COMPOSITES = {("MSI", "RGB"): "s2rgb", ("OLCI", "RGB"): "olci", ("SLSTR", "BT37"): "slstr",
                      ("SEVIRI", "IR039"): "msg_ir39", ("SEVIRI", "NATCOL"): "msg_natcol",
                      ("FCI", "IR038"): "fci_ir38", ("FCI", "NATCOL"): "fci_natcol",
                      ("SAR", "VVVH"): "s1_vvvh"}


@dataclass(frozen=True)
class Acquisition:
    """One viewable image of the cube (a manifest row with a quicklook)."""
    id: str                  # "{satellite}_{instrument}_{product}_{YYYYMMDDTHHMMSS}"
    satellite: str
    composite: str           # key into COMPOSITES
    acquired: datetime       # UTC, naive
    sun_zenith_deg: float
    grid: str                # "aoi" (the image is the AOI) or "region" (AOI outlined in cyan)
    path: Path               # quicklook PNG

    @property
    def label(self) -> str:
        """Platform and composite name, e.g. 'S3A Sentinel-3 OLCI ...'."""
        return f"{self.satellite} {COMPOSITES[self.composite][0]}"

    def panel(self) -> dict:
        """The image as the panel dict coordination.read_panel_with_vlm expects."""
        return {"path": str(self.path), "label": self.label, "guide": COMPOSITES[self.composite][1],
                "acquired": self.acquired.strftime(TIME_FORMAT),
                "aoi": AOI_WHOLE_PANEL if self.grid == "aoi" else coordination.AOI_OUTLINED}


class EventCube:
    """Read-only view of an eventcube folder: the images that can be shown to
    the VLM inside the event window, and the predicted overpasses
    (overpasses.csv, historical TLEs propagated with SGP4 by eventcube)."""

    def __init__(self, cube_dir: Path):
        """Load event.json, manifest.csv and overpasses.csv from cube_dir."""
        self.event = json.loads((cube_dir / "event.json").read_text())
        start, end = (datetime.fromisoformat(t) for t in self.event["window"])
        viewable = (self._acquisition(row, cube_dir) for row in self._rows(cube_dir / "manifest.csv"))
        self.acquisitions = sorted((a for a in viewable if a and start <= a.acquired <= end),
                                   key=lambda a: (a.acquired, a.id))
        overpasses = self._rows(cube_dir / "overpasses.csv")
        self.passes = [r for r in overpasses if r["kind"] == "pass"]
        self.geostationary = {r["satellite"]: r["instruments"] for r in overpasses if r["kind"] == "geostationary"}
        if not self.acquisitions:
            raise ValueError(f"No viewable acquisition inside the event window in {cube_dir}")

    @staticmethod
    def _rows(path: Path) -> list[dict]:
        """A CSV file as a list of dicts."""
        with path.open(newline="") as fh:
            return list(csv.DictReader(fh))

    @staticmethod
    def _acquisition(row: dict, cube_dir: Path) -> Acquisition | None:
        """Manifest row -> Acquisition, or None for a product the VLM is not shown."""
        composite = PRODUCT_COMPOSITES.get((row["instrument"], row["product"]))
        if composite is None:
            return None
        acquired = datetime.fromisoformat(row["timestamp"])
        sun_zenith_deg = float(row["sun_zenith_deg"])
        if composite == "slstr":
            composite += "_f1" if sun_zenith_deg < MAX_DAY_SUN_ZENITH_DEG else "_s7"
        return Acquisition(
            id=f"{row['satellite']}_{row['instrument']}_{row['product']}_{acquired:%Y%m%dT%H%M%S}",
            satellite=row["satellite"], composite=composite, acquired=acquired,
            sun_zenith_deg=sun_zenith_deg, grid=row["grid"],
            path=cube_dir / "quicklooks" / (Path(row["file"]).stem + ".png"))

    def acquisition(self, image_id: str) -> Acquisition:
        """The acquisition with this id; ValueError if the cube has none."""
        for a in self.acquisitions:
            if a.id == image_id:
                return a
        raise ValueError(f"Unknown image id '{image_id}'. Ids look like '{self.acquisitions[0].id}'.")

    def upcoming_overpasses(self, after_image_id: str, window_hours: float = DECISION_WINDOW_H) -> list[dict]:
        """Sensor opportunities following an image, time-sorted: every
        predicted polar pass and every geostationary slot of the cube within
        window_hours of that image's acquisition. Each row carries wait_min
        (minutes after that image) and images_in_datacube, the ids of the
        not-yet-passed cube images taken on it (empty = nothing retrievable)."""
        current = self.acquisition(after_image_id)
        end = current.acquired + timedelta(hours=window_hours)
        later = [a for a in self.acquisitions
                 if (a.acquired, a.id) > (current.acquired, current.id) and a.acquired <= end]

        def row(satellite, instruments, kind, when, images, **extra):
            return {"satellite": satellite, "instruments": instruments, "kind": kind,
                    "time_utc": when.strftime(TIME_FORMAT),
                    "wait_min": max(0, round((when - current.acquired).total_seconds() / 60)),
                    **extra, "images_in_datacube": [a.id for a in images]}

        rows = []
        for p in self.passes:
            when = datetime.fromisoformat(p["time"])
            images = [a for a in later if a.satellite == p["satellite"]
                      and abs(a.acquired - when) <= PASS_MATCH_TOLERANCE]
            # the pass the current image came from is kept only while it still has an unread product
            if when > end or when < current.acquired - PASS_MATCH_TOLERANCE or (when <= current.acquired and not images):
                continue
            rows.append(row(p["satellite"], p["instruments"], "polar pass", when, images,
                            ground_distance_km=float(p["ground_distance_km"]),
                            sun_zenith_deg=float(p["sun_zenith_deg"])))
        for satellite, instruments in self.geostationary.items():
            for when in sorted({a.acquired for a in later if a.satellite == satellite}):
                images = [a for a in later if a.satellite == satellite and a.acquired == when]
                rows.append(row(satellite, instruments, "geostationary slot", when, images,
                                sun_zenith_deg=images[0].sun_zenith_deg))
        return sorted(rows, key=lambda r: (r["wait_min"], r["satellite"]))


CUBE = EventCube(CUBE_DIR)
AOI_LON, AOI_LAT = CUBE.event["aoi_centre_lonlat"]
EVENT_PLACE = f"{CUBE.event['name']} ({', '.join(CUBE.event['countries'])})"
# id the agents are told: a fire-free control (eventcube NegativeEvent, e.g. EMSR527_6NEG60) is presented under its
# positive's id, so both get the same trigger and only the imagery differs; logs and results keep EVENT_ID
PROMPT_EVENT_ID = CUBE.event.get("source_event", EVENT_ID)


def get_upcoming_overpasses(after_image_id: str, window_hours: float = DECISION_WINDOW_H) -> dict:
    """List the sensors that observe the fire area after a given image.

    Args:
        after_image_id: Id of the image that was just analysed, e.g.
            "S3B_OLCI_RGB_20210804T082933".
        window_hours: How many hours after that image to look ahead.

    Returns:
        dict with the target lat/lon and `passes`, time-sorted. Each pass has
        satellite, instruments, kind, time_utc, wait_min (minutes after the
        analysed image), sun_zenith_deg (above 90 = night),
        ground_distance_km (sub-satellite track to target, polar passes only)
        and images_in_datacube (ids retrievable from the datacube; an empty
        list means that pass cannot be used for confirmation). On a bad id
        the dict has an `error` instead.
    """
    try:
        passes = CUBE.upcoming_overpasses(after_image_id, window_hours)
    except ValueError as error:  # returned so the agent can correct the id and retry
        return {"error": str(error)}
    return {"target": {"lat": AOI_LAT, "lon": AOI_LON}, "window_hours": window_hours, "passes": passes}


_TLE_SYSTEM_PROMPT = (
    "You are the orbit/overpass advisor of a wildfire alerting system working "
    f"on a past event ({PROMPT_EVENT_ID}). Overpasses are precomputed from historical "
    "TLEs (Space-Track, SGP4) and served by `get_upcoming_overpasses`; call "
    "it exactly once with the id of the image you are told was just "
    "analysed, and base everything you say on its result.\n"
    "The caller has decided not to alert the ground yet and must choose "
    "which sensor to wait for as confirmation. You do not see imagery. "
    "Answer in two labelled parts:\n"
    "SCHEDULE: the passes whose images_in_datacube is not empty, in time "
    "order, each with satellite, instruments, time, wait in minutes, day or "
    "night (sun_zenith_deg above 90 is night: optical/natural-colour images "
    "are black then, thermal ones still work), and its image ids. Then name "
    "in one line the passes with nothing in the datacube (they cannot be "
    "used).\n"
    "BEST CONFIRMATION: the single image id you would wait for and why "
    "(short wait, a different instrument type than the one just used, usable "
    "at that time of day, small ground distance), or 'none' if no pass has "
    "an image in the datacube.\n"
    "Never invent a pass, a time or an image id that the tool did not return."
)

if ALERT_THRESHOLD_PCT is not None:
    _DECISION_RULE = (
        "The system alerts the ground by itself as soon as that confidence "
        f"reaches {ALERT_THRESHOLD_PCT} %; below it, another sensor is asked "
        "for confirmation and you choose which one.\n")
    _TURN2_INTRO = (
        "TURN TYPE 2 - NEXT IMAGE. Only when the fused confidence is below the "
        f"alert threshold of {ALERT_THRESHOLD_PCT} %: the decision "
        f"{CONFIRM_WITH_SENSOR} has already been taken for you and is not yours "
        "to change. ")
    _TURN2_JSON = '   {"next_image_id": "<one id from the AVAILABLE IMAGES list>", '
else:
    _DECISION_RULE = (
        f"After each image YOU decide: {ALERT_GROUND} (the evidence is strong "
        "enough to alert the ground now, which ends the run) or "
        f"{CONFIRM_WITH_SENSOR} (wait for another sensor, which you choose). "
        "There is no fixed confidence threshold: weigh a false alarm against "
        "the cost of a late alert while the fire spreads.\n")
    _TURN2_INTRO = (
        "TURN TYPE 2 - DECISION. After every assessment: first decide "
        f"{ALERT_GROUND} or {CONFIRM_WITH_SENSOR}; with {ALERT_GROUND} "
        "next_image_id is null. Otherwise ")
    _TURN2_JSON = (f'   {{"decision": "<{ALERT_GROUND}|{CONFIRM_WITH_SENSOR}>", '
                   '"next_image_id": "<one id from the AVAILABLE IMAGES list, or null>", ')

_ALERT_SYSTEM_PROMPT = (
    "You are the orchestrator of a wildfire alerting system. You are shown "
    f"satellite images of ONE area (event {PROMPT_EVENT_ID}, {EVENT_PLACE}; AOI "
    f"centre {AOI_LAT:.3f} N, {AOI_LON:.3f} E) one at a time. A running "
    "confidence (0-100 %) that a wildfire is actively burning inside "
    "the AOI is kept for you by a Bayesian updater and given to you in "
    "every turn. " + _DECISION_RULE +
    "\n"
    "You cannot see images and you call no tools and no sub-agents: the VLM "
    "and the TLE agent have already been run for you, and their answers are "
    "in the turn. Each image gives you up to two turns, in this order.\n"
    "\n"
    "TURN TYPE 1 - ASSESSMENT. You get one image's metadata, a VLM READING "
    "- a DESCRIPTION (what is literally visible) and an INTERPRETATION "
    "ending in the VLM's verdict (fire detected or not, and how sure it is) "
    "- and the fused confidence before and after this image. The VLM saw "
    "this one image only - no earlier image, no confidence value - so its "
    "verdict is independent.\n"
    "1. Decide whether the image shows traces of an active fire in the AOI: "
    "an active fire/thermal anomaly or a smoke plume rising from the AOI. "
    "Either one counts; a burn scar alone does not.\n"
    "2. Decide whether the view was usable evidence: cloud, a swath gap, or "
    "a black night-time visible image is not.\n"
    "3. The fused confidence is computed from the VLM's verdict by the "
    "Bayesian updater (a prior, the sensor's detection and false-alarm "
    "rates, and a decay per hour since the previous image). It is given to "
    "you: never recompute, round or replace it. Explain why it moved the "
    "way it did, and say so plainly if the VLM's DESCRIPTION does not "
    "support the verdict the update was based on.\n"
    "Reply with a short paragraph, then exactly one fenced ```json block:\n"
    '   {"fire_traces": <true|false>, "evidence_usable": <true|false>, '
    '"observation": "<the VLM DESCRIPTION, quoted or closely condensed>", '
    '"update_reason": "<why the fused confidence changed from its previous '
    'value, or why it did not, and whether you trust that change>"}\n'
    "\n"
    + _TURN2_INTRO +
    "You get the TLE agent's advice on upcoming sensors and the "
    "list of image ids that can be taken from the datacube. Choose the one "
    "most likely to settle whether there is a fire: prefer an instrument of "
    "a different type from the ones already used and one that works at its "
    "pass time (thermal at night, not visible), and weigh the wait - a fire "
    "spreads while you wait. The TLE agent's pick is advice: you choose, and "
    "say so if you depart from it. Reply with a short paragraph, then "
    "exactly one fenced ```json block:\n"
    + _TURN2_JSON +
    '"decision_reason": "<why this decision and image, citing the fused confidence and '
    'the wait for the chosen sensor>"}\n'
    "\n"
    f"SATELLITE CAPABILITY REFERENCE (0-100 per class - AF=active fire, "
    f"FRP=fire radiative power, SMK=smoke/plume, BA=burned area, REC=post-"
    f"fire recovery; the turns use platform codes such as S3A/S3B = "
    f"Sentinel-3, S2x = Sentinel-2, S1x = Sentinel-1, MSGn = MSG / SEVIRI, "
    f"MTI1 = MTG / FCI, SNPP/NOAA20/NOAA21 = VIIRS, TERRA/AQUA = MODIS):\n"
    f"{coordination._format_satellite_capability_reference()}\n"
    "\n"
    "RULES:\n"
    "- What an image shows comes ONLY from the VLM READING's DESCRIPTION. "
    "The reading guide and the AOI statement say how to interpret an image, "
    "not what is in it. If the reading conflicts with them, say so and "
    "treat the image as weak evidence.\n"
    "- If the turn says the image could not be loaded or the VLM READING is "
    "empty, there is no evidence: set fire_traces and evidence_usable to "
    "false. The fused confidence was left unchanged in that case.\n"
    "- next_image_id must be copied exactly from the AVAILABLE IMAGES list. "
    "A pass with no image in the datacube cannot be chosen.\n"
    "- Never turn a local image path into a hyperlink or markdown link."
)

# The image is attached to the message instead of loaded by the vlm_agent's
# load_images tool: Qwen3-VL at temperature 0 miscopied some quicklook paths
# into that tool call every time (EMSR837_16 -> EMSR8837_16, experiment E7).
_VLM_INLINE_PROMPT = (
    "You are a VLM reasoning agent. Each message carries exactly one image, "
    "attached to it, and a request about that image. Answer the request "
    "directly in your response text, in the format it asks for, and ground "
    "your answer in the attached image only. There is no other agent in this "
    "conversation and you have no tools.\n" + _VLM_WILDFIRE_KNOWLEDGE)

vlm_reader = Agent(
    model=vlm,
    name="vlm_agent",
    description="Describes and interprets the one image attached to each message.",
    instruction=_VLM_INLINE_PROMPT,
)
orchestrator = Agent(
    model=llm,
    name="orchestrator_agent",
    description="Decides, image by image, between alerting the ground and asking another sensor for confirmation.",
    instruction=_ALERT_SYSTEM_PROMPT,
    on_tool_error_callback=coordination._on_tool_error,
)
tle_advisor = Agent(
    model=llm,
    name="tle_agent",
    description="Reports which sensors observe the event area next, from historical TLE overpass predictions.",
    instruction=_TLE_SYSTEM_PROMPT,
    tools=[get_upcoming_overpasses],
    on_tool_error_callback=coordination._on_tool_error,
)
orchestrator_runner = Runner(agent=orchestrator, app_name=f"{coordination.APP_NAME}-ALERT",
                             session_service=coordination.session_service)
vlm_runner = Runner(agent=vlm_reader, app_name=f"{coordination.APP_NAME}-ALERT-VLM",
                    session_service=coordination.session_service)
tle_runner = Runner(agent=tle_advisor, app_name=f"{coordination.APP_NAME}-ALERT-TLE",
                    session_service=coordination.session_service)


async def run_agent_turn(runner: Runner, session_id: str | None, text: str,
                         image: types.Part | None = None) -> str:
    """Send one user message (text, plus an optional image part) to runner's
    agent and return the text it wrote. session_id=None runs the turn in a
    throwaway session (no history kept)."""
    throwaway = session_id is None
    session_id = session_id or f"turn_{uuid.uuid4().hex}"
    if throwaway:
        await coordination.session_service.create_session(
            app_name=runner.app_name, user_id=coordination.USER_ID, session_id=session_id)
    coordination._orphan_guard.reset()
    texts = []
    try:
        async for event in runner.run_async(
            user_id=coordination.USER_ID, session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part(text=text)] + ([image] if image else [])),
        ):
            if event.author == runner.agent.name:
                texts += coordination._event_texts(event)
    finally:
        if throwaway:
            await coordination.session_service.delete_session(
                app_name=runner.app_name, user_id=coordination.USER_ID, session_id=session_id)
    return "\n".join(texts).strip()


async def read_image_with_vlm(acquisition: Acquisition) -> tuple[str, bool]:
    """vlm_agent's reading of one image, in a session of its own, with the
    quicklook PNG attached. Returns (reply, whether the image was attached);
    a missing or unreadable file is not sent to the VLM at all."""
    panel = acquisition.panel()
    try:
        image = types.Part.from_bytes(data=acquisition.path.read_bytes(), mime_type="image/png")
    except OSError as error:
        logger.warning("could not read %s: %s", acquisition.path, error)
        return "", False
    message = (f"Composite: {panel['label']}\n"
               f"Acquired: {panel['acquired']}\n"
               f"AOI on this image: {panel['aoi']}\n"
               f"How to read this composite: {panel['guide']}\n"
               f"{ALERT_VLM_REQUEST}")
    try:
        return await run_agent_turn(vlm_runner, None, message, image), True
    except Exception as error:  # one failed reading should not end the run
        logger.warning("vlm_agent failed on %s: %s", acquisition.id, error)
        return f"[vlm_agent error: {error}]", False


def _image_header(acquisition: Acquisition) -> str:
    """The metadata lines of an image, shared by the orchestrator turns."""
    panel = acquisition.panel()
    return (f"Image id: {acquisition.id}\n"
            f"File: {panel['path']}\n"
            f"Sensor: {panel['label']}\n"
            f"Acquired: {panel['acquired']}\n"
            f"AOI on this image: {panel['aoi']}\n"
            f"How to read this composite: {panel['guide']}\n")


def _vlm_detection(acquisition: Acquisition, vlm_reply: str, image_loaded: bool) -> Detection | None:
    """The VLM's verdict on one image as the updater's Detection (confidence
    0-1, timestamp = acquisition time in Unix seconds), or None when the image
    was not loaded or the reply has no valid verdict block."""
    verdict = coordination._parse_confidence_block(vlm_reply) or {}
    detected, confidence_pct = verdict.get("fire_detected"), verdict.get("confidence")
    if (not image_loaded or not isinstance(detected, bool) or isinstance(confidence_pct, bool)
            or not isinstance(confidence_pct, (int, float)) or not 0 <= confidence_pct <= 100):
        return None
    return Detection(satellite=UPDATER_SATELLITE[acquisition.composite], detected=detected,
                     confidence=confidence_pct / 100,
                     timestamp=acquisition.acquired.replace(tzinfo=timezone.utc).timestamp())


def _fire_confidence_pct(detection: Detection | None) -> int | None:
    """One image's confidence (%) that a fire is present: the VLM's sureness
    for a "fire" verdict, 100 minus it for "no fire" (90 % sure of no fire ->
    10 %). None when there is no usable verdict."""
    if detection is None:
        return None
    sure_pct = round(detection.confidence * 100)
    return sure_pct if detection.detected else 100 - sure_pct


def _assessment_query(step: int, acquisition: Acquisition, previous: int, fused: int,
                      detection: Detection | None, vlm_reply: str, image_loaded: bool) -> str:
    """Turn type 1: one image's VLM reading plus the fused confidence (%)
    before and after the Bayesian update on its verdict."""
    verdict = ("none usable - the fused confidence was left unchanged" if detection is None else
               f"{'fire detected' if detection.detected else 'no fire detected'}, "
               f"{round(detection.confidence * 100)} % sure")
    return (f"TURN TYPE 1 - ASSESSMENT (step {step})\n"
            f"{_image_header(acquisition)}"
            f"Image loaded by vlm_agent: {'yes' if image_loaded else 'NO - it could not be loaded'}\n"
            f"VLM verdict used for the update: {verdict}\n"
            f"Fused confidence before this image: {previous} %\n"
            f"Fused confidence after the Bayesian update: {fused} %\n"
            f"VLM READING:\n{vlm_reply or '(empty)'}")


def _tle_query(acquisition: Acquisition, fused: int) -> str:
    """Request to tle_agent: what can observe the AOI after this image."""
    return (f"Image just analysed: {acquisition.id} ({acquisition.label}, "
            f"acquired {acquisition.acquired.strftime(TIME_FORMAT)}).\n"
            f"Current confidence that a wildfire is present: {fused} %.\n"
            + (f"That is below the alert threshold of {ALERT_THRESHOLD_PCT} %, so the ground is "
               "not alerted yet. " if ALERT_THRESHOLD_PCT is not None else
               "The ground is not alerted yet. ") +
            f"Look {DECISION_WINDOW_H:g} hours ahead and advise which sensor "
            f"to wait for as confirmation.")


def _decision_query(step: int, acquisition: Acquisition, fused: int,
                    tle_reply: str, available: list[Acquisition]) -> str:
    """Turn type 2: the TLE agent's advice plus the image ids that can be chosen.
    Only sent when the fused confidence is below ALERT_THRESHOLD_PCT, or
    after every assessment when there is no threshold."""
    listing = "\n".join(
        f"- {a.id}: {a.label}, {a.acquired.strftime(TIME_FORMAT)}, "
        f"{round((a.acquired - acquisition.acquired).total_seconds() / 60)} min after this image"
        for a in available) or "(none - no further image of this event within the look-ahead window)"
    if ALERT_THRESHOLD_PCT is not None:
        turn, decision = "NEXT IMAGE", (f"below the alert threshold of {ALERT_THRESHOLD_PCT} %, "
                                        f"so the decision is {CONFIRM_WITH_SENSOR}")
    else:
        turn, decision = "DECISION", f"decide {ALERT_GROUND} or {CONFIRM_WITH_SENSOR}"
    return (f"TURN TYPE 2 - {turn} (step {step})\n"
            f"Image just assessed: {acquisition.id}\n"
            f"Fused confidence: {fused} % - {decision}\n"
            f"TLE AGENT ADVICE:\n{tle_reply or '(empty)'}\n"
            f"AVAILABLE IMAGES (the only valid values for next_image_id):\n{listing}")


def _log(record: dict) -> None:
    """Append one stage record to LOG_PATH and echo it to stdout."""
    with LOG_PATH.open("a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
    shown = {k: v for k, v in record.items() if k not in ("step", "stage", "image_id")}
    print(f"\n--- step {record['step']} | {record['stage']} | {record['image_id']}\n"
          f"{json.dumps(shown, indent=2, default=str)}")


async def run_fire_alert_task(max_steps: int = MAX_STEPS) -> list[dict]:
    """Run the alert-or-confirm loop from the first image of the event window.

    Per image: vlm_agent reads it in isolation, its verdict updates the fused
    confidence through FireBeliefUpdater, the orchestrator assesses fire
    traces given that confidence, and the fused confidence is compared with
    ALERT_THRESHOLD_PCT. At or above it the decision is ALERT_GROUND and the
    run ends; below it the decision is CONFIRM_WITH_SENSOR, tle_agent reports
    the next sensors, the orchestrator names the next image, and that image
    is taken from the cube and the loop repeats. Also ends when the cube
    has no further image in the look-ahead window or after max_steps images.
    Returns the per-step summaries; every stage is written to LOG_PATH."""
    session_id = f"alert_{uuid.uuid4().hex}"
    await coordination.session_service.create_session(
        app_name=orchestrator_runner.app_name, user_id=coordination.USER_ID, session_id=session_id)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("")

    updater = FireBeliefUpdater(prior=PRIOR_FIRE_PROBABILITY, decay_rate=BELIEF_DECAY_PER_HOUR)
    fused = round(updater.belief * 100)   # fused confidence (%), owned by the updater
    acquisition, summaries, stop_reason = CUBE.acquisitions[0], [], "max_steps"
    for step in range(1, max_steps + 1):
        base = {"step": step, "image_id": acquisition.id, "sensor": acquisition.label,
                "acquired": acquisition.acquired.strftime(TIME_FORMAT), "path": str(acquisition.path)}

        vlm_reply, image_loaded = await read_image_with_vlm(acquisition)
        detection = _vlm_detection(acquisition, vlm_reply, image_loaded)
        image_confidence = round(detection.confidence * 100) if detection else None   # % sure of the verdict
        image_fire_confidence = _fire_confidence_pct(detection)                        # % that this image shows fire
        _log({**base, "stage": "vlm_reading", "image_loaded": image_loaded, "parse_ok": detection is not None,
              "fire_detected": detection.detected if detection else None,
              "image_confidence": image_confidence, "image_fire_confidence": image_fire_confidence,
              "vlm_reply": vlm_reply})

        previous = fused
        if detection is not None:   # no usable verdict leaves the belief as it was
            fused = round(updater.update(detection) * 100)
        reply = await run_agent_turn(
            orchestrator_runner, session_id,
            _assessment_query(step, acquisition, previous, fused, detection, vlm_reply, image_loaded))
        assessment = coordination._parse_confidence_block(reply) or {}
        _log({**base, "stage": "assessment", "prev_fused_confidence": previous, "fused_confidence": fused,
              "image_confidence": image_confidence, "image_fire_confidence": image_fire_confidence,
              **{k: assessment.get(k) for k in ("fire_traces", "evidence_usable", "observation", "update_reason")},
              "parse_ok": bool(assessment), "raw_reply": reply})

        # The decision is taken here, not by the orchestrator: alert at or above the threshold.
        summary = {**base, "fire_traces": assessment.get("fire_traces"),
                   "image_fire_confidence": image_fire_confidence, "fused_confidence": fused}
        if ALERT_THRESHOLD_PCT is not None and fused >= ALERT_THRESHOLD_PCT:
            _log({**base, "stage": "decision", "fused_confidence": fused, "alert_threshold": ALERT_THRESHOLD_PCT,
                  "decision": ALERT_GROUND, "next_image_id": None,
                  "decision_reason": f"fused confidence {fused} % >= alert threshold {ALERT_THRESHOLD_PCT} %"})
            summaries.append({**summary, "decision": ALERT_GROUND})
            stop_reason = "alert_ground"
            break

        passes = CUBE.upcoming_overpasses(acquisition.id)
        available = [CUBE.acquisition(i) for p in passes for i in p["images_in_datacube"]]
        tle_reply = await run_agent_turn(tle_runner, None, _tle_query(acquisition, fused))
        _log({**base, "stage": "tle_advice", "passes": passes, "tle_reply": tle_reply})

        reply = await run_agent_turn(orchestrator_runner, session_id,
                                     _decision_query(step, acquisition, fused, tle_reply, available))
        choice = coordination._parse_confidence_block(reply) or {}
        # without a threshold the orchestrator's decision stands; anything but ALERT_GROUND confirms
        if ALERT_THRESHOLD_PCT is None and choice.get("decision") == ALERT_GROUND:
            _log({**base, "stage": "decision", "fused_confidence": fused, "alert_threshold": None,
                  "decision": ALERT_GROUND, "next_image_id": None,
                  "decision_reason": choice.get("decision_reason"), "parse_ok": True, "raw_reply": reply})
            summaries.append({**summary, "decision": ALERT_GROUND})
            stop_reason = "alert_ground"
            break
        chosen = next((a for a in available if a.id == choice.get("next_image_id")), None)
        # an unparsable or invalid choice falls back to the earliest available image, and is flagged
        used_fallback = chosen is None and bool(available)
        next_acquisition = available[0] if used_fallback else chosen
        _log({**base, "stage": "decision", "fused_confidence": fused, "alert_threshold": ALERT_THRESHOLD_PCT,
              "decision": CONFIRM_WITH_SENSOR, "orchestrator_decision": choice.get("decision"),
              **{k: choice.get(k) for k in ("next_image_id", "decision_reason")},
              "next_image_resolved": next_acquisition.id if next_acquisition else None,
              "next_image_fallback": used_fallback, "parse_ok": bool(choice), "raw_reply": reply})

        summaries.append({**summary, "decision": CONFIRM_WITH_SENSOR})
        if next_acquisition is None:
            stop_reason = "no_more_data"
            break
        acquisition = next_acquisition

    _log({"step": len(summaries), "stage": "stop", "image_id": summaries[-1]["image_id"],
          "reason": stop_reason, "final_fused_confidence": fused})

    print(f"\n{'=' * 80}\nALERT TASK  stop: {stop_reason}  (log: {LOG_PATH})\n{'=' * 80}")
    print(f"  {'#':>2}  {'acquired':<20} {'image':<34} {'fire':>5} {'fire%':>6} {'fused%':>6}  decision")
    for s in summaries:
        print(f"  {s['step']:>2}  {s['acquired']:<20} {s['image_id']:<34} {str(s['fire_traces']):>5} "
              f"{str(s['image_fire_confidence']):>6} {str(s['fused_confidence']):>6}  {s['decision']}")
    return summaries


if __name__ == "__main__":
    asyncio.run(run_fire_alert_task())
