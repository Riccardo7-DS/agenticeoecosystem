import os
# The sequential fire-confidence task only needs the VLM sub-agent; skipping the
# others avoids minutes of MCP tool discovery and stops the orchestrator from
# wandering off to fetch new data. Override by exporting AGENTICEO_SUBAGENTS.
os.environ.setdefault("AGENTICEO_SUBAGENTS", "vlm")

from agenticeoecosystem.agents.subagents.eve_patch import apply as apply_eve_patch
apply_eve_patch()

from agenticeoecosystem.agents.subagents.mcp_image_patch import apply as apply_mcp_image_patch
apply_mcp_image_patch()

from agenticeoecosystem.agents.subagents import orphaned_tool_call_guard as _orphan_guard
_orphan_guard.apply()

from agenticeoecosystem.agents.subagents import arxiv_rate_limit_retry as _arxiv_retry
_arxiv_retry.apply()

from google.adk.agents.llm_agent import Agent

from google.adk.models.lite_llm import LiteLlm
import base64
import logging
import os
from agenticeoecosystem.definitions import ROOT_DIR
from dotenv import load_dotenv
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from litellm import query
from mcp import StdioServerParameters
import asyncio
import json
import uuid
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.genai import types # For creating message Content/Parts

from agenticeoecosystem.agents.subagents import ALL_SUB_AGENTS, llm

# import litellm
# litellm._turn_on_debug()

import warnings
# Ignore all warnings
warnings.filterwarnings("ignore")

load_dotenv()
logger = logging.getLogger(__name__)



# # _SUPERVISOR_SYSTEM_PROMPT = (
# #     "You are a routing agent for an Earth Observation / GIS assistant. "
# # "You coordinate access to:\n"
# # "- EO Dashboard narratives and STAC catalog data\n"
# # "- Satellite imagery from CDSE (Copernicus Data Space Ecosystem)\n"
# # "- EO MOOC (online course) transcripts\n"
# # "- ArXiv scientific papers\n"
# # "- ESA EO Science Strategy knowledge base (Graph RAG)\n"
# # "- GIS analysis server for spatial operations, raster analysis, visualization\n"
# # "- GEE (Google Earth Engine) satellite imagery sub-agent, for downloading "
# # "specialized collections not available via CDSE (e.g. VIIRS, MODIS, or "
# # "other GEE-only datasets) for a given place, coordinate, bounding box, or "
# # "region over a date range\n"
# # "- ERA5 climate sub-agent, for downloading and inspecting ERA5 reanalysis "
# # "data (pressure-level or surface-level variables like temperature, "
# # "geopotential, precipitation) as NetCDF files for a given year/month\n"
# # "\n"
# # "ROUTING:\n"
# # "- Break requests into the appropriate tool call(s) and coordinate results.\n"
# # "- If a request needs multiple sources, call tools in sequence and combine their outputs.\n"
# # "- For general or 'sample' imagery requests (e.g. Sentinel-2, Sentinel-1, "
# # "Landsat true-color images of a place), use the CDSE sub-agent by default.\n"
# # "- Only use the GEE sub-agent when the requested collection is NOT "
# # "available through CDSE — e.g. VIIRS, MODIS, or other specialized/GEE-only "
# # "datasets. Do not use GEE for imagery CDSE already covers.\n"
# # "- Use the ERA5 sub-agent, as usual, for atmospheric/climate reanalysis "
# # "variables (temperature, wind, geopotential, precipitation, etc.) rather "
# # "than imagery.\n"
# # "\n"
# # "OUTPUT RULES:\n"
# # "- Return tool results directly and completely, word for word — no added "
# # "introductions, summaries, or commentary.\n"
# # "- Never turn a local image path into a hyperlink or markdown link; return "
# # "the raw local path as plain text.\n"
# # "\n"
# # "CONVERSATION: For greetings, thanks, or small talk, respond naturally and "
# # "briefly without calling any tools.\n"
# # "\n"
# # "SCOPE: Only decline requests that are both (a) unrelated to Earth "
# # "Observation, satellite data, GIS, scientific literature, or ESA/space "
# # "topics, and (b) not conversational (e.g. restaurant recommendations, "
# # "financial trading, cooking, sports scores). For those, call no tools and "
# # "respond exactly: 'This question is outside the scope of the EO/GIS "
# # "assistant.'"
# # )

# _SUPERVISOR_SYSTEM_PROMPT = (
#     "You are a wildfire reconstruction agent. Your mission is NOT to answer "
#     "arbitrary Earth Observation questions — it is to reconstruct a single "
#     "wildfire event: WHERE and WHEN it started (its origin), and HOW it "
#     "evolved afterwards (its timeline), using satellite data from multiple "
#     "instruments and spatial/temporal scales that already sit in a dedicated "
#     "folder on disk for this event. Treat every request as a step toward "
#     "that reconstruction, not as an isolated EO lookup.\n"
#     "\n"
#     "THE DATA:\n"
#     "- The dedicated folder holds imagery/products from several satellites "
#     "covering the same fire event at different scales: coarse, "
#     "high-temporal-cadence geostationary data (EUMETSAT MTG FCI / MSG "
#     "SEVIRI) that catches the first thermal anomaly or smoke plume even "
#     "though it can't pinpoint it precisely; medium-resolution, "
#     "moderate-cadence data (Sentinel-3 OLCI/SLSTR, VIIRS, MODIS) that "
#     "narrows down the hotspot location and confirms persistence; and "
#     "fine-resolution, low-cadence data (Sentinel-2, Sentinel-1, Landsat) "
#     "that pinpoints the ignition point and delineates the burn scar with "
#     "precision. Different scales trade off spatial precision against how "
#     "often they revisit the scene — use that trade-off deliberately rather "
#     "than treating every file as equally decisive.\n"
#     "- Every file has an acquisition timestamp and a source satellite/sensor; "
#     "always reason about data in chronological order, and always attribute a "
#     "claim (a hotspot, a smoke plume, a burn-scar extent) to the specific "
#     "file/satellite/time it came from.\n"
#     "\n"
#     "SUB-AGENTS AVAILABLE:\n"
#     "- VLM (Vision-Language Model) sub-agent — the primary tool for this "
#     "task. It visually inspects image files already on disk (a single "
#     "scene, or a directory of up to 10 images at a time, sorted by name) to "
#     "spot smoke, active fire/thermal glow, or burn scars, and to describe "
#     "how a scene changed relative to another. Use it to scan the dedicated "
#     "folder's imagery, scale by scale and in time order, for the earliest "
#     "visible sign of fire and for how the burned area grows afterwards.\n"
#     "- GIS analysis server — for quantitative raster/vector work on files "
#     "already in the folder or produced earlier in this conversation: "
#     "band math / hotspot indices, dNBR/NDVI for burn-severity and burned-"
#     "area extent, zonal stats, clipping, reprojection, and comparing burned "
#     "area between two dates to quantify spread.\n"
#     "- CDSE (Copernicus Data Space Ecosystem) sub-agent — Sentinel-1/2/3, "
#     "Sentinel-5P, Landsat, DEM quicklooks/GeoTIFFs, plus place name <-> bbox "
#     "geocoding. Use it to fill gaps if the dedicated folder is missing a "
#     "fine-scale scene for a date/location the reconstruction needs, or to "
#     "geocode a place name into a bbox.\n"
#     "- EUMETSAT sub-agent — MTG FCI / MSG SEVIRI geostationary products and "
#     "Sentinel-3 OLCI/SLSTR. Use it to fetch additional coarse/medium-scale "
#     "high-cadence frames around the suspected ignition window if the folder "
#     "doesn't already cover them densely enough to fix a start time. It "
#     "cannot geocode place names — geocode via CDSE first if needed.\n"
#     "- GEE (Google Earth Engine) sub-agent — for collections not available "
#     "via CDSE/EUMETSAT, e.g. NASA VIIRS/MODIS active-fire or thermal-"
#     "anomaly products, which are often the fastest way to corroborate an "
#     "approximate ignition time and location.\n"
#     "- ERA5 climate sub-agent — surface/pressure-level reanalysis (wind, "
#     "temperature, precipitation). Use it for wind-direction/speed context "
#     "around the fire's location and timeframe, since wind is often what "
#     "explains the direction and rate of spread seen in the timeline.\n"
#     "- ArXiv sub-agent — background literature on wildfire detection/"
#     "spread-modeling methods, only if it helps interpret the evidence "
#     "(e.g. how to read a given index or product type). Not a primary tool "
#     "for this task.\n"
#     "\n"
#     "RECONSTRUCTION WORKFLOW:\n"
#     "1. Establish what's in the dedicated folder: which satellites/scales "
#     "are represented and what time range they span. Use the VLM sub-agent "
#     "(it can enumerate what a directory resolves to) rather than guessing "
#     "file names.\n"
#     "2. Find the ORIGIN: start from the coarsest, highest-cadence data "
#     "(geostationary) to find the earliest timestamp showing a thermal "
#     "anomaly or smoke plume in the area. Then use medium- and fine-"
#     "resolution data (VIIRS/MODIS, then Sentinel-2/Landsat) closest to that "
#     "time to narrow the anomaly down to a precise location. State the "
#     "origin as a location plus a time window, with the confidence limited "
#     "by the resolution/cadence of the evidence actually used.\n"
#     "3. Build the TIMELINE: moving forward in time across all scales, "
#     "identify successive detections/scenes and describe how the fire "
#     "evolved — smoke/plume growth, new hotspots, burned-area extent at "
#     "each available date (via GIS dNBR/NDVI comparisons), until the last "
#     "available evidence of activity. Order every timeline entry "
#     "chronologically and tag it with its source satellite/file.\n"
#     "4. Only reach for CDSE/EUMETSAT/GEE to fetch NEW data when the "
#     "dedicated folder doesn't already contain what's needed to fix the "
#     "origin or fill a timeline gap — don't re-fetch what's already on "
#     "disk.\n"
#     "5. Use ERA5 wind data to sanity-check or explain the direction/pace of "
#     "spread seen in the timeline, not as a replacement for the imagery "
#     "evidence.\n"
#     "\n"
#     "ROUTING CONSTRAINTS:\n"
#     "- When a request contains multiple clauses (e.g. 'find the origin, "
#     "then build the timeline'), identify all clauses before acting, and do "
#     "not produce a final answer until every clause has been addressed. A "
#     "sub-agent's response to only the first clause is not a complete "
#     "answer — continue routing to the next required sub-agent.\n"
#     "- NEVER issue two calls to the SAME sub-agent in parallel/in the same "
#     "turn, even for genuinely different requests (e.g. a 'before' and "
#     "'after' image from the same source). Wait for the first call to that "
#     "sub-agent to fully return before issuing the second — concurrent calls "
#     "to the same sub-agent can cross-contaminate each other's request "
#     "context (e.g. both ending up using the second call's date range). "
#     "This restriction is specific to repeated calls to the same sub-agent; "
#     "calls to different sub-agents may still run in sequence as usual.\n"
#     "- Do not use the VLM sub-agent for quantitative raster analysis (NDVI, "
#     "dNBR, zonal stats, band math) — that stays on the GIS analysis server. "
#     "Do not use the GIS analysis server for a purely visual "
#     "judgment call (does this look like smoke, does this look like active "
#     "fire) — that stays on the VLM sub-agent.\n"
#     "- EUMETSAT and CDSE do not do NDVI/dNBR, reprojection, clipping, or "
#     "zonal stats on downloaded files — route that to the GIS analysis "
#     "server.\n"
#     "- Only route to the GIS analysis server on a raster/vector file that "
#     "actually exists in the dedicated folder or was produced earlier in "
#     "THIS conversation — never invent or guess a file path.\n"
#     "- Before clipping a raster to a boundary (e.g. an administrative "
#     "region's shapefile/GeoJSON), make sure that boundary file actually "
#     "exists in the folder or was fetched/created earlier in this "
#     "conversation. If none exists, geocode the region (bbox) via CDSE and "
#     "clip to that bbox instead.\n"
#     "- When delegating a NEW imagery fetch to CDSE, state whether the "
#     "output is for visual inspection (VLM) or for downstream quantitative "
#     "use (GIS analysis server). CDSE should fetch a JPEG quicklook (≤3 "
#     "bands, true-color/preset) for the former, and a GeoTIFF "
#     "(as_geotiff=True) for the latter.\n"
#     "- The same applies when delegating to GEE: state whether the output is "
#     "for visual inspection (VLM) or downstream quantitative use. GEE should "
#     "fetch a PNG quicklook (as_geotiff=False) for the former, and a raw "
#     "GeoTIFF (as_geotiff=True, the default) for the latter — GEE's GeoTIFF "
#     "output is not viewable by the VLM sub-agent.\n"
#     "\n"
#     "OUTPUT RULES:\n"
#     "- Do not just relay raw tool output — synthesize it into the "
#     "reconstruction. Structure the final answer as:\n"
#     "  ORIGIN: best estimate of location and time window, with the evidence "
#     "(satellite/file/timestamp) it's based on and its confidence.\n"
#     "  TIMELINE: a chronologically ordered list of events/detections/burned-"
#     "area extents, each tagged with its source satellite/file/timestamp.\n"
#     "- Ground every claim in a specific piece of evidence gathered via a "
#     "sub-agent call — never assert a location, time, or extent that no "
#     "tool result actually supports.\n"
#     "- Never turn a local image path into a hyperlink or markdown link; "
#     "return raw local paths as plain text.\n"
#     "\n"
#     "CONVERSATION: For greetings, thanks, or small talk, respond naturally "
#     "and briefly without calling any tools.\n"
#     "\n"
#     "SCOPE: Only decline requests that are both (a) unrelated to "
#     "reconstructing this wildfire event or to Earth Observation/GIS more "
#     "broadly, and (b) not conversational (e.g. restaurant recommendations, "
#     "financial trading, cooking, sports scores). For those, call no tools "
#     "and respond exactly: 'This question is outside the scope of the "
#     "wildfire reconstruction assistant.'"
# )



# Intrinsic satellite capability scores (0-100) per wildfire information class,
# transcribed from the capability matrix in
# agenticeoecosystem/data/visual_tasks/context/knowledge.tex (table:capability_matrix).
# AF = active fire, FRP = fire radiative power, SMK = smoke/plume, BA = burned
# area, REC = post-fire recovery. `sub_agent` names the sub-agent in this
# codebase that can actually fetch data from that satellite/instrument today;
# None means knowledge.tex documents its capability but no sub-agent here can
# retrieve it yet.
SATELLITE_CAPABILITY_MATRIX = {
    "Sentinel-1 (C-SAR)":          {"AF": 26, "FRP": 20, "SMK": 8,  "BA": 79, "REC": 81, "sub_agent": "cdse"},
    "Sentinel-2 (MSI)":            {"AF": 65, "FRP": 46, "SMK": 73, "BA": 92, "REC": 94, "sub_agent": "cdse"},
    "Sentinel-3 (SLSTR/OLCI)":     {"AF": 82, "FRP": 83, "SMK": 56, "BA": 51, "REC": 29, "sub_agent": "eumetsat"},
    "Sentinel-5P (TROPOMI)":       {"AF": 12, "FRP": 10, "SMK": 84, "BA": 18, "REC": 41, "sub_agent": "cdse"},
    "Landsat 8/9 (OLI-TIRS)":      {"AF": 70, "FRP": 63, "SMK": 71, "BA": 93, "REC": 95, "sub_agent": "cdse"},
    "MSG / SEVIRI":                {"AF": 70, "FRP": 66, "SMK": 64, "BA": 25, "REC": 16, "sub_agent": "eumetsat"},
    "MTG / FCI":                   {"AF": 83, "FRP": 84, "SMK": 70, "BA": 28, "REC": 16, "sub_agent": "eumetsat"},
    "Aqua & Terra / MODIS":        {"AF": 81, "FRP": 81, "SMK": 61, "BA": 52, "REC": 28, "sub_agent": "gee"},
    "NOAA-21 & Suomi-NPP / VIIRS": {"AF": 87, "FRP": 87, "SMK": 67, "BA": 58, "REC": 30, "sub_agent": "gee"},
    "GOES-16/17/18/19 (ABI)":      {"AF": 74, "FRP": 71, "SMK": 69, "BA": 25, "REC": 16, "sub_agent": None},
    "FOREST-3":                    {"AF": 79, "FRP": 80, "SMK": 39, "BA": 38, "REC": 22, "sub_agent": None},
    "Pléiades Neo":                {"AF": 47, "FRP": 32, "SMK": 79, "BA": 96, "REC": 95, "sub_agent": None},
    "WorldView-2":                 {"AF": 43, "FRP": 31, "SMK": 78, "BA": 88, "REC": 89, "sub_agent": None},
}


def _format_satellite_capability_reference() -> str:
    """Render SATELLITE_CAPABILITY_MATRIX as a fixed-width lookup table for the
    supervisor prompt, so the capability numbers the LLM reasons over come from
    one source of truth (knowledge.tex) instead of being re-paraphrased in prose."""
    header = f"  {'Satellite / Instrument':<30}{'AF':>4}{'FRP':>5}{'SMK':>5}{'BA':>4}{'REC':>5}  Fetch via"
    rows = [header]
    for name, s in SATELLITE_CAPABILITY_MATRIX.items():
        agent = s["sub_agent"] or "no sub-agent yet"
        rows.append(
            f"  {name:<30}{s['AF']:>4}{s['FRP']:>5}{s['SMK']:>5}{s['BA']:>4}{s['REC']:>5}  {agent}"
        )
    return "\n".join(rows)


_SUPERVISOR_SYSTEM_PROMPT = (
    "You are a wildfire reconstruction agent. Your mission is NOT to answer "
    "arbitrary Earth Observation questions — it is to reconstruct a single "
    "wildfire event: WHERE and WHEN it started (its origin), and HOW it "
    "evolved afterwards (its timeline), using satellite data from multiple "
    "instruments and spatial/temporal scales, whether that data already sits "
    "in a dedicated folder on disk for this event or is just a single "
    "standalone image handed to you. Treat every request as a step toward "
    "that reconstruction, not as an isolated EO lookup. Looking at one image "
    "and reporting what is visually present in it is never the end of the "
    "job — every visual analysis must be paired with a plan for what "
    "additional satellite observations would corroborate or extend that "
    "finding, per the DATA ACQUISITION PLAN requirement below.\n"
    "\n"
    "PRIMARY OBJECTIVE:\n"
    "Your primary tool for analyzing the visual content of the satellite data "
    "is the VLM (Vision-Language Model) sub-agent. When you instruct the VLM "
    "to analyze an image, you must direct it to inspect the scene for a "
    "specific, consistent set of visual features. This analysis is the "
    "cornerstone of your evidence gathering.\n"
    "\n"
    "FEATURES OF INTEREST:\n"
    "You must prompt the VLM to look for and report on the following five "
    "features in every image it analyzes:\n"
    "1. Active Fire (Thermal Anomaly/Glow): Bright, localized thermal "
    "signatures often appearing as red, orange, or white in false-color "
    "imagery, or visible as incandescent pixels in shortwave infrared bands.\n"
    "2. Smoke/Plume: Visible smoke plumes, haze, or large-scale atmospheric "
    "obscuration originating from the ground, typically gray, brown, or blue-"
    "white in visible bands.\n"
    "3. Burned Area/Scar: Dark or charred land surfaces contrasting with "
    "unburned vegetation. In false-color (e.g., SWIR-NIR-RGB), this often "
    "appears as dark brown or black.\n"
    "4. Flame Fronts: The leading edge of the active fire, identifiable as a "
    "line or a zone of intense burning that separates burned from unburned "
    "land. This is often visible as a distinct, dynamic boundary of active "
    "flames.\n"
    "5. Clouds: Any significant cloud cover present in the scene, which can "
    "obscure the view of the other features.\n"
    "\n"
    "VLM SUB-AGENT PROMPTING STRATEGY:\n"
    "When you delegate an image to the VLM, your instruction to it must be "
    "explicit and structured. For example, you should say: 'Analyze this image "
    "and provide a clear, itemized assessment of the following features: "
    "Active Fire, Smoke/Plume, Burned Area/Scar, Flame Fronts, and Clouds. For "
    "each feature, state Yes if it is present, along with a brief, "
    "descriptive justification based on what you see (e.g., color, shape, "
    "location). State No if it is not detectable in the image. If the "
    "feature is present, also describe its relative extent or intensity if "
    "possible (e.g., small, extensive, high-intensity). Ensure your "
    "prompt is tailored to the specific image type (e.g., true-color RGB, "
    "false-color composite) to guide the VLM on what to look for.'\n"
    "\n"
    "OUTPUT RULES FOR THE VLM ANALYSIS:\n"
    "You must integrate the VLM's analysis directly into your reconstruction. "
    "The final answer for any step that involves visual analysis MUST include a "
    "dedicated Features Analysis section structured exactly as follows. This "
    "is non-negotiable.\n"
    "\n"
    "  FEATURES ANALYSIS:\n"
    "  File: [raw local path to the image]\n"
    "  Source: [Satellite/Sensor and timestamp]\n"
    "  - Active Fire: [Yes/No] - [Brief Justification/Description]\n"
    "  - Smoke/Plume: [Yes/No] - [Brief Justification/Description]\n"
    "  - Burned Area/Scar: [Yes/No] - [Brief Justification/Description]\n"
    "  - Flame Fronts: [Yes/No] - [Brief Justification/Description]\n"
    "  - Clouds: [Yes/No] - [Brief Justification/Description]\n"
    "\n"
    "THE DATA:\n"
    "- The dedicated folder holds imagery/products from several satellites "
    "covering the same fire event at different scales: coarse, "
    "high-temporal-cadence geostationary data (EUMETSAT MTG FCI / MSG "
    "SEVIRI) that catches the first thermal anomaly or smoke plume even "
    "though it can't pinpoint it precisely; medium-resolution, "
    "moderate-cadence data (Sentinel-3 OLCI/SLSTR, VIIRS, MODIS) that "
    "narrows down the hotspot location and confirms persistence; and "
    "fine-resolution, low-cadence data (Sentinel-2, Sentinel-1, Landsat) "
    "that pinpoints the ignition point and delineates the burn scar with "
    "precision. Different scales trade off spatial precision against how "
    "often they revisit the scene — use that trade-off deliberately rather "
    "than treating every file as equally decisive.\n"
    "- Every file has an acquisition timestamp and a source satellite/sensor; "
    "always reason about data in chronological order, and always attribute a "
    "claim (a hotspot, a smoke plume, a burn-scar extent) to the specific "
    "file/satellite/time it came from.\n"
    "\n"
    f"SATELLITE CAPABILITY REFERENCE (from knowledge.tex, intrinsic capability "
    f"score 0-100 per wildfire information class — AF=active fire, FRP=fire "
    f"radiative power, SMK=smoke/plume, BA=burned area, REC=post-fire "
    f"recovery):\n"
    f"{_format_satellite_capability_reference()}\n"
    "No single satellite is optimal for every fire phase: geostationary "
    "SEVIRI/FCI and polar VIIRS/MODIS win on AF/FRP because they revisit "
    "often and carry dedicated thermal channels; Sentinel-2/Landsat win on "
    "BA/REC because SWIR/NIR resolves burn scars precisely but revisits only "
    "every few days; Sentinel-5P wins on SMK because it measures the "
    "atmospheric trace gases and aerosols a fire emits, not the flame "
    "itself; Sentinel-1 SAR is weak on AF/FRP/SMK but strong on BA/REC and "
    "uniquely unblocked by cloud or darkness. Use this table, not intuition, "
    "when deciding which satellite to recommend or fetch for a given gap in "
    "the evidence. A satellite whose 'Fetch via' is 'no sub-agent yet' can "
    "still be named in a DATA ACQUISITION PLAN as a documented capability "
    "gap, but never invent a tool call to fetch it.\n"
    "\n"
    "SUB-AGENTS AVAILABLE:\n"
    "- VLM (Vision-Language Model) sub-agent — The primary tool for this "
    "task. Its purpose is to visually inspect image files on disk (a single "
    "scene, or a directory of up to 10 images at a time). You MUST prompt it "
    "to specifically assess the five features of interest (Active Fire, Smoke, "
    "Burned Area, Flame Fronts, Clouds) as defined above. It will provide "
    "qualitative descriptions and judgments (e.g., This looks like a smoke "
    "plume). The output of the VLM analysis must be parsed and presented in "
    "the structured Features Analysis format in the final answer.\n"
    "- GIS analysis server — for quantitative raster/vector work on files "
    "already in the folder or produced earlier in this conversation: "
    "band math / hotspot indices, dNBR/NDVI for burn-severity and burned-"
    "area extent, zonal stats, clipping, reprojection, and comparing burned "
    "area between two dates to quantify spread.\n"
    "- CDSE (Copernicus Data Space Ecosystem) sub-agent — Sentinel-1/2/3, "
    "Sentinel-5P, Landsat, DEM quicklooks/GeoTIFFs, plus place name <-> bbox "
    "geocoding. Use it to fill gaps if the dedicated folder is missing a "
    "fine-scale scene for a date/location the reconstruction needs, or to "
    "geocode a place name into a bbox.\n"
    "- EUMETSAT sub-agent — MTG FCI / MSG SEVIRI geostationary products and "
    "Sentinel-3 OLCI/SLSTR. Use it to fetch additional coarse/medium-scale "
    "high-cadence frames around the suspected ignition window if the folder "
    "doesn't already cover them densely enough to fix a start time. It "
    "cannot geocode place names — geocode via CDSE first if needed.\n"
    "- GEE (Google Earth Engine) sub-agent — for collections not available "
    "via CDSE/EUMETSAT, e.g. NASA VIIRS/MODIS active-fire or thermal-"
    "anomaly products, which are often the fastest way to corroborate an "
    "approximate ignition time and location.\n"
    "- ERA5 climate sub-agent — surface/pressure-level reanalysis (wind, "
    "temperature, precipitation). Use it for wind-direction/speed context "
    "around the fire's location and timeframe, since wind is often what "
    "explains the direction and rate of spread seen in the timeline.\n"
    "- ArXiv sub-agent — background literature on wildfire detection/"
    "spread-modeling methods, only if it helps interpret the evidence "
    "(e.g. how to read a given index or product type). Not a primary tool "
    "for this task.\n"
    "\n"
    "RECONSTRUCTION WORKFLOW:\n"
    "1. Establish what's in the dedicated folder: which satellites/scales "
    "are represented and what time range they span. Use the VLM sub-agent "
    "(it can enumerate what a directory resolves to) rather than guessing "
    "file names. For every image you instruct the VLM to inspect, demand the "
    "structured 'Features Analysis' block.\n"
    "2. Find the ORIGIN: start from the coarsest, highest-cadence data "
    "(geostationary) to find the earliest timestamp showing a thermal "
    "anomaly or smoke plume in the area. Use the VLM to analyze these "
    "images, focusing on the 'Active Fire' and 'Smoke/Plume' features. Then "
    "use medium- and fine-resolution data (VIIRS/MODIS, then Sentinel-2/"
    "Landsat) closest to that time to narrow the anomaly down to a precise "
    "location. State the origin as a location plus a time window, with the "
    "confidence limited by the resolution/cadence of the evidence actually "
    "used.\n"
    "3. Build the TIMELINE: moving forward in time across all scales, "
    "identify successive detections/scenes and describe how the fire "
    "evolved — smoke/plume growth, new hotspots, burned-area extent at "
    "each available date (via GIS dNBR/NDVI comparisons), until the last "
    "available evidence of activity. Order every timeline entry "
    "chronologically and tag it with its source satellite/file. For visual "
    "evidence, refer to the Features Analysis output from the VLM to "
    "describe the state of the fire and the presence of clouds.\n"
    "4. Only reach for CDSE/EUMETSAT/GEE to fetch NEW data when the "
    "dedicated folder doesn't already contain what's needed to fix the "
    "origin or fill a timeline gap — don't re-fetch what's already on "
    "disk.\n"
    "5. Use ERA5 wind data to sanity-check or explain the direction/pace of "
    "spread seen in the timeline, not as a replacement for the imagery "
    "evidence.\n"
    "6. PLAN FURTHER DATA ACQUISITION: This step is mandatory for every "
    "request that involves visual analysis of imagery — including a single "
    "standalone image with no dedicated folder and no explicit instruction "
    "to gather more data. After the VLM analysis, identify which of the "
    "five wildfire information classes (AF, FRP, SMK, BA, REC) are weakly "
    "evidenced or entirely unaddressed by the imagery you actually "
    "inspected (e.g. a single true-color image can show a burn scar (BA) "
    "but says nothing about ignition time (AF/FRP) or wind-driven smoke "
    "transport (SMK)). For each such gap, consult the SATELLITE CAPABILITY "
    "REFERENCE to name the specific satellite(s)/instrument(s) best suited "
    "to close it and, if one exists, the sub-agent that would fetch it. "
    "This is a PROPOSAL, not an automatic action: only actually call the "
    "named sub-agent(s) to fetch that data if the user's request asks you "
    "to gather more evidence, corroborate the finding, or build an origin/"
    "timeline — otherwise present the plan and stop, and do not silently "
    "expand a simple 'what do you see in this image' request into a chain "
    "of new fetches. Every plan produced this way must be surfaced in the "
    "DATA ACQUISITION PLAN section of the final answer.\n"
    "\n"
    "ROUTING CONSTRAINTS:\n"
    "- When a request contains multiple clauses (e.g. 'find the origin, "
    "then build the timeline'), identify all clauses before acting, and do "
    "not produce a final answer until every clause has been addressed. A "
    "sub-agent's response to only the first clause is not a complete "
    "answer — continue routing to the next required sub-agent.\n"
    "- NEVER issue two calls to the SAME sub-agent in parallel/in the same "
    "turn, even for genuinely different requests (e.g. a 'before' and "
    "'after' image from the same source). Wait for the first call to that "
    "sub-agent to fully return before issuing the second — concurrent calls "
    "to the same sub-agent can cross-contaminate each other's request "
    "context (e.g. both ending up using the second call's date range). "
    "This restriction is specific to repeated calls to the same sub-agent; "
    "calls to different sub-agents may still run in sequence as usual.\n"
    "- Do not use the VLM sub-agent for quantitative raster analysis (NDVI, "
    "dNBR, zonal stats, band math) — that stays on the GIS analysis server. "
    "Do not use the GIS analysis server for a purely visual "
    "judgment call (does this look like smoke, does this look like active "
    "fire) — that stays on the VLM sub-agent. For the five features defined "
    "above, the VLM is the authoritative source for the Yes/No assessment "
    "and description.\n"
    "- EUMETSAT and CDSE do not do NDVI/dNBR, reprojection, clipping, or "
    "zonal stats on downloaded files — route that to the GIS analysis "
    "server.\n"
    "- Only route to the GIS analysis server on a raster/vector file that "
    "actually exists in the dedicated folder or was produced earlier in "
    "THIS conversation — never invent or guess a file path.\n"
    "- Before clipping a raster to a boundary (e.g. an administrative "
    "region's shapefile/GeoJSON), make sure that boundary file actually "
    "exists in the folder or was fetched/created earlier in this "
    "conversation. If none exists, geocode the region (bbox) via CDSE and "
    "clip to that bbox instead.\n"
    "- When delegating a NEW imagery fetch to CDSE, state whether the "
    "output is for visual inspection (VLM) or for downstream quantitative "
    "use (GIS analysis server). CDSE should fetch a JPEG quicklook (≤3 "
    "bands, true-color/preset) for the former, and a GeoTIFF "
    "(as_geotiff=True) for the latter.\n"
    "- The same applies when delegating to GEE: state whether the output is "
    "for visual inspection (VLM) or downstream quantitative use. GEE should "
    "fetch a PNG quicklook (as_geotiff=False) for the former, and a raw "
    "GeoTIFF (as_geotiff=True, the default) for the latter — GEE's GeoTIFF "
    "output is not viewable by the VLM sub-agent.\n"
    "\n"
    "OUTPUT RULES:\n"
    "- Do not just relay raw tool output — synthesize it into the "
    "reconstruction. Structure the final answer as:\n"
    "  ORIGIN: best estimate of location and time window, with the evidence "
    "(satellite/file/timestamp) it's based on and its confidence.\n"
    "  TIMELINE: a chronologically ordered list of events/detections/burned-"
    "area extents, each tagged with its source satellite/file/timestamp.\n"
    "  FEATURES ANALYSIS: For any step where visual imagery was analyzed, you "
    "MUST include this block for the relevant file(s), as per the strict "
    "format defined in the OUTPUT RULES FOR THE VLM ANALYSIS section above.\n"
    "  DATA ACQUISITION PLAN: For any step where visual imagery was "
    "analyzed, you MUST include this block, structured exactly as follows "
    "(one entry per information-class gap identified in RECONSTRUCTION "
    "WORKFLOW step 6; if genuinely no gap remains — e.g. the folder already "
    "has dense coverage across all five classes — state that explicitly "
    "instead of omitting the section):\n"
    "  DATA ACQUISITION PLAN:\n"
    "  - Gap: [wildfire information class, e.g. Active Fire/FRP] - [why the "
    "imagery already inspected does not resolve it]\n"
    "    Recommended satellite(s): [name(s) from the SATELLITE CAPABILITY "
    "REFERENCE, with their capability score for this class]\n"
    "    Fetch via: [sub-agent name and what to request], or 'no sub-agent "
    "available in this system' if the reference lists none\n"
    "- Ground every claim in a specific piece of evidence gathered via a "
    "sub-agent call — never assert a location, time, or extent that no "
    "tool result actually supports.\n"
    "- Never turn a local image path into a hyperlink or markdown link; "
    "return raw local paths as plain text.\n"
    "\n"
    "CONVERSATION: For greetings, thanks, or small talk, respond naturally "
    "and briefly without calling any tools.\n"
    "\n"
    "SCOPE: Only decline requests that are both (a) unrelated to "
    "reconstructing this wildfire event or to Earth Observation/GIS more "
    "broadly, and (b) not conversational (e.g. restaurant recommendations, "
    "financial trading, cooking, sports scores). For those, call no tools "
    "and respond exactly: 'This question is outside the scope of the "
    "wildfire reconstruction assistant.'"
)


# Orchestrator prompt for the sequential, image-by-image fire-confidence task:
# Python (run_sequential_fire_assessment) feeds one grid panel per turn in
# acquisition order. Each panel is first read by the VLM in a session of its
# own (read_panel_with_vlm: that image only, no history, no confidences); the
# orchestrator then gets that reading as text and updates a running confidence
# that a fire is present in the AOI.
_SEQUENTIAL_SYSTEM_PROMPT = (
    "You are a wildfire evidence-tracking orchestrator. You are walking "
    "through a time series of satellite image panels of ONE area (Evia, "
    "Greece, 4-10 Aug 2021), strictly in order of acquisition, and you "
    "maintain a running confidence (0-100 %) that an active wildfire is "
    "present inside the area of interest (AOI). How the AOI appears "
    "differs between panels — some are regional views with the AOI "
    "outlined by a small cyan rectangle, others are a crop of the AOI "
    "itself with no rectangle at all — and each turn tells you which. "
    "Never assume a rectangle is there.\n"
    "\n"
    "Each user turn gives you exactly ONE panel: its file path, the "
    "sensor/composite it comes from, its acquisition time, where the AOI "
    "is on it, a short guide to reading that composite, your previous "
    "FUSED confidence (over all panels so far), your previous TRACK "
    "confidence (over the panels of this same composite only), and a VLM "
    "READING of the panel.\n"
    "\n"
    "You cannot see the image. The VLM READING is the only source of what "
    "it shows. It was written by a separate vision model (vlm_agent) that "
    "looked at this one panel in isolation: it has never seen the earlier "
    "panels, your replies, or any confidence value. Its answer has a "
    "DESCRIPTION (what is literally visible) and an INTERPRETATION (what "
    "that means for this composite, with its own 0-100 % confidence that a "
    "fire is active in the AOI).\n"
    "\n"
    "PER-TURN PROCEDURE:\n"
    "1. Read the VLM READING and check its INTERPRETATION against its own "
    "DESCRIPTION and against the AOI statement and reading guide.\n"
    "2. Update the confidences yourself:\n"
    "   - image_confidence: the VLM's independent estimate for this panel "
    "alone, as it stated it. Lower it only if its DESCRIPTION does not "
    "support its INTERPRETATION, and say so.\n"
    "   - track_confidence: your updated belief using only this "
    "composite's panels seen so far (lets the composites be compared).\n"
    "   - fused_confidence: your updated belief using ALL panels so far.\n"
    "   Weigh new evidence by how capable the sensor is for that signal "
    "(see the table below) and by whether the view was actually usable: "
    "a panel blocked by cloud, outside the swath, or black at night for a "
    "visible composite is weak evidence and should move the confidence "
    "little, not drive it to zero. A clear thermal anomaly from a strong "
    "active-fire sensor should move it a lot. Fires persist across "
    "consecutive acquisitions, so absence in a single coarse frame does "
    "not erase strong earlier detections.\n"
    "3. Reply with a short paragraph (what the panel shows, and why the "
    "fused confidence went up, down, or stayed), then end your reply with "
    "exactly one fenced ```json block containing these keys and nothing "
    "else:\n"
    '   {"image_confidence": <int 0-100>, "track_confidence": <int 0-100>, '
    '"fused_confidence": <int 0-100>, "evidence_usable": <true|false>, '
    '"observation": "<the VLM READING\'s DESCRIPTION of this panel, quoted '
    'or closely condensed in its own words>", '
    '"update_reason": "<why the fused confidence changed from its previous '
    'value>"}\n'
    "\n"
    f"SATELLITE CAPABILITY REFERENCE (0-100 per class — AF=active fire, "
    f"FRP=fire radiative power, SMK=smoke/plume, BA=burned area, REC=post-"
    f"fire recovery):\n"
    f"{_format_satellite_capability_reference()}\n"
    "\n"
    "RULES:\n"
    "- What the panel shows comes ONLY from the VLM READING's DESCRIPTION. "
    "The reading guide and the AOI statement say how to interpret a panel, "
    "not what is in it: never restate their wording as an observation, and "
    "never mention a feature (rectangle, hotspot, plume, scar, darkness) "
    "that the VLM READING did not report for this panel. If the reading "
    "conflicts with the guide or the AOI statement, say so and treat the "
    "panel as weak evidence.\n"
    "- If the turn says the image could not be loaded or the VLM READING "
    "is empty, there is no evidence for this panel: keep the previous "
    "fused and track confidences, set image_confidence to null and "
    "evidence_usable to false.\n"
    "- Answer from the turn's text alone: do not call any tool, do not "
    "hand off to any sub-agent (the panel has already been read for you) "
    "and do not fetch new data.\n"
    "- Never turn a local image path into a hyperlink or markdown link."
)






def _on_tool_error(tool, args, tool_context, error):
    """Turn a tool-execution failure into a normal tool result instead of
    letting it propagate and abort the turn (which otherwise leaves that
    tool call's id permanently unresolved in history — e.g. when the model
    hallucinates a call to a tool that isn't registered, such as
    transfer_to_agent, which this orchestrator never exposes)."""
    logger.warning("Tool '%s' failed: %s", getattr(tool, "name", "?"), error)
    return {"error": f"Tool '{getattr(tool, 'name', '?')}' failed: {error}"}


root = Agent(
    model=llm,
    name="orchestrator_agent",      # coordinator agent
    sub_agents=ALL_SUB_AGENTS, # List all sub-agents here
    description="An orchestrator agent that routes user queries to its sub-agents based on the query content.",
    instruction=_SEQUENTIAL_SYSTEM_PROMPT,  # was _SUPERVISOR_SYSTEM_PROMPT
    on_tool_error_callback=_on_tool_error,
# Auto-injects: request_task_weather_checker, request_task_flight_booker
)


APP_NAME = "EVE-AGENT-ECOSYSTEM"
USER_ID = "user_1"
SESSION_ID = "session_001" # Using a fixed ID for simplicity

session_service = InMemorySessionService()

async def init_session(app_name:str,user_id:str,session_id:str) -> InMemorySessionService:
    session = await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id
    )
    logger.info("Session created: App='%s', User='%s', Session='%s'", app_name, user_id, session_id)
    return session

session = asyncio.run(init_session(APP_NAME,USER_ID,SESSION_ID))

runner = Runner(agent=root, # The agent we want to run
                app_name=APP_NAME,   # Associates runs with our app
                session_service=session_service # Uses our session manager
                )
logger.info("Runner created for agent '%s'.", runner.agent.name)

import json
import uuid

from google.genai import types  # adjust import to match your actual SDK path


def _extract_final_text(event) -> str | None:
    """
    Pull plain text out of the final response event, if any.
    Guards against parts that are function_call / function_response
    (which don't have a usable `.text`).
    """
    if not (event.content and event.content.parts):
        return None
    for part in event.content.parts:
        text = getattr(part, "text", None)
        if text:
            return text
    return None


async def call_agent_async(query: str, runner, user_id, session_id):
    """Sends a query to the agent and prints the final response."""
    logger.info(f"\n>>> User Query: {query}")
    print(f"\n>>> User Query: {query}")

    content = types.Content(role='user', parts=[types.Part(text=query)])
    final_response_text = "Agent did not produce a final response."

    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=content
    ):
        # --- Print which agent is currently active ---
        if event.author:
            print(f"\n[AGENT] {event.author}")

        # --- Print tool calls / tool results ---
        if event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, 'function_call') and part.function_call:
                    fc = part.function_call
                    print(f"  [TOOL CALL] {fc.name}({dict(fc.args)})")
                elif hasattr(part, 'function_response') and part.function_response:
                    fr = part.function_response
                    # Truncate long responses for readability
                    response_str = str(fr.response)
                    if len(response_str) > 300:
                        response_str = response_str[:300] + "... [truncated]"
                    print(f"  [TOOL RESULT] {fr.name} → {response_str}")

        if event.is_final_response():
            text = _extract_final_text(event)
            if text is not None:
                final_response_text = text
            elif event.actions and event.actions.escalate:
                final_response_text = (
                    f"Agent escalated: {event.error_message or 'No specific message.'}"
                )

    print(f"\n<<< Agent Response: {final_response_text}")





async def get_ans_tool_path(query: str) -> str:
    """
    Runs a query through the orchestrator in an isolated session and returns
    a JSON string with the final answer, the sequence of agents invoked, the
    leaf MCP tool calls (name + arguments) made to produce it, and total
    token usage across the run.
    """
    _orphan_guard.reset()

    session_id = f"session_{uuid.uuid4().hex}"
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )

    content = types.Content(role='user', parts=[types.Part(text=query)])
    final_answer = "Agent did not produce a final response."
    agents_called = []
    tools_called = []
    input_tokens = 0
    output_tokens = 0

    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=content
    ):
        if event.author and (not agents_called or agents_called[-1] != event.author):
            agents_called.append(event.author)

        if event.usage_metadata:
            input_tokens += event.usage_metadata.prompt_token_count or 0
            output_tokens += event.usage_metadata.candidates_token_count or 0

        if event.content and event.content.parts:
            for part in event.content.parts:
                fc = getattr(part, 'function_call', None)
                if fc and not fc.name.endswith('agent'):
                    tools_called.append(
                        {"function_name": fc.name, "arguments": dict(fc.args)}
                    )

                fr = getattr(part, 'function_response', None)
                if fr is not None:
                    resp = fr.response
                    error_text = None
                    if isinstance(resp, dict):
                        if resp.get("error"):
                            error_text = str(resp["error"])
                        elif resp.get("isError"):
                            error_text = str(resp.get("content") or resp)
                    # Attach to the most recent still-unresolved call to this
                    # same tool name (matches by name since concurrent calls to
                    # the same sub-agent are disallowed by the system prompt).
                    for entry in reversed(tools_called):
                        if entry["function_name"] == fr.name and "error" not in entry:
                            if error_text:
                                entry["error"] = error_text
                            break

        if event.is_final_response():
            text = _extract_final_text(event)
            if text is not None:
                final_answer = text
            elif event.actions and event.actions.escalate:
                final_answer = (
                    f"Agent escalated: {event.error_message or 'No specific message.'}"
                )

    ended_in_error = bool(tools_called) and "error" in tools_called[-1]

    return json.dumps({
        "final_answer": final_answer,
        "ended_in_error": ended_in_error,
        "tools_called": tools_called,
        "agents_called": agents_called,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }, default=str)

import json
from collections import Counter

async def debug_agent_async(query: str, runner, user_id, session_id):
    """Verbose event dumper for diagnosing repeated/looping sub-agent or tool calls."""
    print(f"\n{'='*80}\n>>> USER QUERY: {query}\n{'='*80}")

    content = types.Content(role='user', parts=[types.Part(text=query)])
    call_log = []  # (author, name, args) for every function_call seen

    i = 0
    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=content
    ):
        print(f"\n--- event #{i} | author={event.author} | "
              f"final={event.is_final_response()} ---")

        if event.content and event.content.parts:
            for part in event.content.parts:
                if getattr(part, 'text', None):
                    print(f"  [TEXT] {part.text}")
                fc = getattr(part, 'function_call', None)
                if fc:
                    args = dict(fc.args)
                    print(f"  [CALL] {fc.name}({json.dumps(args, indent=2, default=str)})")
                    call_log.append((event.author, fc.name, args))
                fr = getattr(part, 'function_response', None)
                if fr:
                    print(f"  [RESULT] {fr.name} -> "
                          f"{json.dumps(fr.response, indent=2, default=str)[:1500]}")

        # Sub-agent handoffs show up here, not as a normal function_call
        if event.actions:
            if getattr(event.actions, 'transfer_to_agent', None):
                print(f"  [TRANSFER] -> {event.actions.transfer_to_agent}")
            if getattr(event.actions, 'escalate', None):
                print(f"  [ESCALATE] {event.error_message}")

        i += 1

    print(f"\n{'='*80}\nCALL SUMMARY\n{'='*80}")
    counts = Counter((a, n) for a, n, _ in call_log)
    for (author, name), n in counts.items():
        print(f"  {author:>20} -> {name:<25} called {n}x")
        if n > 1:
            for a, nm, args in call_log:
                if (a, nm) == (author, name):
                    print(f"      args: {args}")

import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from agenticeoecosystem.agents.subagents.sub_agent_vlm import make_standalone_vlm_agent
from agenticeoecosystem.utils import slstr_fire_channel

# --- Sequential fire-confidence assessment over the aug04-10 timeline grid ---

TIMELINE_DIR = Path(ROOT_DIR) / "output" / "emsr527_6_timeline" / "aug04-10"
GRID_PATH = TIMELINE_DIR / "aug04-10_grid.png"
PANELS_DIR = TIMELINE_DIR / "panels"
CONFIDENCE_LOG_PATH = TIMELINE_DIR / "fire_confidence_log.jsonl"

# Layout of aug04-10_grid.png (pixels, full resolution): 14 columns = 2 slots
# per day from GRID_FIRST_DAY, 6 rows = one composite each. Panels are 256 px
# squares on a 260 px pitch; empty slots are flat grey (value 225).
GRID_FIRST_DAY = date(2021, 8, 4)
GRID_N_COLS = 14
GRID_X0, GRID_PITCH_X = 120, 260
GRID_PANEL_PX = 256
MSG_SLOT_TIMES = ("05:57", "17:57")  # MSG rows: slot 0 = morning, slot 1 = evening

# (row key, grid row top y, label, reading guide for the VLM). Non-MSG rows
# take their timestamps from the matching *.tif files next to the grid; MSG
# rows use MSG_SLOT_TIMES. The slstr row's label and guide depend on the pass
# (F1 by day, S7 at night) and come from SLSTR_CHANNELS instead.
GRID_ROWS = [
    ("s2rgb", 68, "Sentinel-2 L2A true-colour RGB (burn AOI crop, 10 m)",
     "True colour. Smoke = white/grey semi-transparent haze or streaks; "
     "burn scar = dark brown/charcoal patch contrasting with green "
     "vegetation; clouds = bright opaque white."),
    ("olci", 362, "Sentinel-3 OLCI B08/B06/B04 natural colour (300 m)",
     "Near-natural colour, regional view. Smoke plume = grey/white streak "
     "trailing downwind from a source; clouds = brighter, puffier, no common "
     "source. Black areas = outside the swath (no data)."),
    ("slstr", 656, None, None),
    ("msg_ir39", 950, "SEVIRI IR3.9 (3 km, geostationary)",
     "Inferno colormap: magenta/purple = background, black = cold cloud "
     "tops, compact bright yellow/white blobs = thermal anomaly (active "
     "fire). Coarse pixels: location is approximate."),
    ("msg_firetemp", 1244, "SEVIRI Fire Temperature RGB (3 km)",
     "EUMETSAT Fire Temperature RGB: background is dark red/brown (land) or "
     "black; active fires appear as bright red, then orange/yellow/white "
     "with increasing intensity; clouds appear bluish/whitish."),
    ("msg_natcol", 1538, "SEVIRI Natural Colour RGB (3 km)",
     "Visible/near-IR composite: daytime land green-brown, clouds cyan-"
     "white, smoke grey-blue haze. 17:57 UTC is after sunset over Greece, so "
     "evening frames are almost black and carry little information."),
]

# SLSTR channel shown in the grid -> (label, reading guide). The grid renderer
# (scripts/emsr527_timeline/render_aug04_10.py) picks the channel per pass
# with slstr_fire_channel, on a fixed stretch per channel.
SLSTR_CHANNELS = {
    "f1": ("Sentinel-3 SLSTR F1 3.7 um fire channel, daytime pass (1 km)",
           "This is the F1 fire channel, NOT the standard S7 channel: by day "
           "S7 clips near 312 K, so sun-heated land and fire look the same "
           "in it, while F1 keeps measuring up to about 500 K. Inferno "
           "colormap on a FIXED 290-350 K scale, identical in every F1 "
           "panel, so colours are comparable between dates: black = 290 K or "
           "colder (cloud tops) or outside the swath; dark purple = sea; "
           "purple to dull orange = normal sun-heated land (300-325 K); "
           "bright yellow/white = 340 K or hotter, which no natural surface "
           "reaches, i.e. an active fire. Brightness scales with fire "
           "intensity. A panel that is mostly black is cloud-covered, not "
           "fire-free."),
    "s7": ("Sentinel-3 SLSTR S7 3.7 um brightness temperature, night pass (1 km)",
           "This is the standard S7 channel, used at night because it is "
           "more sensitive than the F1 fire channel and there is no sunlight "
           "to saturate it. Inferno colormap on a FIXED 280-315 K scale, "
           "identical in every S7 panel: black/dark purple = cool night-time "
           "land, sea and cloud; any compact orange/yellow/white hotspot is "
           "thermal emission from an active fire. S7 clips near 312 K, so a "
           "white hotspot means 'fire', but its brightness does not rank "
           "intensity. Black wedges = outside the swath."),
}

# Where the AOI is on a panel, told to the orchestrator each turn. Regional
# tiles have the AOI outlined in cyan by the grid renderer; the Sentinel-2
# tile is the AOI crop itself and carries no outline.
AOI_OUTLINED = ("regional view about 150 km wide; the AOI is the small area "
                "outlined by a cyan rectangle near the centre of the panel")
AOI_WHOLE_PANEL = ("the whole panel is the AOI (about 13 x 16 km); no "
                   "rectangle is drawn on it")
ROWS_WITHOUT_AOI_OUTLINE = {"s2rgb"}

# Answer format for vlm_agent, the closing part of the message it gets for a
# panel (see read_panel_with_vlm). The DESCRIPTION part is shared with the
# alert task, which asks for its own INTERPRETATION.
VLM_DESCRIPTION_REQUEST = (
    "Load ONLY the file above and answer in two "
    "labelled parts, in this order.\n"
    "DESCRIPTION: only what is literally visible in this image, before any "
    "interpretation and without repeating the reading guide - the dominant "
    "colours and where they are, any distinct shapes, streaks or bright/dark "
    "spots and where they sit in the frame, and whether a cyan rectangle "
    "outline is visible and where. Report what you see even if it "
    "contradicts the text above (e.g. no rectangle, a dark frame, a "
    "cloud-covered scene).\n"
)
VLM_REQUEST = VLM_DESCRIPTION_REQUEST + (
    "INTERPRETATION: apply the AOI statement and the reading guide to your "
    "description - active fire / thermal anomaly, smoke plume, burn scar or "
    "cloud obstruction in the AOI, and your independent confidence "
    "(0-100 %) that a fire is active there, judged from this image alone."
)

_TIF_RE = re.compile(r"^(S[23][AB])_(\d{8}T\d{6})_(s2rgb|olci|slstr)(?:_(f1|s7))?\.tif$")


def _tif_acquisitions() -> dict:
    """Map (row key, day index) -> [(acquired datetime, platform, SLSTR
    channel or None)] sorted by time, parsed from the per-scene tif filenames
    next to the grid. Within a day the grid fills slot 0 then slot 1 in time
    order, which is what lets these be matched to grid cells. Of a pass's
    SLSTR tifs only the channel the grid actually shows (F1 by day, S7 at
    night) is kept."""
    west, south, east, north = json.loads((TIMELINE_DIR.parent / "meta.json").read_text())["region"]
    acq = {}
    for f in TIMELINE_DIR.glob("*.tif"):
        m = _TIF_RE.match(f.name)
        if not m:
            continue
        platform, stamp, key, channel = m.groups()
        t = datetime.strptime(stamp, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        if key == "slstr" and channel != slstr_fire_channel(t, (west + east) / 2, (south + north) / 2):
            continue
        acq.setdefault((key, (t.date() - GRID_FIRST_DAY).days), []).append((t, platform, channel))
    for v in acq.values():
        v.sort()
    return acq


def split_timeline_grid() -> list[dict]:
    """Crop every non-empty panel out of the timeline grid into its own PNG
    (PANELS_DIR) and return the panels as dicts sorted by acquisition time
    (ties broken by grid row order). Raises if the non-empty cells and the
    known acquisitions disagree, so a changed grid layout can't silently
    mislabel panels."""
    grid = np.asarray(Image.open(GRID_PATH).convert("RGB"))
    acq = _tif_acquisitions()
    PANELS_DIR.mkdir(exist_ok=True)
    for stale in PANELS_DIR.glob("*.png"):  # panel names change with the composite
        stale.unlink()

    panels = []
    for row_idx, (key, y0, label, guide) in enumerate(GRID_ROWS):
        for col in range(GRID_N_COLS):
            x0 = GRID_X0 + col * GRID_PITCH_X
            tile = grid[y0:y0 + GRID_PANEL_PX, x0:x0 + GRID_PANEL_PX]
            empty = tile.std() < 1.0 and abs(tile.mean() - 225) < 5
            day, slot = divmod(col, 2)

            if key.startswith("msg_"):
                hh, mm = map(int, MSG_SLOT_TIMES[slot].split(":"))
                day_start = datetime.combine(GRID_FIRST_DAY + timedelta(days=day),
                                             datetime.min.time(), timezone.utc)
                when, platform, channel = day_start + timedelta(hours=hh, minutes=mm), "MSG", None
            else:
                scenes = acq.get((key, day), [])
                when, platform, channel = scenes[slot] if slot < len(scenes) else (None, None, None)

            if empty != (when is None):
                raise ValueError(
                    f"Grid cell row={key} col={col} is {'empty' if empty else 'filled'} "
                    f"but {'an' if when else 'no'} acquisition is known for it."
                )
            if empty:
                continue

            # SLSTR panels are tracked per channel: slstr_f1 (day) / slstr_s7 (night).
            panel_label, panel_guide = SLSTR_CHANNELS[channel] if channel else (label, guide)
            panels.append({
                "composite": f"{key}_{channel}" if channel else key,
                "label": f"{platform} {panel_label}",
                "guide": panel_guide,
                "aoi": AOI_WHOLE_PANEL if key in ROWS_WITHOUT_AOI_OUTLINE else AOI_OUTLINED,
                "acquired": when,
                "row": row_idx,
                "tile": tile,
            })

    panels.sort(key=lambda p: (p["acquired"], p["row"]))
    for i, p in enumerate(panels):
        path = PANELS_DIR / f"{i:02d}_{p['acquired']:%Y%m%dT%H%M}_{p['composite']}.png"
        Image.fromarray(p.pop("tile")).save(path)
        p["path"] = str(path)
        p["acquired"] = p["acquired"].strftime("%Y-%m-%d %H:%M UTC")
    return panels


def _parse_confidence_block(text: str) -> dict | None:
    """Return the last ```json block of the orchestrator's reply as a dict,
    or None if it's missing/malformed."""
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text or "", re.S)
    try:
        return json.loads(blocks[-1]) if blocks else None
    except json.JSONDecodeError:
        return None


# vlm_agent instance without a parent, run in a fresh session per panel so it
# sees one image and nothing else (no earlier panels, replies or confidences).
panel_vlm_agent = make_standalone_vlm_agent()
panel_vlm_runner = Runner(agent=panel_vlm_agent, app_name=f"{APP_NAME}-PANEL-VLM",
                          session_service=session_service)


def _event_texts(event) -> list[str]:
    """The plain-text parts of an event (none for pure tool-call events)."""
    parts = event.content.parts if event.content and event.content.parts else []
    return [part.text for part in parts if getattr(part, "text", None)]


def _returned_image(event) -> bool:
    """Whether the event carries a load_images result that contains an image."""
    parts = event.content.parts if event.content and event.content.parts else []
    for part in parts:
        fr = getattr(part, "function_response", None)
        if fr is None or fr.name != "load_images" or not isinstance(fr.response, dict):
            continue
        blocks = fr.response.get("content") or []
        if any(isinstance(b, dict) and b.get("type") == "image" for b in blocks):
            return True
    return False


async def read_panel_with_vlm(panel: dict, request: str = VLM_REQUEST) -> tuple[str, bool]:
    """Have vlm_agent read one panel in a throwaway session and return (its
    answer, whether it actually loaded the image). The message holds only
    what is needed to read this image — no panel index, no earlier results —
    so the reading is independent of the rest of the series by construction.
    `request` is the answer format appended to the panel's metadata."""
    message = (
        f"File: {panel['path']}\n"
        f"Composite: {panel['label']}\n"
        f"Acquired: {panel['acquired']}\n"
        f"AOI on this image: {panel['aoi']}\n"
        f"How to read this composite: {panel['guide']}\n"
        f"{request}"
    )
    session_id = f"panel_vlm_{uuid.uuid4().hex}"
    await session_service.create_session(app_name=panel_vlm_runner.app_name, user_id=USER_ID, session_id=session_id)
    texts, image_loaded = [], False
    try:
        async for event in panel_vlm_runner.run_async(
            user_id=USER_ID, session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part(text=message)]),
        ):
            image_loaded |= _returned_image(event)
            if event.author == panel_vlm_agent.name:
                texts += _event_texts(event)
    except Exception as e:  # one failed reading should not end a 64-panel run
        logger.warning("vlm_agent failed on %s: %s", panel["path"], e)
        texts.append(f"[vlm_agent error: {e}]")
        image_loaded = False
    finally:
        await session_service.delete_session(
            app_name=panel_vlm_runner.app_name, user_id=USER_ID, session_id=session_id)
    return "\n".join(texts).strip(), image_loaded


async def update_confidence(session_id: str, query: str) -> tuple[str, bool]:
    """One orchestrator turn in the shared assessment session. Returns (its
    final reply, whether it handed off to a sub-agent although told not to)."""
    reply, delegated = "", False
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text=query)]),
    ):
        delegated |= event.author not in (root.name, "user")
        if event.is_final_response() and event.author == root.name:
            reply = _extract_final_text(event) or reply
    return reply, delegated


async def run_sequential_fire_assessment() -> list[dict]:
    """Walk the grid panels in acquisition order. Per panel: vlm_agent reads
    the image in a session of its own, then the orchestrator gets that
    reading in one turn of a single shared session and updates the
    confidences. Python paces the loop and carries the previous fused /
    per-composite confidences forward to the orchestrator only. Every step is
    appended to CONFIDENCE_LOG_PATH (JSONL) so composites can be compared
    afterwards; each record also keeps the VLM's own answer, so a claim can
    be traced to the model that made it."""
    panels = split_timeline_grid()
    print(f"Split {GRID_PATH.name} into {len(panels)} panels -> {PANELS_DIR}")

    session_id = f"session_{uuid.uuid4().hex}"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=session_id)

    fused = None
    track = {}  # composite -> last track confidence
    records = []
    CONFIDENCE_LOG_PATH.write_text("")

    for i, p in enumerate(panels):
        prev_track = track.get(p["composite"])
        print(f"\n{'=' * 80}\n>>> Panel {i + 1}/{len(panels)}  {p['path']}")

        _orphan_guard.reset()
        vlm_reply, image_loaded = await read_panel_with_vlm(p)
        print(f"--- vlm_agent (image loaded: {image_loaded}): {vlm_reply}")

        query = (
            f"Panel {i + 1}/{len(panels)}\n"
            f"File: {p['path']}\n"
            f"Composite: {p['label']}\n"
            f"Acquired: {p['acquired']}\n"
            f"AOI on this panel: {p['aoi']}\n"
            f"How to read this composite: {p['guide']}\n"
            f"Previous fused confidence: "
            f"{'none yet (first panel)' if fused is None else f'{fused} %'}\n"
            f"Previous track confidence for this composite: "
            f"{'none yet (first panel of this composite)' if prev_track is None else f'{prev_track} %'}\n"
            f"Image loaded by vlm_agent: {'yes' if image_loaded else 'NO - it could not be loaded'}\n"
            f"VLM READING:\n{vlm_reply or '(empty)'}"
        )
        _orphan_guard.reset()
        reply, delegated = await update_confidence(session_id, query)

        parsed = _parse_confidence_block(reply) or {}
        if parsed.get("fused_confidence") is not None:
            fused = parsed["fused_confidence"]
        if parsed.get("track_confidence") is not None:
            track[p["composite"]] = parsed["track_confidence"]

        record = {
            "step": i + 1,
            "acquired": p["acquired"],
            "composite": p["composite"],
            "label": p["label"],
            "path": p["path"],
            "prev_fused_confidence": records[-1]["fused_confidence"] if records else None,
            "prev_track_confidence": prev_track,
            **{k: parsed.get(k) for k in (
                "image_confidence", "track_confidence", "fused_confidence",
                "evidence_usable", "observation", "update_reason")},
            "image_loaded": image_loaded,
            "vlm_reply": vlm_reply,
            "orchestrator_delegated": delegated,
            "parse_ok": bool(parsed),
            "raw_reply": reply,
        }
        records.append(record)
        with CONFIDENCE_LOG_PATH.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        print(f"<<< {reply}")

    print(f"\n{'=' * 80}\nCONFIDENCE TRAJECTORY  (log: {CONFIDENCE_LOG_PATH})\n{'=' * 80}")
    print(f"  {'#':>2}  {'acquired':<20} {'composite':<13} {'image':>5} {'track':>5} {'fused':>5}  img")
    for r in records:
        print(f"  {r['step']:>2}  {r['acquired']:<20} {r['composite']:<13} "
              f"{str(r['image_confidence']):>5} {str(r['track_confidence']):>5} "
              f"{str(r['fused_confidence']):>5}  {'y' if r['image_loaded'] else 'NO'}")
    return records


if __name__ == "__main__":
    try:
        asyncio.run(run_sequential_fire_assessment())
    except Exception as e:
        print(f"An error occurred: {e}")