"""Fetch Sentinel-1 GRD VV/VH (gamma0, terrain-corrected, linear power) over the burn AOI for every Aug 4-18
pass and, for the first two, the previous pass on the same relative orbit (6 days earlier) that the change analysis in
modality_analysis.py compares it against. ImpactMesh has no Sentinel-1 acquisition inside Aug 4-10 and only one (Aug 18) up to Aug 18, hence CDSE.
Run from agenticeoecosystem/."""
import json, requests
from datetime import datetime, timedelta
from pathlib import Path
from dotenv import load_dotenv; load_dotenv(".env")
from agenticeoecosystem.servers.cdse_geocode.helper import _get_token, _PROCESS_URL

OUT = Path("output/emsr527_6_timeline")
DST = OUT / "modality_analysis" / "s1"; DST.mkdir(parents=True, exist_ok=True)
AOI = json.load(open(OUT / "meta.json"))["aoi"]            # [W, S, E, N] in degrees
WIDTH_PX, HEIGHT_PX = 1320, 1570                           # AOI ~13 x 16 km -> ~10 m pixels, same as the S2 crop
PASS_PAD = timedelta(minutes=3)                            # covers both GRD slices of one overpass
EVALSCRIPT = ('//VERSION=3\nfunction setup(){return{input:["VV","VH"],output:{bands:2,sampleType:"FLOAT32"}}}\n'
              'function evaluatePixel(s){return[s.VV,s.VH]}')
# pass -> orbit direction; relative orbit 7 (descending, ~04:31 UTC) and 102 (ascending, ~16:23 UTC)
S1_PASSES = {"S1B_20210731T043051": "DESCENDING", "S1A_20210731T162359": "ASCENDING",
             "S1A_20210806T043144": "DESCENDING", "S1B_20210806T162318": "ASCENDING",
             "S1B_20210812T043052": "DESCENDING", "S1A_20210812T162359": "ASCENDING",
             "S1A_20210818T043145": "DESCENDING", "S1B_20210818T162319": "ASCENDING"}


def fetch(name, direction):
    """Process API request restricted to one overpass -> two-band (VV, VH) float GeoTIFF in DST; skips existing files."""
    path = DST / f"{name}_s1vvvh.tif"
    if path.exists():
        return print("skip", path.name)
    t = datetime.strptime(name.split("_")[1], "%Y%m%dT%H%M%S")
    data = {"type": "sentinel-1-grd",
            "dataFilter": {"timeRange": {"from": f"{t - PASS_PAD:%Y-%m-%dT%H:%M:%SZ}", "to": f"{t + PASS_PAD:%Y-%m-%dT%H:%M:%SZ}"},
                           "acquisitionMode": "IW", "polarization": "DV", "orbitDirection": direction},
            "processing": {"backCoeff": "GAMMA0_TERRAIN", "orthorectify": True, "demInstance": "COPERNICUS_30"}}
    body = {"input": {"bounds": {"bbox": AOI, "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"}}, "data": [data]},
            "output": {"width": WIDTH_PX, "height": HEIGHT_PX, "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
            "evalscript": EVALSCRIPT}
    r = requests.post(_PROCESS_URL, json=body, timeout=180, headers={"Authorization": "Bearer " + _get_token(), "Accept": "image/tiff"})
    r.raise_for_status(); path.write_bytes(r.content); print("saved", path.name, len(r.content) // 1000, "kB", flush=True)


for pass_name, orbit_direction in S1_PASSES.items():
    fetch(pass_name, orbit_direction)
print("DONE")
