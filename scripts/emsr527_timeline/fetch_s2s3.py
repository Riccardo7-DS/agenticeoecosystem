"""Fetch S2 L2A true colour (burn AOI, 10 m) and S3 OLCI + SLSTR 3.7 um (REGION) for the Aug 4-10 passes, plus
SLSTR for the two Aug 16 passes of the original timeline. The SLSTR channel follows slstr_fire_channel: F1 (the
non-saturating fire channel) for daytime passes, S7 for night passes. Run from agenticeoecosystem/ after prep.py."""
import json, requests
from datetime import datetime, timedelta
from pathlib import Path
from dotenv import load_dotenv; load_dotenv(".env")
from agenticeoecosystem.servers.cdse_geocode.helper import _get_token, _PROCESS_URL
from agenticeoecosystem.utils import slstr_fire_channel

OUT = Path("output/emsr527_6_timeline"); DST = OUT / "aug04-10"; DST.mkdir(exist_ok=True)
META = json.load(open(OUT / "meta.json"))
LON, LAT = (META["region"][0] + META["region"][2]) / 2, (META["region"][1] + META["region"][3]) / 2   # REGION centre (deg)
ES = {"sentinel-2-l2a": 'function setup(){return{input:["B04","B03","B02"],output:{bands:3,sampleType:"FLOAT32"}}}\n'
                        'function evaluatePixel(s){return[s.B04,s.B03,s.B02]}',
      "sentinel-3-olci": 'function setup(){return{input:["B04","B06","B08"],output:{bands:3,sampleType:"FLOAT32"}}}\n'
                         'function evaluatePixel(s){return[s.B08,s.B06,s.B04]}',
      "s7": 'function setup(){return{input:["S7"],output:{bands:1,sampleType:"FLOAT32"}}}\n'
                          'function evaluatePixel(s){return[s.S7]}',
      "f1": 'function setup(){return{input:["F1"],output:{bands:1,sampleType:"FLOAT32"}}}\n'
            'function evaluatePixel(s){return[s.F1]}'}
S2_PASSES = ["S2A_20210806T092031", "S2B_20210808T090559"]
S3_PASSES = {"S3B_20210804T082933": True, "S3A_20210804T090853": True, "S3A_20210805T084242": True,
             "S3A_20210806T081630": True, "S3B_20210806T091811": False, "S3B_20210807T085200": True,
             "S3B_20210808T082549": True, "S3A_20210808T090507": True, "S3A_20210809T083856": True,
             "S3A_20210810T081245": True, "S3B_20210810T091427": False}   # value: OLCI available (daytime passes only)


def pass_time(name):
    """Acquisition start (UTC) encoded in a pass name such as S3A_20210804T090853."""
    return datetime.strptime(name.split("_")[1], "%Y%m%dT%H%M%S")


def fetch(coll, name, path, bbox, w, h, es=None, night=False):
    """Process API request restricted to one overpass (S3: +-3 min, S2: same day) -> float GeoTIFF.
    night selects the ascending (night-side) SLSTR orbit instead of the descending (day-side) one."""
    if path.exists():
        return print("skip", path.name)
    t = pass_time(name)
    pad = timedelta(hours=12) if coll == "sentinel-2-l2a" else timedelta(minutes=3)   # S2 tile time != datatake time
    df = {"timeRange": {"from": f"{t - pad:%Y-%m-%dT%H:%M:%SZ}", "to": f"{t + pad:%Y-%m-%dT%H:%M:%SZ}"}}
    if coll == "sentinel-3-slstr": df["orbitDirection"] = "ASCENDING" if night else "DESCENDING"
    body = {"input": {"bounds": {"bbox": bbox, "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"}},
                      "data": [{"type": coll, "dataFilter": df}]},
            "output": {"width": w, "height": h, "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
            "evalscript": "//VERSION=3\n" + ES[es or coll]}
    r = requests.post(_PROCESS_URL, json=body, timeout=180, headers={"Authorization": "Bearer " + _get_token(), "Accept": "image/tiff"})
    r.raise_for_status(); path.write_bytes(r.content); print("saved", path.name, len(r.content) // 1000, "kB", flush=True)


def fetch_s2(name, folder):
    """S2 L2A true colour over the burn AOI (~13 x 16 km -> ~10 m pixels) -> <name>_s2rgb.tif."""
    fetch("sentinel-2-l2a", name, folder / f"{name}_s2rgb.tif", META["aoi"], 1320, 1570)


def fetch_slstr(name, folder):
    """SLSTR 3.7 um brightness temperature for one pass: F1 by day, S7 at night -> <name>_slstr_<channel>.tif."""
    ch = slstr_fire_channel(pass_time(name), LON, LAT)
    fetch("sentinel-3-slstr", name, folder / f"{name}_slstr_{ch}.tif", META["region"], 170, 110, es=ch, night=ch == "s7")
    return ch


def fetch_s3(name, folder, olci=True):
    """SLSTR 3.7 um for one pass, plus OLCI natural colour when the pass is in daylight and olci is set."""
    if fetch_slstr(name, folder) == "f1" and olci:   # OLCI is a reflective instrument: nothing to fetch at night
        fetch("sentinel-3-olci", name, folder / f"{name}_olci.tif", META["region"], 480, 400)


if __name__ == "__main__":
    for n in S2_PASSES:
        fetch_s2(n, DST)
    for n, olci in S3_PASSES.items():
        fetch_s3(n, DST, olci)
    for n in ["S3B_20210816T081820", "S3A_20210816T085738"]:   # original timeline passes
        fetch_slstr(n, OUT)
    print("DONE")
