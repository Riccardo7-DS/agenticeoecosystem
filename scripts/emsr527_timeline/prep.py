"""Mosaic EMSR527_6 S1/S2 tiles (all 4 timesteps) and fetch S3 OLCI/SLSTR for the 2 overpasses."""
import glob, json, numpy as np, xarray as xr, requests
from pathlib import Path
from pyproj import Transformer
from dotenv import load_dotenv; load_dotenv(".env")
from agenticeoecosystem.servers.cdse_geocode.helper import _get_token, _PROCESS_URL

OUT = Path("output/emsr527_6_timeline"); OUT.mkdir(parents=True, exist_ok=True)
REGION = [22.4, 38.3, 24.1, 39.4]  # regional bbox (W,S,E,N) shared by S3 and MSG panels

def mosaic(mod, var):
    """Place every 256x256 tile on a common 10 m UTM grid -> (time, band, y, x) array."""
    dss = [xr.open_zarr(f) for f in sorted(glob.glob(f"data/ImpactMesh-Fire/data/{mod}/EMSR527_6_*"))]
    x0 = min(float(d.x.min()) for d in dss); x1 = max(float(d.x.max()) for d in dss)
    y0 = min(float(d.y.min()) for d in dss); y1 = max(float(d.y.max()) for d in dss)
    nx, ny = round((x1 - x0) / 10) + 1, round((y1 - y0) / 10) + 1
    nb = dss[0][var].shape[1]
    arr = np.full((4, nb, ny, nx), np.nan, np.float32)
    times = []
    for d in dss:
        ix = int(round((float(d.x.min()) - x0) / 10)); iy = int(round((y1 - float(d.y.max())) / 10))
        arr[:, :, iy:iy + d.sizes["y"], ix:ix + d.sizes["x"]] = d[var].values
        times.append([str(t)[:16] for t in d.time.values])
    return arr, (x0 - 5, x1 + 5, y0 - 5, y1 + 5), dss[0], times

s2, ext, d2, t2 = mosaic("S2L2A", "bands")
bi = [list(d2.band.values).index(b) for b in ("B04", "B03", "B02")]
np.savez_compressed(OUT / "s2_rgb.npz", rgb=s2[:, bi], extent=ext, times=np.array(t2))
s1, ext1, _, t1 = mosaic("S1RTC", "bands")
np.savez_compressed(OUT / "s1.npz", vvvh=s1, extent=ext1, times=np.array(t1))

tr = Transformer.from_crs(32634, 4326, always_xy=True)
lon, lat = tr.transform([ext[0], ext[1], ext[1], ext[0]], [ext[2], ext[2], ext[3], ext[3]])
aoi = [min(lon), min(lat), max(lon), max(lat)]
print("tiles AOI lon/lat", aoi)

ES_OLCI = """//VERSION=3
function setup(){return{input:["B04","B06","B08"],output:{bands:3,sampleType:"FLOAT32"}}}
function evaluatePixel(s){return[s.B08,s.B06,s.B04]}"""
ES_SLSTR = """//VERSION=3
function setup(){return{input:["S7"],output:{bands:1,sampleType:"FLOAT32"}}}
function evaluatePixel(s){return[s.S7]}"""

def fetch(coll, es, t0, t1, path, w=480, h=400):
    """Process API request restricted to one overpass (narrow timeRange) -> float GeoTIFF."""
    df = {"timeRange": {"from": t0, "to": t1}}
    if coll == "sentinel-3-slstr": df["orbitDirection"] = "DESCENDING"
    body = {"input": {"bounds": {"bbox": REGION, "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"}},
                      "data": [{"type": coll, "dataFilter": df}]},
            "output": {"width": w, "height": h, "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
            "evalscript": es}
    r = requests.post(_PROCESS_URL, json=body, timeout=120,
                      headers={"Authorization": "Bearer " + _get_token(), "Accept": "image/tiff"})
    r.raise_for_status(); Path(path).write_bytes(r.content); print("saved", path)

passes = {"S3B_20210816T081820": ("2021-08-16T08:17:00Z", "2021-08-16T08:22:00Z"),
          "S3A_20210816T085738": ("2021-08-16T08:56:00Z", "2021-08-16T09:01:00Z")}
for name, (a, b) in passes.items():
    fetch("sentinel-3-olci", ES_OLCI, a, b, OUT / f"{name}_olci.tif")
    fetch("sentinel-3-slstr", ES_SLSTR, a, b, OUT / f"{name}_slstr_s7.tif", w=170, h=110)
json.dump({"aoi": aoi, "region": REGION}, open(OUT / "meta.json", "w"))
