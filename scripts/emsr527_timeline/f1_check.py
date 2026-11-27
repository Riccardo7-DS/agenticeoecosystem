import json, requests, numpy as np, rasterio, io, glob
from dotenv import load_dotenv; load_dotenv(".env")
for f in sorted(glob.glob("output/emsr527_6_timeline/aug04-10/*s7.tif"))[:3]:
    a = rasterio.open(f).read(1); a = a[a > 0]; print(f[-30:], "S7 pct 1/50/99/max", np.percentile(a, [1, 50, 99]).round(1), a.max().round(1), "n>=312:", (a >= 312).sum(), flush=True)
from agenticeoecosystem.servers.cdse_geocode.helper import _get_token, _PROCESS_URL
print("imported", flush=True)
REGION = json.load(open("output/emsr527_6_timeline/meta.json"))["region"]
body = {"input": {"bounds": {"bbox": REGION, "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"}},
        "data": [{"type": "sentinel-3-slstr", "dataFilter": {"timeRange": {"from": "2021-08-07T08:49:00Z", "to": "2021-08-07T08:55:00Z"}, "orbitDirection": "DESCENDING"}}]},
        "output": {"width": 170, "height": 110, "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
        "evalscript": '//VERSION=3\nfunction setup(){return{input:["F1","S7"],output:{bands:2,sampleType:"FLOAT32"}}}\nfunction evaluatePixel(s){return[s.F1,s.S7]}'}
r = requests.post(_PROCESS_URL, json=body, timeout=120, headers={"Authorization": "Bearer " + _get_token(), "Accept": "image/tiff"})
print(r.status_code, r.text[:300] if r.status_code != 200 else "", flush=True)
if r.ok:
    f1, s7 = rasterio.open(io.BytesIO(r.content)).read()
    for n, a in (("F1", f1), ("S7", s7)):
        a = a[a > 0]; print(n, "pct 1/50/99/max", np.percentile(a, [1, 50, 99]).round(1), a.max().round(1), flush=True)
