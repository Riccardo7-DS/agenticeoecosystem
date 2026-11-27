"""Fetch MSG SEVIRI scenes for EMSR527_6 via EUMETSAT Data Tailor, cropped to REGION and limited to the
fire-RGB channels (VIS0.8, NIR1.6, IR3.9). Usage: dt_msg.py [--test] [--vis06|--hrv] [--days=4-10]  (--test = first slot only; --vis06 = only VIS0.6 into *_vis06.nc; --hrv = only the 1 km HRV into *_hrv.nc)."""
import os, sys, time, shutil
from datetime import datetime, timedelta
from pathlib import Path
import eumdac
from eumdac.tailor_models import Chain
from dotenv import load_dotenv; load_dotenv(".env")

OUT = Path("output/emsr527_6_timeline/msg_tailored"); OUT.mkdir(parents=True, exist_ok=True)
W, S, E, N = 22.4, 38.3, 24.1, 39.4                       # REGION (deg), same as the earlier panels
D0, D1 = (map(int, next(a for a in sys.argv if a.startswith("--days=")).split("=")[1].split("-")) if any(a.startswith("--days=") for a in sys.argv) else (10, 15))
SLOTS = [datetime(2021, 8, d, h) for d in range(D0, D1 + 1) for h in (6, 18)]  # 12-hourly, UTC; --days=4-10 for Aug 4-10
VIS06, HRV = "--vis06" in sys.argv, "--hrv" in sys.argv
BANDS, SUFFIX = ((["channel_1"], "_vis06") if VIS06 else (["hrv"], "_hrv") if HRV   # VIS0.6 | HRV (1 km)
                 else (["channel_2", "channel_3", "channel_4"], ""))                       # | VIS0.8, NIR1.6, IR3.9
CHAIN = Chain(product="HRSEVIRI", format="netcdf4", projection="geographic",
              roi={"NSWE": [N, S, W, E]}, filter={"bands": BANDS})

tok = eumdac.AccessToken((os.environ["EUMETSAT_CONSUMER_KEY"], os.environ["EUMETSAT_CONSUMER_SECRET"]))
coll = eumdac.DataStore(tok).get_collection("EO:EUM:DAT:MSG:HRSEVIRI")
tailor = eumdac.DataTailor(tok)


def nearest_product(slot):
    """Full-disk scan whose sensing end is closest to the slot time."""
    prods = list(coll.search(dtstart=slot - timedelta(minutes=15), dtend=slot + timedelta(minutes=15)))
    return min(prods, key=lambda p: abs(p.sensing_end - slot))


def run(slot):
    """Submit one customisation, wait for it, download the cropped NetCDF, and delete the server job."""
    dst = OUT / f"MSG_{slot:%Y%m%dT%H%M}{SUFFIX}.nc"
    if dst.exists():
        return f"skip {dst.name}"
    prod = nearest_product(slot)
    cust = tailor.new_customisation(prod, CHAIN)
    while cust.status not in ("DONE", "FAILED", "KILLED", "DELETED"):
        time.sleep(10)
    if cust.status != "DONE":
        msg = f"{cust.status} {slot} {prod}: {cust.logfile[-500:]}"
        cust.delete(); return msg
    nc = next(o for o in cust.outputs if o.endswith(".nc"))
    with cust.stream_output(nc) as src, open(dst, "wb") as f:
        shutil.copyfileobj(src, f)
    cust.delete()
    return f"ok {dst.name} <- {prod} ({dst.stat().st_size / 1e3:.0f} kB)"


for s in SLOTS[:1] if "--test" in sys.argv else SLOTS:
    print(run(s), flush=True)
print("DONE")
