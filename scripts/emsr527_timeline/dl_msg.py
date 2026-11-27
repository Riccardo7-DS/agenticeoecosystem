"""Download all MSG SEVIRI L1.5 slots in the two 4-h pre-event windows for EMSR527_6."""
import os, zipfile, io, shutil
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import eumdac
from dotenv import load_dotenv; load_dotenv(".env")

OUT = Path("output/emsr527_6_timeline/msg"); OUT.mkdir(parents=True, exist_ok=True)
W = [(datetime(2021,8,16,5,20,31), datetime(2021,8,16,9,20,31)),
     (datetime(2021,8,18,0,31,45), datetime(2021,8,18,4,31,45))]
tok = eumdac.AccessToken((os.environ["EUMETSAT_CONSUMER_KEY"], os.environ["EUMETSAT_CONSUMER_SECRET"]))
coll = eumdac.DataStore(tok).get_collection("EO:EUM:DAT:MSG:HRSEVIRI")
prods = [p for a, b in W for p in coll.search(dtstart=a, dtend=b)]
print(len(prods), "products", flush=True)

def get(p):
    nat = next(e for e in p.entries if e.endswith(".nat"))
    dst = OUT / Path(nat).name
    if dst.exists(): return f"skip {dst.name}"
    with p.open(entry=nat) as src, open(str(dst) + ".part", "wb") as f:
        shutil.copyfileobj(src, f)
    os.rename(str(dst) + ".part", dst)
    return f"ok {dst.name} {dst.stat().st_size/1e6:.0f} MB"

with ThreadPoolExecutor(4) as ex:
    for r in ex.map(get, prods): print(r, flush=True)
print("DONE")
