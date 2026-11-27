"""Exit 1 unless every rebuilt MSG cube passes its checks (an `acquisitions_predicted` fail is tolerated, as in
experiment_events.py) and holds SEVIRI slots only at 08-18 UTC on the 2 h grid, every day of its window."""
import json, re, sys
from datetime import datetime, timedelta
from pathlib import Path

CUBES = [f"{e}{n}" for e in ("EMSR527_6", "EMSR674_1", "EMSR676_1", "EMSR677_1") for n in ("", "NEG60")] + ["EMSR686_1", "EMSR760_1"]
KEEP = set(range(8, 19, 2))
ok = True
for ev in CUBES:
    cube = Path("output/eventcube") / ev
    checks = json.loads((cube / "checks.json").read_text())
    fails = [k for k, v in checks["checks"].items() if v["status"] == "fail" and k != "acquisitions_predicted"]
    hours = {}
    for t in (cube / "rasters").glob("*SEVIRI_IR039_*.tif"):
        s = datetime.strptime(re.search(r"IR039_(\d{8}T\d{6})", t.name).group(1), "%Y%m%dT%H%M%S") + timedelta(minutes=30)
        hours.setdefault(s.date(), set()).add(s.hour)
    off = sorted({h for hs in hours.values() for h in hs} - KEEP)
    run = json.loads((cube / "event.json").read_text())["run"]
    good = not fails and not off and run.get("geo_step_h") == 2 and run.get("geo_hours") == [8, 18]
    ok &= good
    print(f"{ev:16} {'OK ' if good else 'BAD'} days {len(hours):3}  IR slots {sum(map(len, hours.values())):4}  off-grid {off}  failed checks {fails}")
sys.exit(0 if ok else 1)
