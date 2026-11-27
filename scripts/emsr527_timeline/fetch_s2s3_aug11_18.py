"""Fetch S2 L2A true colour and S3 SLSTR 3.7 um + OLCI for the daytime passes of Aug 11-18 2021 over EMSR527_6,
extending the Aug 4-10 set of fetch_s2s3.py at the same cadence (every S2 pass, every daytime S3 pass). Files go to
modality_analysis/optical/ so the Aug 4-10 folder and its grid stay as they are. The two Aug 16 S3 passes are not
listed: they are already in the timeline root. Run from agenticeoecosystem/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_s2s3 import OUT, fetch_s2, fetch_s3

DST = OUT / "modality_analysis" / "optical"; DST.mkdir(parents=True, exist_ok=True)
S2_PASSES = ["S2B_20210811T092029", "S2A_20210813T090601", "S2A_20210816T092031", "S2B_20210818T090559"]
S3_PASSES = ["S3B_20210811T084815", "S3B_20210812T082205", "S3A_20210812T090122", "S3A_20210813T083511",
             "S3A_20210814T080900", "S3B_20210814T091042", "S3B_20210815T084431", "S3A_20210817T083127",
             "S3B_20210818T090658"]

for name in S2_PASSES:
    fetch_s2(name, DST)
for name in S3_PASSES:
    fetch_s3(name, DST)
print("DONE")
