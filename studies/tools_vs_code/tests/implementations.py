"""Second correct implementations and planted errors, used only to test the scoring.

Written in a different style from the expert library: per pixel, standard library maths.
They have the same author as the library, so they do not replace an independent expert.
"""

import json
import math

import numpy as np
import rasterio


def rd(p):
    with rasterio.open(p) as s:
        return s.read().tolist()


def per_pixel(fn, *cubes):
    rows, cols = len(cubes[0][0]), len(cubes[0][0][0])
    return np.array([[fn(*[[b[r][c] for b in cube] for cube in cubes]) for c in range(cols)] for r in range(rows)])


def good_db_mean(v, nodata=-9999):
    v = [x for x in v if x != nodata]
    if not v:
        return math.nan
    top = max(v)  # factor out the largest term
    return top + 10 * math.log10(math.fsum(math.exp((x - top) * math.log(10) / 10) for x in v) / len(v))


def ndwi(d, offset=True, twice=False, swap=False, keep_nodata=False):
    m = json.loads((d / "metadata.json").read_text())
    o = m["BOA_ADD_OFFSET"] * (offset + twice)

    def px(g, n):
        if g[0] == 0 and not keep_nodata:
            return math.nan
        a, b = g[0] + o, n[0] + o
        if swap:
            a, b = b, a
        return 1 - 2 * b / (a + b) if a + b else math.nan

    return per_pixel(px, rd(d / "B03.tif"), rd(d / "B08.tif"))


def s1(d, mode="ok"):
    def px(v):
        w = v if mode == "nodata_kept" else [x for x in v if x != -9999]
        if not w:
            return math.nan
        if mode == "db_mean":
            return sum(w) / len(w)
        if mode == "median":
            return sorted(w)[len(w) // 2]
        if mode == "linear_out":
            return 10 ** (good_db_mean(w) / 10)
        return good_db_mean(w, None)

    return per_pixel(px, rd(d / "s1_vv_stack.tif"))


def ssm(d, linear=False, clip=True, mask=True, keep_nodata=False, invert=False):
    f = (lambda x: 10 ** (x / 10)) if linear else (lambda x: x)

    def px(ref, cur):
        v = ref if keep_nodata else [x for x in ref if x != -9999]
        if mask and not -17 <= good_db_mean(v) <= -6:
            return math.nan
        lo, hi = f(min(v)), f(max(v))
        s = (f(cur[0]) - lo) / (hi - lo)
        s = 1 - s if invert else s
        return min(1.0, max(0.0, s)) if clip else s

    return per_pixel(px, rd(d / "s1_vv_reference_stack.tif"), rd(d / "s1_vv_current.tif"))


CORRECT = {"ndwi": ndwi, "s1_mean": s1, "ssm": ssm}
FAULTS = {
    "ndwi": {
        "offset ignored": lambda d: ndwi(d, offset=False),
        "offset applied twice": lambda d: ndwi(d, twice=True),
        "bands swapped": lambda d: ndwi(d, swap=True),
        "no-data kept": lambda d: ndwi(d, keep_nodata=True),
    },
    "s1_mean": {
        "averaged in dB": lambda d: s1(d, "db_mean"),
        "median": lambda d: s1(d, "median"),
        "no-data averaged": lambda d: s1(d, "nodata_kept"),
        "left in linear power": lambda d: s1(d, "linear_out"),
    },
    "ssm": {
        "scaled in linear power": lambda d: ssm(d, linear=True),
        "not clipped": lambda d: ssm(d, clip=False),
        "no urban or water mask": lambda d: ssm(d, mask=False),
        "no-data used as minimum": lambda d: ssm(d, keep_nodata=True, mask=False),
        "wet and dry inverted": lambda d: ssm(d, invert=True),
    },
}
