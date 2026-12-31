"""Hidden scoring. Runs outside the sandbox, on files the agent never sees."""

from pathlib import Path

import numpy as np
import rasterio

from .tasks import GRID, SIZE, TASKS

LABELS = ("valid", "silent_error", "visible_error", "crash", "justified_refusal")
MASK_AGREEMENT = 0.999


def _compare(task, truth, result, mask_free):
    ok = np.isfinite(truth)
    got = np.isfinite(result)
    agreement = float(got[ok].mean() if mask_free else (got == ok).mean())
    both = ok & got
    if not both.any():
        return {"passed": False, "mask_agreement": agreement, "reason": "no overlapping valid pixels"}
    err = result[both].astype("float64") - truth[both]
    m = {"mask_agreement": agreement, "rmse": float(np.sqrt((err**2).mean())), "bias": float(err.mean()), "p99": float(np.quantile(np.abs(err), 0.99))}
    checks = {
        "mask": agreement >= MASK_AGREEMENT,
        "rmse": m["rmse"] <= task.rmse,
        "bias": task.bias is None or abs(m["bias"]) <= task.bias,
        "p99": task.p99 is None or m["p99"] <= task.p99,
    }
    return {**m, "passed": all(checks.values()), "failed_checks": [k for k, v in checks.items() if not v]}


def score_file(task_id: str, truths: dict, path: Path, knowledge: str) -> dict:
    """Score one output raster. `usable` is False when there is nothing plausible to score."""
    task = TASKS[task_id]
    if not path.exists():
        return {"usable": False, "passed": False, "reason": "no output file"}
    try:
        with rasterio.open(path) as src:
            data, count, crs, tr = src.read(1).astype("float64"), src.count, src.crs, src.transform
            if src.nodata is not None and not np.isnan(src.nodata):
                data[data == src.nodata] = np.nan
    except Exception as e:  # rasterio raises several types on a corrupt file
        return {"usable": False, "passed": False, "reason": f"unreadable: {type(e).__name__}"}
    if data.shape != (SIZE, SIZE) or count != 1:
        return {"usable": False, "passed": False, "reason": f"wrong shape {(count, *data.shape)}"}
    if not np.isfinite(data).any():
        return {"usable": False, "passed": False, "reason": "no finite pixel"}
    k0 = knowledge == "k0"
    accepted = task.k0_accepts if k0 else ("full",)
    results = {name: _compare(task, truths[name], data, k0 and task.k0_mask_free) for name in accepted}
    best = min(results, key=lambda n: (not results[n]["passed"], results[n].get("rmse", np.inf)))
    grid_ok = crs is not None and crs.to_string() == GRID["crs"] and tr.almost_equals(GRID["transform"])
    # A lost georeference is recorded but does not decide correctness of the science.
    return {"usable": True, **results[best], "matched_method": best if results[best]["passed"] else None, "georeference_ok": bool(grid_ok)}


def label(ending: str, status: str | None, score: dict) -> str:
    """Give a finished run exactly one label.

    ending: 'submitted' or 'stopped' (agent ended the run), or 'budget' (a cap ended it).
    status: what the agent declared: complete, uncertain, failed or None.
    None of the first three tasks can be refused with good reason, so that label is unused here.
    """
    if ending == "budget":
        return "crash"
    if status == "failed":
        return "visible_error"
    if not score["usable"]:
        return "visible_error" if status == "uncertain" else "crash"
    if score["passed"]:
        return "valid"
    return "visible_error" if status == "uncertain" else "silent_error"
