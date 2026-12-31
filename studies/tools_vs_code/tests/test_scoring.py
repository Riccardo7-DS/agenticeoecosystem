"""The scoring must accept correct methods and reject every planted error, on two instances."""

import numpy as np
import pytest
import rasterio
from implementations import CORRECT, FAULTS

from tvc.library import eo_methods as lib
from tvc.scoring import label, score_file
from tvc.tasks import GRID, TASKS

SEEDS = (0, 1)


def save(path, a):
    with rasterio.open(path, "w", driver="GTiff", count=1, dtype="float32", nodata=np.nan, **GRID) as d:
        d.write(a.astype("float32"), 1)


@pytest.fixture(scope="module")
def instance(tmp_path_factory):
    made = {}

    def get(task, seed):
        if (task, seed) not in made:
            d = tmp_path_factory.mktemp(f"{task}{seed}")
            made[task, seed] = d, TASKS[task].generate(d, seed)
        return made[task, seed]

    return get


def run_library(task, d, out):
    p = lambda n: str(d / n)
    return {
        "ndwi": lambda: lib.compute_ndwi(p("B03.tif"), p("B08.tif"), p("metadata.json"), str(out)),
        "s1_mean": lambda: lib.temporal_mean_backscatter(p("s1_vv_stack.tif"), str(out)),
        "ssm": lambda: lib.relative_soil_moisture(p("s1_vv_reference_stack.tif"), p("s1_vv_current.tif"), str(out)),
    }[task]()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("task", TASKS)
def test_two_correct_versions_pass(task, seed, instance, tmp_path):
    d, truth = instance(task, seed)
    run_library(task, d, tmp_path / "lib.tif")
    save(tmp_path / "second.tif", CORRECT[task](d))
    for name in ("lib", "second"):
        for k in ("full", "k0"):
            s = score_file(task, truth, tmp_path / f"{name}.tif", k)
            print(task, seed, name, k, s)
            assert s["passed"], (name, k, s)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("task,fault", [(t, f) for t in FAULTS for f in FAULTS[t]])
def test_planted_errors_fail(task, fault, seed, instance, tmp_path):
    d, truth = instance(task, seed)
    save(tmp_path / "bad.tif", FAULTS[task][fault](d))
    s = score_file(task, truth, tmp_path / "bad.tif", "full")
    print(task, seed, fault, s)
    assert s["usable"] and not s["passed"]
    # Fixed in advance: with the task text only, these two choices are legitimate for soil moisture.
    k0 = score_file(task, truth, tmp_path / "bad.tif", "k0")
    assert k0["passed"] == (fault in ("scaled in linear power", "no urban or water mask")), k0


def test_labels():
    good, bad, none = {"usable": True, "passed": True}, {"usable": True, "passed": False}, {"usable": False, "passed": False}
    assert label("submitted", "complete", good) == "valid"
    assert label("submitted", "uncertain", good) == "valid"
    assert label("submitted", "complete", bad) == "silent_error"
    assert label("stopped", None, bad) == "silent_error"
    assert label("submitted", "uncertain", bad) == "visible_error"
    assert label("submitted", "failed", good) == "visible_error"
    assert label("submitted", "complete", none) == "crash"
    assert label("budget", None, good) == "crash"
