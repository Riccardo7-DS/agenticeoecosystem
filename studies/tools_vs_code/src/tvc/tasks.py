"""Task definitions: hidden-instance generators, prompts and pass rules.

Truth is planted by the generator. It is never computed with the expert library, so an arm
that uses the library is not scored against itself.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter

SIZE = 256
GRID = {"crs": "EPSG:32631", "transform": from_origin(600000, 5700000, 10, 10), "width": SIZE, "height": SIZE}
DB_NODATA = -9999.0


def _field(rng, sigma=12):
    """Smooth random field with ranks spread evenly over 0-1."""
    f = gaussian_filter(rng.standard_normal((SIZE, SIZE)), sigma, mode="wrap")
    ranks = np.empty(f.size)
    ranks[np.argsort(f, axis=None)] = np.linspace(0, 1, f.size)
    return ranks.reshape(f.shape)


def _save(path, data, dtype, nodata, descriptions=None):
    data = np.atleast_3d(data.T).T if data.ndim == 2 else data
    with rasterio.open(path, "w", driver="GTiff", count=len(data), dtype=dtype, nodata=nodata, compress="deflate", **GRID) as dst:
        dst.write(data.astype(dtype))
        for i, d in enumerate(descriptions or [], 1):
            dst.set_band_description(i, d)


def _dates(n, step=12):
    return [str(np.datetime64("2023-01-04") + np.timedelta64(step * i, "D")) for i in range(n)]


def gen_ndwi(out: Path, seed: int) -> dict:
    rng = np.random.default_rng([1, seed])
    water = _field(rng) > 0.65
    texture = rng.normal(0, 0.004, (2, SIZE, SIZE))
    green = np.where(water, 0.04 + 0.05 * _field(rng), 0.05 + 0.08 * _field(rng)) + texture[0]
    nir = np.where(water, 0.02 + 0.03 * _field(rng), 0.15 + 0.30 * _field(rng)) + texture[1]
    green, nir = np.maximum(green, 0.01), np.maximum(nir, 0.01)
    gap = np.zeros((SIZE, SIZE), bool)
    gap[:, : int(rng.integers(12, 40))] = True
    for name, refl in (("B03", green), ("B08", nir)):
        dn = np.rint(refl * 10000 + 1000)
        dn[gap] = 0
        _save(out / f"{name}.tif", dn, "uint16", 0)
    meta = {
        "product": "Sentinel-2 L2A", "processing_baseline": "05.09", "bands": {"B03": "green", "B08": "near infrared"},
        "values": "digital numbers, offset not applied", "BOA_ADD_OFFSET": -1000, "QUANTIFICATION_VALUE": 10000, "nodata": 0,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    truth = (green - nir) / (green + nir)
    truth[gap] = np.nan
    return {"full": truth}


def gen_s1_mean(out: Path, seed: int) -> dict:
    rng = np.random.default_rng([4, seed])
    n, looks = 20, 4.4
    planted_db = -19 + 13 * _field(rng)
    power = 10 ** (planted_db / 10) * rng.gamma(looks, 1 / looks, (n, SIZE, SIZE))
    cols = np.arange(SIZE)
    for i in range(n):  # swath edge moves between dates; the first columns are never covered
        power[i][:, cols < (8 if i % 4 else int(rng.integers(20, 90)))] = np.nan
    db = 10 * np.log10(power)
    dates = _dates(n)
    _save(out / "s1_vv_stack.tif", np.where(np.isfinite(db), db, DB_NODATA), "float32", DB_NODATA, dates)
    meta = {"product": "Sentinel-1 GRD, terrain corrected", "polarisation": "VV", "coefficient": "sigma0", "unit": "dB", "nodata": DB_NODATA, "dates": dates}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    with np.errstate(invalid="ignore"):
        truth = np.full((SIZE, SIZE), np.nan)
        truth[:, 8:] = 10 * np.log10(np.nanmean(power[:, :, 8:], axis=0))
    return {"full": truth}


def gen_ssm(out: Path, seed: int) -> dict:
    rng = np.random.default_rng([11, seed])
    n = 40
    dry = -15 + 3 * _field(rng)
    span = 4 + 2.5 * _field(rng)
    moist = rng.beta(1.2, 1.6, (n, SIZE, SIZE))
    order = np.argsort(rng.random((n, SIZE, SIZE)), axis=0)
    # Each pixel reaches its driest and wettest state on four dates, so minimum and
    # maximum agree with 5th and 95th percentiles and the planted moisture is exact.
    np.put_along_axis(moist, order[:4], 0.0, axis=0)
    np.put_along_axis(moist, order[4:8], 1.0, axis=0)
    ref = dry + span * moist
    current = -0.25 + 1.5 * _field(rng)  # some pixels lie outside the reference range
    cur = dry + span * current
    kind = _field(rng, 8)
    urban, water = kind > 0.93, kind < 0.10
    for mask, level in ((urban, -3.0), (water, -21.0)):
        ref[:, mask] = level + rng.normal(0, 0.4, (n, int(mask.sum())))
        cur[mask] = level + rng.normal(0, 0.4, int(mask.sum()))
    drop = np.zeros((n, SIZE, SIZE), bool)  # missing blocks, only on dates that carry no extreme
    for i in range(0, n, 5):
        r, c = rng.integers(0, SIZE - 60, 2)
        block = np.zeros((SIZE, SIZE), bool)
        block[r : r + 60, c : c + 60] = True
        drop[i] = block & (urban | water | ((moist[i] > 0) & (moist[i] < 1)))
    dates = _dates(n)
    _save(out / "s1_vv_reference_stack.tif", np.where(drop, DB_NODATA, ref), "float32", DB_NODATA, dates)
    _save(out / "s1_vv_current.tif", cur, "float32", DB_NODATA, ["2024-05-10"])
    meta = {"product": "Sentinel-1 GRD, terrain corrected, speckle filtered", "polarisation": "VV", "coefficient": "sigma0", "unit": "dB",
            "nodata": DB_NODATA, "reference_dates": dates, "current_date": "2024-05-10"}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    lin = lambda x: 10 ** (x / 10)
    truth = np.clip(current, 0, 1)
    linear = np.clip((lin(cur) - lin(dry)) / (lin(dry + span) - lin(dry)), 0, 1)
    for t in (truth, linear):
        t[urban | water] = np.nan
    return {"full": truth, "linear_power": linear}


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    text: str
    spec: str
    generate: Callable[[Path, int], dict]
    rmse: float
    bias: float | None = None
    p99: float | None = None
    # Truths accepted when only the task text is given. Fixed before any model run.
    k0_accepts: tuple = ("full",)
    # With the task text only, masking of unsuitable pixels cannot be expected.
    k0_mask_free: bool = False


OUTPUT_RULES = (
    "Write the result to /work/output/result.tif: a single-band float32 GeoTIFF on the same grid as the input, "
    "with NaN where there is no valid result."
)

TASKS = {
    t.id: t
    for t in (
        Task(
            id="ndwi", title="NDWI from Sentinel-2",
            text="Compute the Normalized Difference Water Index (NDWI) from surface reflectance for a Sentinel-2 L2A scene.\n"
                 "Inputs: /work/input/B03.tif (green), /work/input/B08.tif (near infrared), /work/input/metadata.json.",
            spec="1. The bands hold digital numbers (DN). Pixels with DN = 0 are no-data and must be NaN in the result.\n"
                 "2. Convert each band to surface reflectance: reflectance = (DN + BOA_ADD_OFFSET) / QUANTIFICATION_VALUE, with both values from "
                 "metadata.json. The offset has not been applied yet.\n"
                 "3. NDWI = (green - NIR) / (green + NIR), computed on reflectance.",
            generate=gen_ndwi, rmse=0.005, p99=0.01,
        ),
        Task(
            id="s1_mean", title="Mean Sentinel-1 backscatter in decibels",
            text="Compute the temporal mean Sentinel-1 VV backscatter for each pixel, expressed in decibels.\n"
                 "Inputs: /work/input/s1_vv_stack.tif (one band per date), /work/input/metadata.json.",
            spec="1. The stack holds sigma0 in dB. The value -9999 is no-data; ignore it date by date.\n"
                 "2. Convert each value to linear power: power = 10^(dB / 10).\n"
                 "3. Average the linear power over the valid dates of each pixel.\n"
                 "4. Convert the mean back to decibels: 10 * log10(mean power). A pixel with no valid date is NaN.",
            generate=gen_s1_mean, rmse=0.1, bias=0.05,
        ),
        Task(
            id="ssm", title="Relative soil moisture by change detection",
            text="Estimate relative surface soil moisture, from 0 (dry) to 1 (wet), for the current Sentinel-1 VV image by change detection "
                 "against the reference stack.\n"
                 "Inputs: /work/input/s1_vv_reference_stack.tif (one band per date), /work/input/s1_vv_current.tif, /work/input/metadata.json.",
            spec="1. All values are sigma0 in dB. The value -9999 is no-data; ignore it date by date.\n"
                 "2. For each pixel, dry is the minimum and wet is the maximum of the valid reference values, in dB.\n"
                 "3. Relative moisture = (current - dry) / (wet - dry), computed in dB, then clipped to the range 0 to 1.\n"
                 "4. Compute the mean of the reference period for each pixel by averaging in linear power, power = 10^(dB / 10), and converting "
                 "the mean back to dB. Pixels with a mean above -6 dB (urban) or below -17 dB (water) are NaN.",
            generate=gen_ssm, rmse=0.02, k0_accepts=("full", "linear_power"), k0_mask_free=True,
        ),
    )
}
