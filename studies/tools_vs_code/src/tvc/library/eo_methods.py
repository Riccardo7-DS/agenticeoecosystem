"""Expert implementations, written once and used by two arms.

The Tool arm calls these through MCP. The Library arm imports this file inside the sandbox.
This is the only study file an agent can ever see, so it must not mention truth, scoring or tolerances.
"""

import json

import numpy as np
import rasterio

NODATA_OUT = np.nan


def _write(path, data, profile):
    profile = {**profile, "driver": "GTiff", "count": 1, "dtype": "float32", "nodata": NODATA_OUT}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype("float32"), 1)
    ok = data[np.isfinite(data)]
    if ok.size == 0:
        return {"output_path": path, "valid_pixels": 0}
    return {
        "output_path": path,
        "valid_pixels": int(ok.size),
        "min": round(float(ok.min()), 4),
        "mean": round(float(ok.mean()), 4),
        "max": round(float(ok.max()), 4),
    }


def _read(path):
    with rasterio.open(path) as src:
        data = src.read().astype("float64")
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
        return data, src.profile


def compute_ndwi(green_path: str, nir_path: str, metadata_path: str, output_path: str) -> dict:
    """Compute NDWI, (green - NIR) / (green + NIR), from Sentinel-2 L2A digital numbers.

    Digital numbers are converted to surface reflectance first, with the offset and
    quantification value in the metadata file. No-data pixels become NaN.

    Args:
        green_path: GeoTIFF of band B03, digital numbers.
        nir_path: GeoTIFF of band B08, digital numbers.
        metadata_path: JSON file with the scene metadata.
        output_path: GeoTIFF to write, float32, unitless, between -1 and 1.
    """
    with open(metadata_path) as f:
        meta = json.load(f)
    green, profile = _read(green_path)
    nir, _ = _read(nir_path)
    offset, scale = meta["BOA_ADD_OFFSET"], meta["QUANTIFICATION_VALUE"]
    g, n = (green[0] + offset) / scale, (nir[0] + offset) / scale
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = (g - n) / (g + n)
    ndwi[~np.isfinite(ndwi)] = np.nan
    return _write(output_path, ndwi, profile)


def temporal_mean_backscatter(stack_path: str, output_path: str) -> dict:
    """Compute the temporal mean of a Sentinel-1 backscatter stack given in decibels.

    Values are converted to linear power, averaged over the valid dates of each pixel, and
    converted back to decibels. A pixel with no valid date becomes NaN.

    Args:
        stack_path: GeoTIFF with one band per date, backscatter in dB.
        output_path: GeoTIFF to write, float32, mean backscatter in dB.
    """
    stack, profile = _read(stack_path)
    power = 10 ** (stack / 10)
    valid = np.isfinite(power)
    count = valid.sum(axis=0)
    total = np.where(valid, power, 0).sum(axis=0)
    mean = np.full(count.shape, np.nan)
    np.divide(total, count, out=mean, where=count > 0)
    return _write(output_path, 10 * np.log10(mean), profile)


def relative_soil_moisture(reference_stack_path: str, current_path: str, output_path: str) -> dict:
    """Estimate relative surface soil moisture from Sentinel-1 VV by change detection.

    For each pixel, the current backscatter is scaled between the minimum (dry) and maximum
    (wet) of the reference period, in decibels, and clipped to 0-1. Pixels whose reference
    mean, averaged in linear power, is above -6 dB (urban) or below -17 dB (water) become NaN.

    Args:
        reference_stack_path: GeoTIFF with one band per reference date, VV backscatter in dB.
        current_path: GeoTIFF of the current VV backscatter in dB.
        output_path: GeoTIFF to write, float32, 0 (dry) to 1 (wet).
    """
    ref, _ = _read(reference_stack_path)
    cur, profile = _read(current_path)
    valid = np.isfinite(ref)
    count = valid.sum(axis=0)
    dry = np.where(valid, ref, np.inf).min(axis=0)
    wet = np.where(valid, ref, -np.inf).max(axis=0)
    mean = np.full(count.shape, np.nan)
    np.divide(np.where(valid, 10 ** (ref / 10), 0).sum(axis=0), count, out=mean, where=count > 0)
    mean_db = 10 * np.log10(mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        ssm = np.clip((cur[0] - dry) / (wet - dry), 0, 1)
    ssm[(mean_db > -6) | (mean_db < -17) | ~np.isfinite(mean_db) | ~np.isfinite(ssm)] = np.nan
    return _write(output_path, ssm, profile)
