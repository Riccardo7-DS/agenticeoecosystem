"""Output files: naming convention, cloud-optimised GeoTIFFs and the manifest that indexes them.

Name: {eventID}_{subeventID}_{satellite}_{instrument}_{product}_{timestamp}_{grid}_{UTMzone}.tif
e.g.  EMSR527_6_S3A_SLSTR_BT37_20210804T090853_region_34N.tif"""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import rasterio
from pyorbital.astronomy import sun_zenith_angle

from .config import NODATA, STAMP

NAME_FIELDS = ("event_id", "subevent_id", "satellite", "instrument", "product", "timestamp", "grid", "utm_zone")


def file_name(event, acquisition):
    """File name (no folder) of an acquisition, following the naming convention."""
    grid, product = event.grid(acquisition.product), acquisition.product
    return "_".join((event.event_id, event.subevent_id, acquisition.satellite, product.instrument, product.name,
                     acquisition.time.strftime(STAMP), grid.name, grid.utm_zone)) + ".tif"


def parse_name(name):
    """File name -> dict of its eight fields (timestamp as datetime)."""
    fields = dict(zip(NAME_FIELDS, name.removesuffix(".tif").split("_"), strict=True))
    fields["timestamp"] = datetime.strptime(fields["timestamp"], STAMP)
    return fields


def raster_dir(event):
    """Folder holding the event's GeoTIFFs."""
    return event.out_dir / "rasters"


def write_raster(event, acquisition, pixels):
    """Write (band, y, x) float32 pixels as a COG with band names, units and provenance in the tags; returns the path."""
    grid, product = event.grid(acquisition.product), acquisition.product
    path = raster_dir(event) / file_name(event, acquisition)
    path.parent.mkdir(parents=True, exist_ok=True)
    lon, lat = grid.centre_lonlat
    profile = {"driver": "COG", "dtype": "float32", "count": pixels.shape[0], "height": grid.height, "width": grid.width,
               "crs": f"EPSG:{grid.epsg}", "transform": grid.transform, "nodata": NODATA, "compress": "deflate"}
    with rasterio.open(path, "w", **profile) as tif:
        tif.write(pixels.astype(np.float32))
        tif.descriptions = product.bands
        tif.update_tags(UNITS=product.units, ORBIT=acquisition.orbit, SOURCE_IDS=json.dumps(acquisition.source_ids),
                        VALID_FRACTION=f"{np.isfinite(pixels).mean():.4f}",
                        SUN_ZENITH_DEG=f"{float(sun_zenith_angle(acquisition.time, lon, lat)):.2f}")
    return path


def build_manifest(event):
    """Index every GeoTIFF of the event into manifest.parquet (and .csv): name fields, geometry and tags, one row per file.

    Built from the files alone, so it is always consistent with what is on disk."""
    rows = []
    for path in sorted(raster_dir(event).glob("*.tif")):
        with rasterio.open(path) as tif:
            tags, bounds = tif.tags(), tif.bounds
            rows.append({"file": f"rasters/{path.name}", **parse_name(path.name), "epsg": tif.crs.to_epsg(),
                         "x_min": bounds.left, "y_min": bounds.bottom, "x_max": bounds.right, "y_max": bounds.top,
                         "pixel_m": tif.res[0], "width": tif.width, "height": tif.height,
                         "bands": ",".join(tif.descriptions), "units": tags["UNITS"], "orbit": tags.get("ORBIT", ""),
                         "valid_fraction": float(tags["VALID_FRACTION"]), "sun_zenith_deg": float(tags["SUN_ZENITH_DEG"]),
                         "source_ids": tags["SOURCE_IDS"]})
    manifest = pd.DataFrame(rows).sort_values(["timestamp", "instrument", "product"]).reset_index(drop=True)
    manifest.to_parquet(event.out_dir / "manifest.parquet", index=False)
    manifest.to_csv(event.out_dir / "manifest.csv", index=False)
    return manifest
