"""ImpactMesh samples of the event, mosaicked from 256 px tiles onto the AOI grid."""
import numpy as np
import rasterio
import xarray as xr

from ..config import AOI_PIXEL_M, EVENT_TIMESTEP
from .base import Acquisition, Fetcher


class ImpactMeshFetcher(Fetcher):
    """One ImpactMesh modality (S2L2A, S1RTC: four time steps each; MASK, DEM: one raster stamped with the event time)."""

    def __init__(self, product):
        self.product = product
        self.modality = product.collection
        self.is_series = self.modality in ("S2L2A", "S1RTC")

    def search(self, event, start=None, end=None):
        """All four ImpactMesh time steps (they define the event, so the window does not filter them), or the single label."""
        if not self.is_series:
            return [Acquisition(self.product, "IMPACTMESH", event.times("S2L2A")[EVENT_TIMESTEP])]
        return [Acquisition(self.product, platform, time, orbit=orbit.upper())
                for platform, time, orbit in zip(event.platforms(self.modality), event.times(self.modality),
                                                 event._reference[self.modality]["orbits"])]

    def fetch(self, event, acquisition):
        """Paste every tile at its place on the AOI grid; pixels no tile covers stay NaN."""
        grid = event.aoi
        out = np.full((len(self.product.bands), grid.height, grid.width), np.nan, np.float32)
        step = event.times(self.modality).index(acquisition.time) if self.is_series else None
        for (x, y), path in event.tiles(self.modality).items():
            tile = self._read(path, step)
            col, row = round((x - AOI_PIXEL_M / 2 - grid.x_min) / AOI_PIXEL_M), round((grid.y_max - y - AOI_PIXEL_M / 2) / AOI_PIXEL_M)
            out[:, row:row + tile.shape[1], col:col + tile.shape[2]] = tile
        return out

    def _read(self, path, step):
        """One tile as float32 (band, y, x) with the file's no-data value turned into NaN."""
        if self.is_series:
            ds = xr.open_zarr(path)
            tile = ds["bands"].isel(time=step).values.astype(np.float32)
            fill = ds.attrs.get("_FillValue")
            if fill is not None:
                tile[tile == float(fill)] = np.nan
            if not bool(ds["data_mask"].values[step]):        # the whole time step is flagged invalid for this tile
                tile[:] = np.nan
            return tile
        with rasterio.open(path) as src:
            tile = src.read().astype(np.float32)
            if src.nodata is not None:
                tile[tile == src.nodata] = np.nan
        return tile
