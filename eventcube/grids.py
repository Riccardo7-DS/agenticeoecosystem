"""The two target grids of an event, both in the AOI's UTM zone: 'aoi' (10 m) and 'region' (shared by S3 and MSG/MTG)."""
from dataclasses import dataclass

import numpy as np
from pyproj import Transformer
from rasterio.transform import from_origin

from .config import REGION_SIZE_M, REGION_SNAP_M


@dataclass(frozen=True)
class Grid:
    """A north-up raster grid: upper-left corner (m), pixel size (m) and shape (px) in a UTM CRS."""
    name: str
    epsg: int
    x_min: float
    y_max: float
    pixel_m: float
    width: int
    height: int

    @property
    def bounds(self):
        """(x_min, y_min, x_max, y_max) in metres."""
        return (self.x_min, self.y_max - self.height * self.pixel_m, self.x_min + self.width * self.pixel_m, self.y_max)

    @property
    def transform(self):
        """Affine transform of the grid."""
        return from_origin(self.x_min, self.y_max, self.pixel_m, self.pixel_m)

    @property
    def utm_zone(self):
        """UTM zone label for file names, e.g. '34N' for EPSG:32634 and '18S' for EPSG:32718."""
        return f"{self.epsg % 100:02d}{'N' if self.epsg // 100 == 326 else 'S'}"

    @property
    def lonlat_bbox(self):
        """[west, south, east, north] in degrees enclosing the grid."""
        x0, y0, x1, y1 = self.bounds
        to_lonlat = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        lon, lat = to_lonlat.transform([x0, x1, x1, x0, (x0 + x1) / 2, (x0 + x1) / 2], [y0, y0, y1, y1, y0, y1])
        return [min(lon), min(lat), max(lon), max(lat)]

    @property
    def centre_lonlat(self):
        """(lon, lat) of the grid centre in degrees."""
        x0, y0, x1, y1 = self.bounds
        return Transformer.from_crs(self.epsg, 4326, always_xy=True).transform((x0 + x1) / 2, (y0 + y1) / 2)

    @property
    def pixel_centres_lonlat(self):
        """(lon, lat) arrays of shape (height, width): geographic position of every pixel centre, in degrees."""
        x = self.x_min + (np.arange(self.width) + 0.5) * self.pixel_m
        y = self.y_max - (np.arange(self.height) + 0.5) * self.pixel_m
        return Transformer.from_crs(self.epsg, 4326, always_xy=True).transform(*np.meshgrid(x, y))

    def with_pixel(self, pixel_m):
        """The same footprint at another pixel size (the footprint must be a multiple of it)."""
        x0, y0, x1, y1 = self.bounds
        return Grid(self.name, self.epsg, x0, y1, pixel_m, round((x1 - x0) / pixel_m), round((y1 - y0) / pixel_m))


def region_grid(aoi: Grid, pixel_m=REGION_SNAP_M) -> Grid:
    """REGION_SIZE_M square centred on the AOI, snapped to REGION_SNAP_M so all regional pixel sizes share it exactly."""
    x0, y0, x1, y1 = aoi.bounds
    half = REGION_SIZE_M / 2
    left = round(((x0 + x1) / 2 - half) / REGION_SNAP_M) * REGION_SNAP_M
    top = round(((y0 + y1) / 2 + half) / REGION_SNAP_M) * REGION_SNAP_M
    return Grid("region", aoi.epsg, left, top, REGION_SNAP_M, REGION_SIZE_M // REGION_SNAP_M,
                REGION_SIZE_M // REGION_SNAP_M).with_pixel(pixel_m)
