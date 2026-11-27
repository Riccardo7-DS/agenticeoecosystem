"""Paths, defaults and the table of products the pipeline can produce."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
IMPACTMESH_DIR = ROOT / "data" / "ImpactMesh-Fire" / "data"
OUTPUT_DIR = ROOT / "output" / "eventcube"

AOI_PIXEL_M = 10                 # ImpactMesh S1/S2 pixel size (m)
REGION_SIZE_M = 150_000          # edge of the regional box shared by S3 and MSG/MTG (m)
REGION_SNAP_M = 3_000            # regional extent is a multiple of this, so every regional pixel size nests in it (m)
GEO_STEP_H = 12                  # default cadence of geostationary slots (h)
GEO_FIRST_SLOT_H = 6             # slots are anchored at this hour UTC (06/18 at the default cadence)
GEO_HOURS = (0, 24)              # only slots from FIRST to LAST hour UTC (inclusive) are kept; default: the whole day
MTG_FIRST_DAY = datetime(2025, 1, 1)   # MTG FCI is not used before this date (pre-operational); MSG SEVIRI instead
WINDOW_BUFFER = timedelta(hours=1)   # added on both sides of the window: sources stamp the same pass minutes apart
EVENT_TIMESTEP = 2               # ImpactMesh time index: pre-month, pre-event, event, post-event
STAMP = "%Y%m%dT%H%M%S"          # timestamp format used in file names
NODATA = float("nan")


@dataclass(frozen=True)
class Product:
    """One raster product: where it comes from and how it is laid out on disk."""
    group: str                   # --satellites key: S1, S2, S3, GEO
    instrument: str              # file-name field
    name: str                    # file-name field
    bands: tuple[str, ...]       # band descriptions, in file order
    units: str
    grid: str                    # "aoi" (10 m) or "region" (REGION_SIZE_M box)
    pixel_m: int                 # pixel size on that grid (m)
    collection: str = ""         # Sentinel Hub collection id, or EUMETSAT collection id
    source_bands: tuple[str, ...] = ()   # band names at the source, same order as bands
    pass_pad: timedelta = timedelta(minutes=3)   # slack around a pass when requesting it
    data_filter: tuple = ()      # extra Sentinel Hub dataFilter items
    processing: tuple = ()       # Sentinel Hub processing options


PRODUCTS = {p.instrument + "/" + p.name: p for p in (
    Product("S2", "MSI", "RGB", ("B04", "B03", "B02"), "reflectance", "aoi", 10, "sentinel-2-l2a", ("B04", "B03", "B02")),
    Product("S1", "SAR", "VVVH", ("VV", "VH"), "gamma0 linear power", "aoi", 10, "sentinel-1-grd", ("VV", "VH"),
            data_filter=(("acquisitionMode", "IW"), ("polarization", "DV")),
            processing=(("backCoeff", "GAMMA0_TERRAIN"), ("orthorectify", True), ("demInstance", "COPERNICUS_30"))),
    Product("S3", "OLCI", "RGB", ("B08", "B06", "B04"), "reflectance", "region", 300, "sentinel-3-olci", ("B08", "B06", "B04")),
    Product("S3", "SLSTR", "BT37", ("S7", "F1"), "K", "region", 1000, "sentinel-3-slstr", ("S7", "F1")),
    Product("GEO", "SEVIRI", "IR039", ("IR_039",), "K", "region", 3000, "EO:EUM:DAT:MSG:HRSEVIRI", ("channel_4",)),
    Product("GEO", "SEVIRI", "NATCOL", ("IR_016", "VIS008", "VIS006"), "reflectance %", "region", 3000,
            "EO:EUM:DAT:MSG:HRSEVIRI", ("channel_3", "channel_2", "channel_1")),
    Product("GEO", "FCI", "IR038", ("ir_38",), "K", "region", 2000, "EO:EUM:DAT:0662", ("ir_38",)),
    Product("GEO", "FCI", "NATCOL", ("nir_16", "vis_08", "vis_06"), "reflectance %", "region", 1000,
            "EO:EUM:DAT:0662", ("nir_16", "vis_08", "vis_06")),
    # ImpactMesh's own samples, mosaicked: the reference the other sensors are aligned to
    Product("S2", "MSI", "IML2A", ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"),
            "reflectance x 10000", "aoi", 10, "S2L2A"),
    Product("S1", "SAR", "IMRTC", ("VV", "VH"), "gamma0 dB", "aoi", 10, "S1RTC"),
    Product("LABEL", "EMS", "BURNMASK", ("burned",), "0/1", "aoi", 10, "MASK"),
    Product("LABEL", "COPDEM", "ELEVATION", ("elevation",), "m", "aoi", 10, "DEM"),
)}
GROUPS = ("S1", "S2", "S3", "GEO")       # LABEL products are always written
GROUP_ALIASES = {"MSG": "GEO", "MTG": "GEO", "SEVIRI": "GEO", "FCI": "GEO"}
