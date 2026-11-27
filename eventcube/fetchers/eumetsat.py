"""Geostationary imagery from EUMETSAT: MTG FCI where it exists and sees the AOI, otherwise MSG SEVIRI.

Each slot is first reduced to a small lat/lon crop around the regional box, cached as NetCDF, then resampled onto the
regional UTM grid. SEVIRI crops come from the Data Tailor (server-side, radiances, calibrated here). The Data Tailor
cannot mix FCI's 1 km and 2 km bands or calibrate them, so for FCI only the image chunks over the box are downloaded
and satpy calibrates them."""
import math
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cached_property

import dask
import eumdac
import numpy as np
import xarray as xr
from eumdac.tailor_models import Chain
from pyorbital.astronomy import sun_earth_distance_correction
from pyproj import Transformer
from pyresample import create_area_def
from satpy.readers.core.seviri import CALIB

from ..config import GEO_FIRST_SLOT_H, GEO_HOURS, GEO_STEP_H, MTG_FIRST_DAY, PRODUCTS
from .base import Acquisition, Fetcher

MAX_VIEW_ANGLE_DEG = 70.0            # great-circle distance from the sub-satellite point beyond which pixels are unusable
SLOT_TOLERANCE = timedelta(minutes=15)
ROI_MARGIN_DEG = 0.15                # crop margin around the regional box, so resampling has neighbours at the edges
PLANCK_C1, PLANCK_C2 = 1.19104e-5, 1.43877     # mW m-2 sr-1 (cm-1)-4 and K cm
POLL_S, TAILOR_TIMEOUT_S = 10, 1800
SEARCH_WORKERS = 8
SEVIRI_CHANNELS = {"channel_1": "VIS006", "channel_2": "VIS008", "channel_3": "IR_016", "channel_4": "IR_039"}
FCI_CHUNKS, FCI_DISK_HALF_M = 40, 5_568_000    # body chunks per scan (south to north) and half height of the full disk (m)
FCI_GEOS = "+proj=geos +h=35786400 +lon_0=0 +sweep=y +a=6378137 +rf=298.257223563"
FCI_CROP_STEP_DEG = 0.005            # lat/lon step of the cached FCI crop, finer than the 1 km bands so it loses nothing
_SATPY_LOCK = threading.Lock()       # HDF5 is not thread-safe; fetches may run in a thread pool


@dataclass(frozen=True)
class Service:
    """One geostationary imaging service: Data Store collection, Data Tailor product (SEVIRI only) and sub-satellite
    longitude (deg E)."""
    instrument: str
    collection: str
    tailor_product: str
    longitude: float


SERVICES = (Service("FCI", "EO:EUM:DAT:0662", "", 0.0),                           # in order of preference
            Service("SEVIRI", "EO:EUM:DAT:MSG:HRSEVIRI", "HRSEVIRI", 0.0),
            Service("SEVIRI", "EO:EUM:DAT:MSG:HRSEVIRI-IODC", "HRSEVIRI", 45.5))


class EumetsatFetcher(Fetcher):
    """Picks the best service for the event, lists slots at a fixed cadence and produces that instrument's products."""

    def __init__(self, step_h=GEO_STEP_H, first_slot_h=GEO_FIRST_SLOT_H, hours=GEO_HOURS):
        self.step = timedelta(hours=step_h)
        self.first_slot_h = first_slot_h
        self.hours = hours                                       # (first, last) hour UTC of the slots kept, inclusive

    @cached_property
    def _token(self):
        """EUMETSAT API token from EUMETSAT_CONSUMER_KEY / EUMETSAT_CONSUMER_SECRET."""
        return eumdac.AccessToken((os.environ["EUMETSAT_CONSUMER_KEY"], os.environ["EUMETSAT_CONSUMER_SECRET"]))

    def search(self, event, start, end):
        """One acquisition per product per slot, from the first service that sees the AOI and has data in the window."""
        lon, lat = event.aoi.centre_lonlat
        slot = start.replace(hour=self.first_slot_h, minute=0, second=0, microsecond=0)
        slot -= self.step * math.ceil((slot - start) / self.step) if slot > start else timedelta(0)   # earlier slots of the first day
        slots = []
        while slot <= end:
            in_hours = self.hours[0] * 60 <= slot.hour * 60 + slot.minute <= self.hours[1] * 60
            slots += [slot] if slot >= start and in_hours else []
            slot += self.step
        for service in SERVICES:
            if _view_angle_deg(lon, lat, service.longitude) > MAX_VIEW_ANGLE_DEG:
                continue
            if service.instrument == "FCI" and start < MTG_FIRST_DAY:
                continue
            collection = eumdac.DataStore(self._token).get_collection(service.collection)
            products = [PRODUCTS[k] for k in PRODUCTS if PRODUCTS[k].instrument == service.instrument]
            def nearest_scan(slot):
                """Acquisitions of the scan closest to a slot, or none if the service has no scan near it."""
                scans = list(collection.search(dtstart=slot - SLOT_TOLERANCE, dtend=slot + SLOT_TOLERANCE))
                if not scans:
                    return []
                scan = min(scans, key=lambda s: abs(s.sensing_start - slot))
                return [Acquisition(p, scan.satellite, scan.sensing_start.replace(microsecond=0),
                                    (service.collection, str(scan))) for p in products]

            with ThreadPoolExecutor(SEARCH_WORKERS) as pool:
                found = [a for per_slot in pool.map(nearest_scan, slots) for a in per_slot]
            if found:
                return found
        return []

    def fetch(self, event, acquisition):
        """Calibrated bands of one slot, resampled (nearest) from the cached lat/lon crop onto the regional grid."""
        product, grid = acquisition.product, event.grid(acquisition.product)
        path = self._crop(event, acquisition)                   # slow (minutes) on first use, so outside the lock
        with _SATPY_LOCK:
            crop = xr.open_dataset(path).sortby("lat", ascending=False).sortby("lon").load()
        calibrate = _seviri_calibrated if product.instrument == "SEVIRI" else _fci_calibrated
        source = np.stack([calibrate(crop, band, acquisition) for band in product.source_bands]).astype(np.float32)
        # nearest neighbour: each target pixel centre takes the crop cell it falls in
        lon, lat = grid.pixel_centres_lonlat
        d_lon, d_lat = float(crop.lon[1] - crop.lon[0]), float(crop.lat[0] - crop.lat[1])
        col = np.rint((lon - float(crop.lon[0])) / d_lon).astype(int)
        row = np.rint((float(crop.lat[0]) - lat) / d_lat).astype(int)
        inside = (col >= 0) & (col < crop.sizes["lon"]) & (row >= 0) & (row < crop.sizes["lat"])
        out = np.full((len(product.bands), grid.height, grid.width), np.nan, np.float32)
        out[:, inside] = source[:, row[inside], col[inside]]
        return out

    def _crop(self, event, acquisition):
        """Path of the cached lat/lon crop of this slot (all bands of the instrument), produced on first use."""
        collection_id, scan_id = acquisition.source_ids
        service = next(s for s in SERVICES if s.collection == collection_id)
        path = event.out_dir / "cache" / f"{acquisition.satellite}_{service.instrument}_{acquisition.time:%Y%m%dT%H%M%S}.nc"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            west, south, east, north = event.grid(acquisition.product).lonlat_bbox
            roi = (west - ROI_MARGIN_DEG, south - ROI_MARGIN_DEG, east + ROI_MARGIN_DEG, north + ROI_MARGIN_DEG)
            bands = sorted({b for p in PRODUCTS.values() if p.instrument == service.instrument for b in p.source_bands})
            scan = eumdac.DataStore(self._token).get_product(collection_id, scan_id)
            part = path.with_suffix(".part")
            (self._tailor if service.instrument == "SEVIRI" else self._fci_crop)(scan, service, bands, roi, part)
            part.rename(path)
        return path

    def _tailor(self, scan, service, bands, roi, path):
        """Data Tailor: crop one full-disk scan to roi (W, S, E, N deg) on a lat/lon grid and download the NetCDF."""
        west, south, east, north = roi
        chain = Chain(product=service.tailor_product, format="netcdf4", projection="geographic",
                      filter={"bands": bands}, roi={"NSWE": [north, south, west, east]})
        job = eumdac.DataTailor(self._token).new_customisation(scan, chain)
        try:
            deadline = time.time() + TAILOR_TIMEOUT_S
            while job.status not in ("DONE", "FAILED", "KILLED", "DELETED", "INACTIVE"):
                if time.time() > deadline:
                    raise TimeoutError(f"Data Tailor job for {scan} still {job.status} after {TAILOR_TIMEOUT_S} s")
                time.sleep(POLL_S)
            if job.status != "DONE":
                raise RuntimeError(f"Data Tailor job for {scan} ended {job.status}: {job.logfile[-400:]}")
            output = next(o for o in job.outputs if o.endswith(".nc"))
            with job.stream_output(output) as stream, open(path, "wb") as file:
                shutil.copyfileobj(stream, file)
        finally:
            job.delete()

    def _fci_crop(self, scan, service, bands, roi, path):
        """Download the FCI body chunks covering roi, calibrate with satpy (K, reflectance %) and save a lat/lon crop."""
        from satpy import Scene                                   # slow import, only needed for FCI
        west, south, east, north = roi
        to_geos = Transformer.from_crs(4326, FCI_GEOS, always_xy=True)
        rows = [to_geos.transform((west + east) / 2, lat)[1] for lat in (south, north)]
        first, last = (int((y + FCI_DISK_HALF_M) / (2 * FCI_DISK_HALF_M) * FCI_CHUNKS) + 1 for y in rows)
        wanted = range(max(1, first - 1), min(FCI_CHUNKS, last + 1) + 1)          # one spare chunk on each side
        entries = [e for e in scan.entries if "CHK-BODY" in e and int(e[-7:-3]) in wanted]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:    # local disk: ~25 MB per chunk
            files = []
            for entry in entries:
                files.append(os.path.join(folder, os.path.basename(entry)))
                with scan.open(entry=entry) as stream, open(files[-1], "wb") as file:
                    shutil.copyfileobj(stream, file)
            area = create_area_def("crop", "EPSG:4326", area_extent=roi, resolution=FCI_CROP_STEP_DEG)
            with _SATPY_LOCK, dask.config.set(scheduler="synchronous"):
                scene = Scene(reader="fci_l1c_nc", filenames=files)
                scene.load(bands)
                resampled = scene.resample(area, resampler="nearest")
                lon, lat = area.get_lonlats()
                xr.Dataset({b: (("lat", "lon"), resampled[b].values.astype(np.float32)) for b in bands},
                           coords={"lat": lat[:, 0], "lon": lon[0]}).to_netcdf(path)

def _view_angle_deg(lon, lat, satellite_lon):
    """Great-circle angle (deg) between a ground point and a geostationary sub-satellite point on the equator."""
    return math.degrees(math.acos(math.cos(math.radians(lat)) * math.cos(math.radians(lon - satellite_lon))))


def _seviri_calibrated(crop, band, acquisition):
    """Tailored SEVIRI radiance (mW m-2 sr-1 (cm-1)-1) -> brightness temperature (K) for IR, TOA reflectance (%) for solar."""
    channel = SEVIRI_CHANNELS[band]
    coefficients = CALIB[320 + int(acquisition.satellite[-1])][channel]          # MSG1..4 -> 321..324
    radiance = crop[band].values
    if channel == "IR_039":
        wavenumber = coefficients["VC"]
        effective = PLANCK_C2 * wavenumber / np.log(1 + PLANCK_C1 * wavenumber ** 3 / radiance)
        return (effective - coefficients["BETA"]) / coefficients["ALPHA"]
    return np.pi * radiance * 100.0 / coefficients["F"] * sun_earth_distance_correction(acquisition.time) ** 2


def _fci_calibrated(crop, band, acquisition):
    """FCI band from the cached crop, already calibrated by satpy (K for IR, reflectance % for solar)."""
    return crop[band].values
