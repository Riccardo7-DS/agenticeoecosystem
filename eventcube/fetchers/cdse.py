"""Sentinel-1/2/3 from the Copernicus Data Space: Sentinel Hub Catalog API for availability, Process API for pixels.

The Process API is asked for the target grid itself (UTM bbox + width/height), so no resampling happens locally."""
import io
import os
import time
from datetime import datetime, timedelta

import numpy as np
import rasterio
import requests

from .base import Acquisition, Fetcher

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOG_URL = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"
MAX_REQUEST_PX = 2500                        # Process API limit per side
PASS_GAP = timedelta(minutes=10)             # scenes of one satellite closer than this belong to the same overpass
ORBIT_FILTERED = ("sentinel-1-grd", "sentinel-3-slstr")   # collections whose passes are told apart by orbit direction
RETRIES, RETRY_WAIT_S = 4, 20


class CdseSession:
    """Shared OAuth token (client credentials from CDSE_CLIENT_ID / CDSE_CLIENT_SECRET), refreshed before it expires."""
    _token, _expires = None, 0.0

    @classmethod
    def post(cls, url, **kwargs):
        """POST with the bearer token; retries on rate limiting and transient server errors."""
        for attempt in range(RETRIES):
            if time.time() > cls._expires - 60:
                grant = requests.post(TOKEN_URL, timeout=60, data={
                    "grant_type": "client_credentials", "client_id": os.environ["CDSE_CLIENT_ID"],
                    "client_secret": os.environ["CDSE_CLIENT_SECRET"]}).json()
                cls._token, cls._expires = grant["access_token"], time.time() + grant["expires_in"]
            response = requests.post(url, timeout=300, headers={"Authorization": f"Bearer {cls._token}"}, **kwargs)
            if response.status_code not in (429, 500, 502, 503, 504) or attempt == RETRIES - 1:
                break
            time.sleep(RETRY_WAIT_S * (attempt + 1))
        if not response.ok:
            raise RuntimeError(f"{url} -> {response.status_code}: {response.text[:300]}")
        return response


class CdseFetcher(Fetcher):
    """One Sentinel Hub collection rendered as one product (bands, grid and processing come from the Product)."""

    def __init__(self, product):
        self.product = product

    def search(self, event, start, end):
        """Catalogue scenes over the target grid, grouped into overpasses (one Acquisition per satellite pass)."""
        body = {"collections": [self.product.collection], "bbox": event.grid(self.product).lonlat_bbox, "limit": 100,
                "datetime": f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}"}
        scenes = []
        while True:
            page = CdseSession.post(CATALOG_URL, json=body).json()
            scenes += [(s["id"][:3], _parse_time(s["properties"]["datetime"]), s["id"],
                        s["properties"].get("sat:orbit_state", "").upper()) for s in page["features"]]
            if "next" not in page.get("context", {}):
                break
            body["next"] = page["context"]["next"]
        passes = []                                      # [satellite, first time, ids, orbit, last time]
        for satellite, when, scene_id, orbit in sorted(scenes):
            if passes and passes[-1][0] == satellite and when - passes[-1][4] < PASS_GAP:
                passes[-1][2].append(scene_id); passes[-1][4] = when
            else:
                passes.append([satellite, when, [scene_id], orbit, when])
        return [Acquisition(self.product, satellite, first, tuple(ids), orbit) for satellite, first, ids, orbit, _ in passes]

    def fetch(self, event, acquisition):
        """Request the pass on the target grid, in blocks of at most MAX_REQUEST_PX per side."""
        grid, product = event.grid(self.product), self.product
        out = np.full((len(product.bands), grid.height, grid.width), np.nan, np.float32)
        for row in range(0, grid.height, MAX_REQUEST_PX):
            for col in range(0, grid.width, MAX_REQUEST_PX):
                height, width = min(MAX_REQUEST_PX, grid.height - row), min(MAX_REQUEST_PX, grid.width - col)
                left, top = grid.x_min + col * grid.pixel_m, grid.y_max - row * grid.pixel_m
                bbox = [left, top - height * grid.pixel_m, left + width * grid.pixel_m, top]
                out[:, row:row + height, col:col + width] = self._request(acquisition, bbox, grid.epsg, width, height)
        return out

    def _request(self, acquisition, bbox, epsg, width, height):
        """One Process API call -> float32 (band, height, width), NaN outside the swath."""
        product, pad = self.product, self.product.pass_pad
        data_filter = {"timeRange": {"from": f"{acquisition.time - pad:%Y-%m-%dT%H:%M:%SZ}",
                                     "to": f"{acquisition.time + PASS_GAP + pad:%Y-%m-%dT%H:%M:%SZ}"},
                       **dict(product.data_filter)}
        if product.collection in ORBIT_FILTERED and acquisition.orbit:
            data_filter["orbitDirection"] = acquisition.orbit
        source = {"type": product.collection, "dataFilter": data_filter}
        if product.processing:
            source["processing"] = dict(product.processing)
        body = {"input": {"bounds": {"bbox": bbox, "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"}},
                          "data": [source]},
                "output": {"width": width, "height": height,
                           "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
                "evalscript": _evalscript(product.source_bands)}
        content = CdseSession.post(PROCESS_URL, json=body).content
        with rasterio.open(io.BytesIO(content)) as tif:
            pixels = tif.read().astype(np.float32)
        pixels[:-1, pixels[-1] == 0] = np.nan                # last band is the data mask
        pixels[~np.isfinite(pixels)] = np.nan                # terrain correction can yield inf in radar shadow
        return pixels[:-1]


def _evalscript(bands):
    """Evalscript returning the bands as FLOAT32 in their default physical units, plus the data mask as last band."""
    names = ",".join(f'"{b}"' for b in bands)
    values = ",".join(f"s.{b}" for b in bands)
    return ("//VERSION=3\n"
            f'function setup(){{return{{input:[{names},"dataMask"],output:{{bands:{len(bands) + 1},sampleType:"FLOAT32"}}}}}}\n'
            f"function evaluatePixel(s){{return[{values},s.dataMask]}}")


def _parse_time(text):
    """Catalogue datetime ('2021-08-06T09:29:53.459Z') -> naive UTC datetime, seconds precision."""
    return datetime.fromisoformat(text[:19])
