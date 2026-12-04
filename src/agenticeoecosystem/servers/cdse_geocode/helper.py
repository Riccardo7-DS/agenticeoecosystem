"""
Sentinel Hub Processing API — per-collection fetch tools.

Each public function corresponds to one satellite collection and builds the
correct evalscript + dataFilter for that sensor.  A shared _fetch() helper
handles auth, the HTTP POST, and response packaging.

Collections / API type strings
--------------------------------
Sentinel-1 GRD      → "sentinel-1-grd"
Sentinel-2 L1C      → "sentinel-2-l1c"
Sentinel-2 L2A      → "sentinel-2-l2a"
Sentinel-3 OLCI     → "sentinel-3-olci"
Sentinel-3 SLSTR    → "sentinel-3-slstr"
Sentinel-3 SYN L2   → "sentinel-3-synergy-l2"
Sentinel-5P L2      → "sentinel-5p-l2"
Landsat OT L1       → "landsat-ot-l1"
DEM                 → "dem"

GeoTIFF support
----------------
Every fetch_* function now accepts `as_geotiff: bool = False`. When True:
  - output_format is set to "tiff" (georeferenced GeoTIFF, CRS/transform
    embedded from the request bbox) instead of the default 8-bit "jpeg".
  - The evalscript switches to a raw, undisplayed-scaled FLOAT32 path
    (no gain multiplication, no 0-1 clamping, no colormap visualizers) so
    the pixel values are analysis-ready physical quantities, suitable for
    metadata_raster / raster_band_statistics / reproject_raster etc.
"""

from __future__ import annotations

import base64
import io
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Optional
from oauthlib.oauth2 import BackendApplicationClient
from requests_oauthlib import OAuth2Session

import requests

from agenticeoecosystem.utils.output_paths import resolve_run_path

logger = logging.getLogger(__name__)

import os, requests


_PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"

# Sentinel Hub Process API hard limits (same for every collection this module
# talks to). Checked locally in _fetch() before the HTTP call so a violation
# comes back as an immediate, actionable error instead of a guaranteed-to-fail
# round trip followed by Sentinel Hub's own late 400 response.
_MAX_OUTPUT_PX = 2500
_MAX_METERS_PER_PIXEL = 1500.0
# Coarse-native collections accept coarser output. Verified 2026-11-21:
# sentinel-5p-l2 at 0.05° (~5.5 km/px) over a 54°x50° bbox returns HTTP 200.
_MAX_METERS_PER_PIXEL_BY_COLLECTION = {"sentinel-5p-l2": 20_000.0}
_METERS_PER_DEGREE_LAT = 110_540.0
_METERS_PER_DEGREE_LON_AT_EQUATOR = 111_320.0

_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
_TOKEN_REFRESH_MARGIN_S = 60
_token_cache: dict = {"access_token": None, "expires_at": 0.0}
_token_lock = threading.Lock()

_RETRY_STATUS = {429, 500, 502, 503, 504}


def _check_output_limits(
    bbox: list[float],
    width: int,
    height: int,
    max_meters_per_pixel: float = _MAX_METERS_PER_PIXEL,
) -> None:
    if width > _MAX_OUTPUT_PX or height > _MAX_OUTPUT_PX:
        raise ValueError(
            f"width/height must each be <= {_MAX_OUTPUT_PX} px "
            f"(got {width}x{height}). Reduce width/height."
        )
    min_lon, min_lat, max_lon, max_lat = bbox
    mean_lat_rad = math.radians((min_lat + max_lat) / 2.0)
    lon_span_m = (max_lon - min_lon) * _METERS_PER_DEGREE_LON_AT_EQUATOR * math.cos(mean_lat_rad)
    lat_span_m = (max_lat - min_lat) * _METERS_PER_DEGREE_LAT
    gsd = max(abs(lon_span_m) / width, abs(lat_span_m) / height)
    if gsd > max_meters_per_pixel:
        raise ValueError(
            f"Requested output of ~{gsd:.2f} meters/pixel exceeds the "
            f"{max_meters_per_pixel:.2f} m/pixel limit for this bbox at "
            f"{width}x{height} px. Increase width/height or shrink the bbox."
        )

def _get_token(force_refresh: bool = False) -> str:
    """Return a cached CDSE OAuth token, refreshing it shortly before expiry.

    Thread-safe so bulk downloaders can share one token across workers
    instead of hitting the identity server on every request.
    """
    with _token_lock:
        now = time.time()
        if (not force_refresh and _token_cache["access_token"]
                and now < _token_cache["expires_at"] - _TOKEN_REFRESH_MARGIN_S):
            return _token_cache["access_token"]

        client_id = os.environ.get("CDSE_CLIENT_ID", "")
        client_secret = os.environ.get("CDSE_CLIENT_SECRET", "")
        client = BackendApplicationClient(client_id=client_id)
        oauth = OAuth2Session(client=client)
        token = oauth.fetch_token(
            token_url=_TOKEN_URL,
            client_secret=client_secret,
            include_client_id=True,
        )
        _token_cache["access_token"] = token["access_token"]
        _token_cache["expires_at"] = now + float(token.get("expires_in", 300))
        return _token_cache["access_token"]

# ---------------------------------------------------------------------------
# Shared HTTP fetch helper
# ---------------------------------------------------------------------------

def _fetch(
    *,
    collection_type: str,
    evalscript: str,
    bbox: list[float],
    start_date: str,
    end_date: str,
    width: int = 512,
    height: int = 512,
    data_filter_extra: Optional[dict] = None,
    processing_options: Optional[dict] = None,
    save_path: Optional[str] = None,
    output_format: str = "jpeg",
    timeout: float = 90.0,
    max_retries: int = 0,
    return_image: bool = True,
    resolve_save_path: bool = True,
) -> dict:
    """
    Low-level POST to the Sentinel Hub Process API.

    Bulk-download options (defaults keep the original single-call behaviour):
      timeout           – HTTP timeout in seconds.
      max_retries       – retries on 429/5xx/network errors, exponential backoff
                          (honours Retry-After on 429).
      return_image      – False drops the base64 payload from the result so
                          long loops don't hold every image in memory.
      resolve_save_path – False writes save_path as given instead of routing it
                          through the MCP run-output directory.

    The result also carries `processing_units`, read from the
    x-processingunits-spent response header (None if absent).

    output_format: "jpeg" (default, 8-bit display image) or "tiff" — the
    Process API returns a proper GeoTIFF with CRS/geotransform embedded from
    the request's `bounds.bbox`, suitable for downstream raster analysis
    tools (metadata_raster, raster_band_statistics, reproject_raster, etc.)
    that need real georeferencing, unlike the JPEG output.

    Returns a dict with keys:
        image_b64, media_type, width, height, collection,
        evalscript, saved_path
    """
    mime_type = "image/tiff" if output_format == "tiff" else "image/jpeg"
    data_filter: dict = {
        "timeRange": {
            "from": start_date + "T00:00:00Z",
            "to":   end_date   + "T23:59:59Z",
        }
    }
    if data_filter_extra:
        data_filter.update(data_filter_extra)

    data_entry: dict = {
        "type": collection_type,
        "dataFilter": data_filter,
    }
    if collection_type == "sentinel-3-slstr":
        data_filter["orbitDirection"] = "DESCENDING"
    if processing_options:
        data_entry["processing"] = processing_options

    # A bbox crossing the antimeridian (e.g. west=160, east=-150, describing
    # the narrow strip that wraps through 180°) has max_lon < min_lon
    # numerically. Sent as-is, Sentinel Hub computes the extent "the wrong
    # way around" (~310° instead of the intended ~50°), which produces a
    # nonsensical ground-sample-distance and a spurious "exceeds resolution
    # limit" error no matter how small the true area or how few pixels are
    # requested. Shifting the east edge by +360 keeps the bbox monotonically
    # increasing so Sentinel Hub resolves the intended narrow extent instead
    # — mirrors the same fix already used for antimeridian bboxes in
    # servers/gee/server.py's _estimate_pixels/download_gee_product.
    min_lon, min_lat, max_lon, max_lat = bbox
    if max_lon < min_lon:
        logger.info(
            "Antimeridian-crossing bbox detected (min_lon=%s > max_lon=%s); "
            "shifting east edge by +360 to %s",
            min_lon, max_lon, max_lon + 360,
        )
        max_lon += 360
        bbox = [min_lon, min_lat, max_lon, max_lat]

    _check_output_limits(
        bbox, width, height,
        _MAX_METERS_PER_PIXEL_BY_COLLECTION.get(collection_type, _MAX_METERS_PER_PIXEL),
    )

    body = {
        "input": {
            "bounds": {
                "bbox": bbox,
                "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84" },
            },
            "data": [data_entry],
        },
        "output": {
            "width": width,
            "height": height,
            "responses": [
                {"identifier": "default", "format": {"type": mime_type}}
            ],
        },
        "evalscript": evalscript,
    }

    logger.info(
        "Fetching collection=%s  bbox=%s  %dx%d px  format=%s",
        collection_type, bbox, width, height, output_format,
    )
    resp = _post_with_retries(body, mime_type, timeout, max_retries)

    if not resp.ok:
        try:
            detail = resp.json()
        except Exception:
            detail = resp.text[:600]
        raise RuntimeError(
            f"Sentinel Hub API error {resp.status_code}: {detail}"
        )

    image_bytes = resp.content

    # Actual dimensions via Pillow
    actual_w, actual_h = width, height
    try:
        from PIL import Image as PILImage
        img = PILImage.open(io.BytesIO(image_bytes))
        actual_w, actual_h = img.size
    except Exception:
        # Pillow can fail to introspect some multi-band FLOAT32 GeoTIFFs —
        # fall back silently to the requested width/height.
        pass

    # Optionally save to disk
    saved_path: Optional[str] = None
    if save_path:
        p = resolve_run_path(save_path) if resolve_save_path else Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        tmp.write_bytes(image_bytes)
        tmp.replace(p)  # atomic: no half-written files if interrupted
        saved_path = str(p.resolve())
        logger.info("Saved to %s", saved_path)

    pu_header = resp.headers.get("x-processingunits-spent")
    return {
        "processing_units": float(pu_header) if pu_header else None,
        "image_b64": base64.b64encode(image_bytes).decode("ascii") if return_image else None,
        "media_type": mime_type,
        "width": actual_w,
        "height": actual_h,
        "collection": collection_type,
        "evalscript": str(body),
        "saved_path": saved_path,
    }

def _post_with_retries(
    body: dict, mime_type: str, timeout: float, max_retries: int
) -> requests.Response:
    """POST to the Process API, retrying transient failures with backoff.

    A 401 triggers one token refresh (tokens can expire mid-run). Returns the
    last response; the caller turns a non-ok response into an error.
    """
    refreshed = False
    attempt = 0
    while True:
        headers = {
            "Authorization": "Bearer " + _get_token(),
            "Content-Type": "application/json",
            "Accept": mime_type,
        }
        try:
            resp = requests.post(_PROCESS_URL, headers=headers, json=body, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt >= max_retries:
                raise
            reason, retry_after = f"network error ({exc})", None
        else:
            if resp.status_code == 401 and not refreshed:
                refreshed = True
                _get_token(force_refresh=True)
                continue
            if resp.status_code not in _RETRY_STATUS or attempt >= max_retries:
                return resp
            reason, retry_after = f"HTTP {resp.status_code}", resp.headers.get("Retry-After")

        wait = _retry_wait(attempt, retry_after)
        logger.warning("%s; retry %d/%d in %.0fs", reason, attempt + 1, max_retries, wait)
        time.sleep(wait)
        attempt += 1


def _retry_wait(attempt: int, retry_after: Optional[str]) -> float:
    """Seconds to wait: Retry-After when it is a number of seconds, else exponential backoff."""
    try:
        return float(retry_after)
    except (TypeError, ValueError):  # absent, or an HTTP date
        return 2 ** attempt * 5


def validate_bands(query_bands: list[str], true_bands: list[str]) -> bool:
    return set(query_bands).issubset(true_bands)

# ---------------------------------------------------------------------------
# Evalscript builders (internal)
# ---------------------------------------------------------------------------

def _es_rgb(r: str, g: str, b: str, gain: float = 2.5, sample_type: str = "AUTO") -> str:
    """Generic 3-band RGB evalscript. Pass gain=1.0, sample_type="FLOAT32" for
    raw (unstretched) reflectance values suitable for GeoTIFF/analysis output."""
    return (
        "//VERSION=3\n"
        f'function setup(){{return{{input:["{r}","{g}","{b}"],output:{{bands:3,sampleType:"{sample_type}"}}}}}}\n'
        f"function evaluatePixel(s){{return[{gain}*s.{r},{gain}*s.{g},{gain}*s.{b}]}}"
    )


def _es_raw_bands(bands: list[str], units: Optional[str] = None) -> str:
    """
    Generic raw FLOAT32 evalscript for an arbitrary band list — no gain, no
    clamping, no colormap. Use this as the `as_geotiff=True` path for any
    collection that doesn't otherwise define its own raw builder.

    units: optional Sentinel Hub `units` string (e.g. "REFLECTANCE"). Leave
    None for sensors where that constraint doesn't apply (e.g. SAR, thermal).
    """
    n = len(bands)
    bands_js = ", ".join(f'"{b}"' for b in bands)
    returns = ", ".join(f"s.{b}" for b in bands)
    if units:
        input_block = f'input:[{{bands:[{bands_js}],units:"{units}"}}],'
    else:
        input_block = f"input:[{bands_js}],"
    return (
        "//VERSION=3\n"
        "function setup(){return{"
        f"{input_block}"
        f'output:{{bands:{n},sampleType:"FLOAT32"}}'
        "}}\n"
        f"function evaluatePixel(s){{return[{returns}]}}"
    )




# ---------------------------------------------------------------------------
# ── SENTINEL-1 GRD ──────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

# Available polarisations depend on the acquisition mode:
#   IW/EW dual-pol: VV+VH  or  HH+HV
#   Single-pol:     VV     or  HH
_S1_POLS = ["VV", "VH", "HH", "HV"]


def _es_s1_custom(bands: list[str]) -> str:
    """Single-polarisation dB greyscale (–20 dB → 0 dB range)."""
    bands_js = ", ".join(f'"{b}"' for b in bands)

    # Build one rectified sample per band, then average them
    rectified = " + ".join(f"Math.max(0, Math.log(s.{b}) * 0.21714724095 + 1)" for b in bands)
    if len(bands) > 1:
        pixel_expr = f"({rectified}) / {len(bands)}"
    else:
        pixel_expr = rectified

    return (
        "//VERSION=3\n"
        f'function setup(){{return{{input:[{bands_js}],output:{{bands:1,sampleType:"AUTO"}}}}}}\n'
        "function evaluatePixel(s){\n"
        f"  return[{pixel_expr}]\n"
        "}"
    )

def _es_s1_pseudo_rgb(pol_a: str, pol_b: str) -> str:
    """
    Pseudo-RGB from two polarisations.
    R = pol_a dB,  G = pol_b dB,  B = pol_a/pol_b ratio /10
    (mirrors the official S1GRD VV/VH composite example).
    """
    pa, pb = pol_a.upper(), pol_b.upper()
    return (
        "//VERSION=3\n"
        f'function setup(){{return{{input:["{pa}","{pb}"],output:{{bands:3,sampleType:"AUTO"}}}}}}\n'
        "function toDb(v){return Math.max(0,Math.log(v)*0.21714724095+1)}\n"
        "function evaluatePixel(s){\n"
        f"  var a=toDb(s.{pa}),b=toDb(s.{pb});\n"
        f"  return[a,b,a/b/10]\n"
        "}"
    )


def _es_s1_raw(bands: list[str]) -> str:
    """
    Raw linear backscatter FLOAT32, one output band per requested
    polarisation — no dB conversion, no averaging, no RGB compositing.
    This is the analysis-ready path used when as_geotiff=True.
    """
    bands_js = ", ".join(f'"{b}"' for b in bands)
    returns = ", ".join(f"s.{b}" for b in bands)
    return (
        "//VERSION=3\n"
        f'function setup(){{return{{input:[{bands_js}],output:{{bands:{len(bands)},sampleType:"FLOAT32"}}}}}}\n'
        f"function evaluatePixel(s){{return[{returns}]}}"
    )


def fetch_sentinel1_grd(
    bbox: list[float],
    start_date: str,
    end_date: str,
    *,
    # preset OR custom bands — one must be supplied
    preset: Optional[str] = "vv_vh_rgb",   
    custom_bands: Optional[list[str]] = None,  # e.g. ["VV"] or ["VV","VH"]
    evalscript: Optional[str] = None,
    # S1-specific processing options
    orthorectify: bool = True,
    back_coeff: str = "GAMMA0_ELLIPSOID",  # GAMMA0_ELLIPSOID | GAMMA0_TERRAIN | SIGMA0_ELLIPSOID
    dem_instance: Optional[str] = None,    # e.g. "COPERNICUS_30"
    acquisition_mode: Optional[str] = None,  # "IW" | "EW" | "SM" | "WV"
    polarization: Optional[str] = None,      # "DV" | "DH" | "SV" | "SH"
    orbit_direction: Optional[str] = None,   # "ASCENDING" | "DESCENDING"
    resolution: Optional[str] = None,        # "HIGH" | "MEDIUM"
    width: int = 512,
    height: int = 512,
    save_path: Optional[str] = None,
    as_geotiff: bool = False,
) -> dict:
    """
    Fetch a Sentinel-1 GRD image from the Sentinel Hub Process API.

    Presets
    -------
    "vv_vh_rgb"  – Pseudo-RGB: R=VV, G=VH, B=VV/VH/10  (IW dual-pol)
    "hh_hv_rgb"  – Pseudo-RGB: R=HH, G=HV, B=HH/HV/10  (EW dual-pol)

    Custom bands
    ------------
    Pass custom_bands=["VV"] or custom_bands=["VV","VH"] to build an
    evalscript automatically, or supply your own via evalscript=.

    Processing options
    ------------------
    orthorectify  : apply geometric terrain correction (default True)
    back_coeff    : backscatter coefficient — GAMMA0_ELLIPSOID (default),
                    GAMMA0_TERRAIN (RTC), or SIGMA0_ELLIPSOID
    dem_instance  : DEM used for orthorectification, e.g. "COPERNICUS_30"
    acquisition_mode, polarization, orbit_direction, resolution :
                    filter the input scenes (see Sentinel Hub docs).

    as_geotiff: when True, returns a georeferenced GeoTIFF with raw FLOAT32
    linear backscatter values per requested polarisation (no dB conversion,
    no RGB compositing) instead of an 8-bit display JPEG — use this for
    downstream raster-analysis tools.
    """
    # ---- resolve evalscript ----
    if evalscript is None:
        if custom_bands:
            if not validate_bands(custom_bands, _S1_POLS):
                raise ValueError(f"Unidentifed band in Sentinel-1, Choose from the followinfg bands : {_S1_POLS}")
            evalscript = _es_s1_raw(custom_bands) if as_geotiff else _es_s1_custom(custom_bands)
        elif preset:
            p = preset.lower()
            if p == "vv_vh_rgb":
                evalscript = _es_s1_raw(["VV", "VH"]) if as_geotiff else _es_s1_pseudo_rgb("VV", "VH")
            elif p == "hh_hv_rgb":
                evalscript = _es_s1_raw(["HH", "HV"]) if as_geotiff else _es_s1_pseudo_rgb("HH", "HV")
            else:
                # Fallback to custom bands
                if custom_bands and validate_bands(custom_bands, _S1_POLS):
                    evalscript = _es_s1_raw(custom_bands) if as_geotiff else _es_s1_custom(custom_bands)
                else:
                    raise ValueError(f"Unidentifed band in Sentinel-1, Choose from the followinfg bands : {_S1_POLS}")
        else:
            raise ValueError("Provide preset=, custom_bands=, or evalscript=.")

    # ---- build dataFilter extras ----
    df_extra: dict = {}
    if acquisition_mode:
        df_extra["acquisitionMode"] = acquisition_mode.upper()
    if polarization:
        df_extra["polarization"] = polarization.upper()
    if orbit_direction:
        df_extra["orbitDirection"] = orbit_direction.upper()
    if resolution:
        df_extra["resolution"] = resolution.upper()

    # ---- build processing options ----
    proc: dict = {"orthorectify": str(orthorectify).lower()}
    if back_coeff:
        proc["backCoeff"] = back_coeff.upper()
    if dem_instance:
        proc["demInstance"] = dem_instance.upper()

    return _fetch(
        collection_type="sentinel-1-grd",
        evalscript=evalscript,
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        width=width,
        height=height,
        data_filter_extra=df_extra or None,
        processing_options=proc,
        save_path=save_path,
        output_format="tiff" if as_geotiff else "jpeg",
    )


# ---------------------------------------------------------------------------
# ── SENTINEL-2 L1C ──────────────────────────────────────────────────────────
# Available bands: B01–B12, B8A
# ---------------------------------------------------------------------------

_S2_BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
)

def _es_s2_ndvi(nir: str = "B08", r: str = "B04", sample_type: str = "AUTO") -> str:
    return (
        "//VERSION=3\n"
        "function setup(){return{"
        f'input:[{{bands:["{r}","{nir}"],units:"REFLECTANCE"}}],'
        f'output:{{id:"default",bands:1,sampleType:SampleType.{sample_type}}}'
        "}}\n"
        f"function evaluatePixel(s){{return[(s.{nir}-s.{r})/(s.{nir}+s.{r})]}}"
    )
def _es_s2_custom_bands(bands: list[str], sample_type: str = "AUTO") -> str:
    n = len(bands)
    bands_js = ", ".join(f'"{b}"' for b in bands)
    returns = ",".join(f"s.{b}" for b in bands)
    return (
        "//VERSION=3\n"
        f'function setup(){{return{{input:[{bands_js}],output:{{bands:{n},sampleType:"{sample_type}"}}}}}}\n'
        f"function evaluatePixel(s){{return[{returns}]}}"
    )

def fectch_sentinel2(
    bbox: list[float],
    start_date: str,
    end_date: str,
    collection: Optional[str] = 'L2A',
    *,
    preset: Optional[str] = "true_color",
    custom_bands: Optional[list[str]] = None,
    evalscript: Optional[str] = None,
    max_cloud_cover: Optional[float] = None,
    mosaicking_order: str = "leastCC",
    harmonize_values: bool = False,
    width: int = 512,
    height: int = 512,
    save_path: Optional[str] = None,
    as_geotiff: bool = False,
) -> dict:

    """
    Fetch a Sentinel-2 L1C/L2A images.

    Presets
    -------
    "true_color"  – Natural colour RGB: R=B04, G=B03, B=B02,
    "ndvi" - vegetation index : (NIR - Red) / (NIR + Red)

    as_geotiff: when True, returns a georeferenced GeoTIFF (CRS/transform
    embedded from bbox) with raw, unstretched FLOAT32 reflectance values
    instead of a display-oriented 8-bit JPEG — use this when the output
    feeds a raster-analysis tool (metadata_raster, raster_band_statistics,
    reproject_raster, etc.) rather than being viewed directly. Applies to
    both the true_color and ndvi presets.
    """
    if evalscript is None:
        if custom_bands:
            if validate_bands(custom_bands, _S2_BANDS):
                evalscript = _es_s2_custom_bands(custom_bands, sample_type="FLOAT32" if as_geotiff else "AUTO")
            else:
                raise ValueError(f"Unidentifed band in Sentinel-2, Choose from the followinfg bands : {_S2_BANDS}")
        elif preset:
            p = preset.lower()
            if p == "true_color":
                evalscript = _es_rgb(
                    "B04", "B03", "B02",
                    gain=1.0 if as_geotiff else 2.5,
                    sample_type="FLOAT32" if as_geotiff else "AUTO",
                )
            elif p == "ndvi":
                 evalscript = _es_s2_ndvi("B08", "B04", sample_type="FLOAT32" if as_geotiff else "AUTO")

            else:
                if custom_bands and validate_bands(custom_bands, _S2_BANDS):
                    evalscript = _es_s2_custom_bands(custom_bands, sample_type="FLOAT32" if as_geotiff else "AUTO")
                else:
                    raise ValueError(f"Unidentifed band in Sentinel-2, Choose from the followinfg bands : {_S2_BANDS}")
        else:
            raise ValueError("Provide preset=, custom_bands=, or evalscript=.")

    df_extra: dict = {"mosaickingOrder": mosaicking_order}
    if max_cloud_cover is not None:
        df_extra["maxCloudCoverage"] = max_cloud_cover

    proc: dict = {"harmonizeValues": str(harmonize_values).lower()}
    collection_type = "sentinel-2-l2a" if collection == "L2A" else "sentinel-2-l1c"
    return _fetch(
        collection_type=collection_type,
        evalscript=evalscript,
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        width=width,
        height=height,
        data_filter_extra=df_extra,
        processing_options=proc,
        save_path=save_path,
        output_format="tiff" if as_geotiff else "jpeg",
    )


_S3_OLCI_BANDS = ["B01","B02","B03","B04","B05","B06","B07","B08","B09","B10","B11",
          "B12","B13","B14","B15","B16","B17","B18","B19","B20","B21"]
def _es_s3_otci(h: str = "B10", m: str = "B11", l: str = "B12") -> str:
    return (
        "//VERSION=3\n"
        f'function setup(){{return{{input:[{{bands:["{h}","{m}","{l}"]}}],output:{{id:"default",bands:3,sampleType:"AUTO"}}}}}}\n'
        "var cm=new ColorMapVisualizer([[0,[0,0,0.5]],[1,[0,0.3,0.8]],[1.8,[1,0.2,0.2]],[2.5,[1,0.9,0]],[4,[0,0.8,0.1]],[4.5,[0,0.6,0.2]],[5,[1,1,1]]]);\n"
        f"function evaluatePixel(s){{let OTCI=(s.{l}-s.{m})/(s.{m}-s.{h});return cm.process(OTCI)}}"
    )


def _es_s3_otci_raw(h: str = "B10", m: str = "B11", l: str = "B12") -> str:
    """Raw single-band FLOAT32 OTCI value (no colormap visualizer) — used
    for as_geotiff=True instead of the display colour-ramp version."""
    return (
        "//VERSION=3\n"
        f'function setup(){{return{{input:[{{bands:["{h}","{m}","{l}"],units:"REFLECTANCE"}}],output:{{bands:1,sampleType:"FLOAT32"}}}}}}\n'
        f"function evaluatePixel(s){{let OTCI=(s.{l}-s.{m})/(s.{m}-s.{h});return[OTCI]}}"
    )


def _es_s3_custom_bands(bands: list[str], sample_type: str = "AUTO") -> str:
    n = len(bands)
    bands_js = ", ".join(f'"{b}"' for b in bands)
    returns = ", ".join(f"s.{b}" for b in bands)

    return (
        "//VERSION=3\n"
        "function setup(){return{"
        f'input:[{{bands:[{bands_js}],units:"REFLECTANCE"}}],'
        f'output:{{bands:{n},sampleType:SampleType.{sample_type}}}'
        "}}\n"
        f"function evaluatePixel(s){{return[{returns}]}}"
    )
# ---------------------------------------------------------------------------
# ── SENTINEL-3 OLCI ─────────────────────────────────────────────────────────
# 21 bands: B01–B21 (400–1020 nm)
# True-colour approximation: B08 (665 nm/red), B06 (560 nm/green), B04 (490 nm/blue)
# ---------------------------------------------------------------------------

def fetch_sentinel3_olci(
    bbox: list[float],
    start_date: str,
    end_date: str,
    *,
    preset: Optional[str] = "true_color",    # "otci"    
    custom_bands: Optional[list[str]] = None,
    evalscript: Optional[str] = None,
    width: int = 512,
    height: int = 512,
    save_path: Optional[str] = None,
    as_geotiff: bool = False,
) -> dict:
    """
    Fetch a Sentinel-3 OLCI (Ocean and Land Colour Instrument) image.
    300 m resolution ocean/land colour sensor.

    Presets
    -------
    "true_color"  – Approximate RGB using B08 (red), B06 (green), B04 (blue)
    "otci"        – Terrestrial Chlorophyll Index colour-ramp visualisation

    Custom bands
    ------------
    21 spectral bands: B01 (400 nm) … B21 (1020 nm), plus quality bands.
    custom_bands=["B17","B08","B04"]  → NIR false colour

    as_geotiff: when True, returns a georeferenced GeoTIFF with raw FLOAT32
    reflectance values (or the raw OTCI index for the "otci" preset, no
    colormap) instead of an 8-bit display JPEG.
    """
    if evalscript is None:
        if custom_bands:
            if validate_bands(custom_bands, _S3_OLCI_BANDS):
                evalscript = _es_s3_custom_bands(custom_bands, sample_type="FLOAT32" if as_geotiff else "AUTO")
            else:
                raise ValueError(f"Unidentifed band in Sentinel-3 OLCI, Choose from the followinfg bands : {_S3_OLCI_BANDS}")
        elif preset:
            p = preset.lower()
            if p == "true_color":
                evalscript = (
                    _es_s3_custom_bands(["B08", "B06", "B04"], sample_type="FLOAT32")
                    if as_geotiff else _es_rgb("B08", "B06", "B04")
                )
            elif p == "otci":
                evalscript = (
                    _es_s3_otci_raw("B10", "B11", "B12")
                    if as_geotiff else _es_s3_otci("B10", "B11", "B12")
                )
            else:
                raise ValueError(
                    f"Unknown S3 OLCI preset '{preset}'. Choose: true_color | otci"
                )
        else:
            raise ValueError("Provide preset=, custom_bands=, or evalscript=.")

    return _fetch(
        collection_type="sentinel-3-olci",
        evalscript=evalscript,
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        width=width,
        height=height,
        save_path=save_path,
        output_format="tiff" if as_geotiff else "jpeg",
    )


# ---------------------------------------------------------------------------
# ── SENTINEL-3 SLSTR ────────────────────────────────────────────────────────
# Dual-view (nadir + oblique) thermal and optical sensor.
# Nadir bands: S1–S6 (0.55–1.64 µm), S7–S9 + F1–F2 (thermal).
# True colour approximation: S3 (1.375 µm), S2 (0.659 µm), S1 (0.555 µm)
#   → adjusted gain since S-bands are not standard visible
# Better visible RGB: S3/S2/S1 with gain ~3.5 for approximate true colour.
# ---------------------------------------------------------------------------
_S3_SLSTR_BANDS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "F1", "F2"]
def _es_s3_slstr_custom_bands(bands: list[str], sample_type: str = "AUTO") -> str:
    """SLSTR-safe custom bands — no units constraint (thermal bands aren't reflectance)."""
    n = len(bands)
    bands_js = ", ".join(f'"{b}"' for b in bands)
    returns = ", ".join(f"s.{b}" for b in bands)
    return (
        "//VERSION=3\n"
        "function setup(){return{"
        f'input:[{{bands:[{bands_js}]}}],'   # <-- no units:"REFLECTANCE"
        f'output:{{bands:{n},sampleType:SampleType.{sample_type}}}'
        "}}\n"
        f"function evaluatePixel(s){{return[{returns}]}}"
    )

def _es_s3_slstr_ndvi(nir: str = "S3", r: str = "S2") -> str:
    return (
        "//VERSION=3\n"
        "function setup(){return{"
        f'input:["{r}","{nir}"],'
        'output:{bands:3,sampleType:"AUTO"}'
        "}}\n"
        f"function evaluatePixel(s){{"
        f"let NDVI=index(s.{nir},s.{r});"
        "const viz=ColorGradientVisualizer.createWhiteGreen(-0.1,1.0);"
        "return viz.process(NDVI)"
        "}"
    )


def _es_s3_slstr_ndvi_raw(nir: str = "S3", r: str = "S2") -> str:
    """Raw single-band FLOAT32 NDVI (no colour-gradient visualizer)."""
    return (
        "//VERSION=3\n"
        "function setup(){return{"
        f'input:["{r}","{nir}"],'
        'output:{bands:1,sampleType:"FLOAT32"}'
        "}}\n"
        f"function evaluatePixel(s){{return[index(s.{nir},s.{r})]}}"
    )


def fetch_sentinel3_slstr(
    bbox: list[float],
    start_date: str,
    end_date: str,
    *,
    preset: Optional[str] = "false_color", # "ndvi"       
    custom_bands: Optional[list[str]] = None,
    evalscript: Optional[str] = None,
    width: int = 512,
    height: int = 512,
    save_path: Optional[str] = None,
    as_geotiff: bool = False,
) -> dict:
    """
    Fetch a Sentinel-3 SLSTR (Sea and Land Surface Temperature Radiometer) image.
    1 km resolution (500 m for S1–S3), dual-view instrument.

    Presets
    -------
    "false_color"  – Approximate visible RGB: S3 (SWIR-ish), S2 (red), S1 (green)
                    Note: SLSTR has no dedicated blue band; S1 stands in.
    "ndvi"         – Colour-gradient NDVI visualisation

    as_geotiff: when True, returns a georeferenced GeoTIFF with raw FLOAT32
    band/index values (no gain, no colour visualizer) instead of an 8-bit
    display JPEG.
    """
    if evalscript is None:
        if custom_bands:
            if validate_bands(custom_bands, _S3_SLSTR_BANDS):
                evalscript = _es_s3_slstr_custom_bands(custom_bands, sample_type="FLOAT32" if as_geotiff else "AUTO")
            else:
                raise ValueError(f"Unidentifed band in Sentinel-3 SLSTR, Choose from the followinfg bands : {_S3_SLSTR_BANDS}")
        elif preset:
            p = preset.lower()
            if p == "false_color":
                evalscript = (
                    _es_s3_slstr_custom_bands(["S3", "S2", "S1"], sample_type="FLOAT32")
                    if as_geotiff else _es_rgb("S3", "S2", "S1", gain=2)
                )
            elif p == "ndvi":
                evalscript = _es_s3_slstr_ndvi_raw("S3", "S2") if as_geotiff else _es_s3_slstr_ndvi("S3", "S2")
            else:
                raise ValueError(
                    f"Unknown S3 SLSTR preset '{preset}'. Choose: false_color | ndvi"
                )
        else:
            raise ValueError("Provide preset=, custom_bands=, or evalscript=.")

    return _fetch(
        collection_type="sentinel-3-slstr",
        evalscript=evalscript,
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        width=width,
        height=height,
        save_path=save_path,
        output_format="tiff" if as_geotiff else "jpeg",
    )


# ---------------------------------------------------------------------------
# ── SENTINEL-3 SYN L2 ───────────────────────────────────────────────────────
# Synergy product combining OLCI + SLSTR.
# Bands Syn_Oa01 … Syn_Oa21 (OLCI channels) + Syn_S1 … Syn_S6 (SLSTR channels)
# True colour: Syn_Oa08 (R), Syn_Oa06 (G), Syn_Oa04 (B)
# ---------------------------------------------------------------------------
_S3_SLSYN_BANDS  = ["B01","B02","B03","B04","B05","B06","B07","B08","B09","B10","B11",
          "B12","B16","B17","B18", "B21","S1", "S2", "S3", "S4", "S5", "S6"]

def _es_s3_ndvi(nir: str = "S3", r: str = "S2", sample_type: str = "AUTO") -> str:
    return (
        "//VERSION=3\n"
        "function setup(){return{"
        f'input:["{r}","{nir}"],'
        f'output:{{bands:1,sampleType:SampleType.{sample_type}}}'
        "}}\n"
        f"function evaluatePixel(s){{return[(s.{nir}-s.{r})/(s.{nir}+s.{r})]}}"
    )



def fetch_sentinel3_syn_l2(
    bbox: list[float],
    start_date: str,
    end_date: str,
    *,
    preset: Optional[str] = "true_color",        # "true_color"
    custom_bands: Optional[list[str]] = None,
    evalscript: Optional[str] = None,
    width: int = 512,
    height: int = 512,
    save_path: Optional[str] = None,
    as_geotiff: bool = False,
) -> dict:
    """
    Fetch a Sentinel-3 SYN L2 (Synergy OLCI+SLSTR combined) image.
    ~300 m resolution, surface reflectance.

    Presets
    -------
    "true_color"  – RGB using Syn_Oa08 (665 nm), Syn_Oa06 (560 nm), Syn_Oa04 (490 nm)
    "ndvi"        – (NIR - Red) / (NIR + Red) using SLSTR-derived S3/S2 channels

    Custom bands
    ------------
    OLCI synergy channels: Syn_Oa01 … Syn_Oa21
    SLSTR synergy channels: Syn_S1 … Syn_S6

    as_geotiff: when True, returns a georeferenced GeoTIFF with raw FLOAT32
    values instead of an 8-bit display JPEG.
    """
    if evalscript is None:
        if custom_bands:
            if validate_bands(custom_bands, _S3_SLSYN_BANDS):
                evalscript = _es_s3_custom_bands(custom_bands, sample_type="FLOAT32" if as_geotiff else "AUTO")
            else:
                raise ValueError(f"Unidentifed band in Sentinel-3 SLSYN, Choose from the followinfg bands : {_S3_SLSYN_BANDS}")
        elif preset:
            p = preset.lower()
            if p == "true_color":
                evalscript = (
                    _es_s3_custom_bands(["B08", "B06", "B04"], sample_type="FLOAT32")
                    if as_geotiff else _es_rgb("B08", "B06", "B04")
                )
            elif p == "ndvi":
                evalscript = _es_s3_ndvi("S3", "S2", sample_type="FLOAT32" if as_geotiff else "AUTO")
            else:
                raise ValueError(
                    f"Unknown S3 SYN L2 preset '{preset}'. Choose: true_color | ndvi"
                )
        else:
            raise ValueError("Provide preset=, custom_bands=, or evalscript=.")

    return _fetch(
        collection_type="sentinel-3-synergy-l2",
        evalscript=evalscript,
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        width=width,
        height=height,
        save_path=save_path,
        output_format="tiff" if as_geotiff else "jpeg",
    )

def _es_custom_bands(bands: list[str], gain: float = 2.5, force_raw: bool = False) -> str:
    """
    Build an evalscript for arbitrary band names.
    For 3 bands → RGB output (gain applied).
    For 1 band  → single-channel greyscale output (gain applied).
    For other counts → raw output (no gain), sampleType FLOAT32.

    force_raw=True always takes the raw/no-gain/FLOAT32 path regardless of
    band count — use for GeoTIFF/analysis-ready output (e.g. raster_band_statistics).
    """
    n = len(bands)
    bands_js = ", ".join(f'"{b}"' for b in bands)
    if not force_raw and n == 3:
        r, g, bl = bands
        return (
            "//VERSION=3\n"
            f'function setup(){{return{{input:[{bands_js}],output:{{bands:3,sampleType:"AUTO"}}}}}}\n'
            f"function evaluatePixel(s){{return[{gain}*s.{r},{gain}*s.{g},{gain}*s.{bl}]}}"
        )
    elif not force_raw and n == 1:
        b0 = bands[0]
        return (
            "//VERSION=3\n"
            f'function setup(){{return{{input:["{b0}"],output:{{bands:1,sampleType:"AUTO"}}}}}}\n'
            f"function evaluatePixel(s){{return[{gain}*s.{b0}]}}"
        )
    else:
        returns = ",".join(f"s.{b}" for b in bands)
        return (
            "//VERSION=3\n"
            f'function setup(){{return{{input:[{bands_js}],output:{{bands:{n},sampleType:"FLOAT32"}}}}}}\n'
            f"function evaluatePixel(s){{return[{returns}]}}"
        )

# ---------------------------------------------------------------------------
# ── SENTINEL-5P L2 ──────────────────────────────────────────────────────────
# Single-value trace-gas products. No optical RGB—each band is a geophysical
# quantity (mol/m², DU, etc.).
# ---------------------------------------------------------------------------

_S5P_BAND_MAP = {
    "no2":  "NO2",    # Nitrogen dioxide tropospheric column
    "co":   "CO",     # Carbon monoxide total column
    "o3":   "O3",     # Ozone total column
    "so2":  "SO2",    # Sulphur dioxide total column
    "ch4":  "CH4",    # Methane total column
    "hcho": "HCHO",   # Formaldehyde total column
    "aer_ai_340_380": "AER_AI_340_380",  # UV aerosol index
    "cloud_fraction": "CLOUD_FRACTION",
}


def _es_s5p_single(band_name: str, scale: float = 1e4) -> str:
    """
    Simple single-band S5P visualisation.
    Values are scaled to [0,1] for display; adjust scale per product.
    """
    return (
        "//VERSION=3\n"
        f'function setup(){{return{{input:["{band_name}","dataMask"],output:{{bands:1,sampleType:"AUTO"}}}}}}\n'
        "function evaluatePixel(s){\n"
        f"  if(!s.dataMask)return[0];\n"
        f"  return[Math.max(0,Math.min(1,s.{band_name}*{scale}))]\n"
        "}"
    )


def _es_s5p_raw(band_name: str) -> str:
    """
    Raw, unscaled, unclamped physical value for a single S5P band — used for
    as_geotiff=True instead of the scaled/clamped display visualisation
    (_es_s5p_single), which would otherwise silently corrupt the values in
    a "GeoTIFF" output.
    """
    return (
        "//VERSION=3\n"
        f'function setup(){{return{{input:["{band_name}"],output:{{bands:1,sampleType:"FLOAT32"}}}}}}\n'
        f"function evaluatePixel(s){{return[s.{band_name}]}}"
    )


def _es_s5p_raw_with_mask(band_name: str) -> str:
    """Raw FLOAT32 band plus dataMask (2 bands) — dataMask is 0 where the
    pixel was removed by minQa or has no overpass, so NaN and filtered
    pixels can be told apart from genuine values downstream."""
    return (
        "//VERSION=3\n"
        f'function setup(){{return{{input:[{{bands:["{band_name}","dataMask"]}}],'
        'output:{bands:2,sampleType:"FLOAT32"}}}\n'
        f"function evaluatePixel(s){{return[s.{band_name},s.dataMask]}}"
    )


def fetch_sentinel5p_l2(
    bbox: list[float],
    start_date: str,
    end_date: str,
    *,
    preset: Optional[str] = "no2",
    custom_bands: Optional[list[str]] = None,
    evalscript: Optional[str] = None,
    width: int = 512,
    height: int = 512,
    save_path: Optional[str] = None,
    as_geotiff: bool = False,
    min_qa: Optional[int] = None,
    timeliness: Optional[str] = None,
    with_data_mask: bool = False,
    **fetch_kwargs,
) -> dict:
    """
    Fetch a Sentinel-5P L2 trace-gas product.
    Resolution ~3.5 × 5.5 km (TROPOMI footprint).

    Presets (greyscale single-band visualisations, or raw values if as_geotiff)
    -------
    "no2"             – NO₂ tropospheric column
    "co"              – CO total column
    "o3"              – O₃ total column
    "so2"             – SO₂ total column
    "ch4"             – CH₄ total column
    "hcho"            – HCHO total column
    "aer_ai_340_380"  – UV aerosol index
    "cloud_fraction"  – Cloud fraction

    Custom bands
    ------------
    Supply any valid S5P band name directly, e.g. custom_bands=["NO2"].

    as_geotiff: when True, returns a georeferenced GeoTIFF with the raw,
    unscaled physical value (mol/m², DU, etc.) as FLOAT32 instead of the
    0-1 clamped/scaled display greyscale — required for quantitative use.

    min_qa: Sentinel Hub `minQa` processing option (0-100). Pixels with
    qa_value*100 below it come back as no-data. The per-pixel qa_value
    itself is not exposed as a band. Sentinel Hub's default for NO2 is 75.

    timeliness: optional "NRTI" | "OFFL" | "RPRO" data filter. Leave None
    for multi-year series: CDSE serves RPRO (v2.4 reprocessing) up to
    mid-2022 and OFFL afterwards, with a single product per orbit, so
    filtering on "OFFL" silently drops 2018-2022.

    with_data_mask: with as_geotiff and a preset, return [band, dataMask].

    fetch_kwargs: forwarded to _fetch (timeout, max_retries, return_image,
    resolve_save_path).

    One product type per request: NO2 and CLOUD_FRACTION (CLOUD product)
    cannot be combined in a single evalscript.
    """
    if evalscript is None:
        if custom_bands:
            evalscript = _es_custom_bands(custom_bands, force_raw=as_geotiff)
        elif preset:
            p = preset.lower()
            band = _S5P_BAND_MAP.get(p)
            if band is None:
                raise ValueError(
                    f"Unknown S5P preset '{preset}'. "
                    f"Choose: {', '.join(_S5P_BAND_MAP.keys())}"
                )
            if as_geotiff:
                evalscript = _es_s5p_raw_with_mask(band) if with_data_mask else _es_s5p_raw(band)
            else:
                evalscript = _es_s5p_single(band)
        else:
            raise ValueError("Provide preset=, custom_bands=, or evalscript=.")

    proc = {"minQa": int(min_qa)} if min_qa is not None else None
    data_filter_extra = {"timeliness": timeliness} if timeliness else None

    return _fetch(
        collection_type="sentinel-5p-l2",
        evalscript=evalscript,
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        width=width,
        height=height,
        save_path=save_path,
        output_format="tiff" if as_geotiff else "jpeg",
        data_filter_extra=data_filter_extra,
        processing_options=proc,
        **fetch_kwargs,
    )


# ---------------------------------------------------------------------------
# ── LANDSAT OT L1 (Landsat 8 / 9) ──────────────────────────────────────────
# Bands: B01 (coastal), B02 (blue), B03 (green), B04 (red), B05 (NIR),
#        B06 (SWIR-1), B07 (SWIR-2), B08 (pan), B09 (cirrus), B10/B11 (thermal)
# True colour: B04 (red), B03 (green), B02 (blue)
# ---------------------------------------------------------------------------

def fetch_landsat_ot_l1(
    bbox: list[float],
    start_date: str,
    end_date: str,
    *,
    preset: Optional[str] = "true_color",
    custom_bands: Optional[list[str]] = None,
    evalscript: Optional[str] = None,
    max_cloud_cover: Optional[float] = None,
    mosaicking_order: str = "leastCC",
    width: int = 512,
    height: int = 512,
    save_path: Optional[str] = None,
    as_geotiff: bool = False,
) -> dict:
    """
    Fetch a Landsat 8/9 OLI-TIRS L1 image (~30 m resolution).

    Presets
    -------
    "true_color"  – Natural colour RGB: R=B04, G=B03, B=B02

    Custom bands
    ------------
    B01 (coastal/aerosol), B02 (blue), B03 (green), B04 (red),
    B05 (NIR), B06 (SWIR-1), B07 (SWIR-2), B08 (panchromatic),
    B09 (cirrus), B10 (TIRS-1 thermal), B11 (TIRS-2 thermal)
    custom_bands=["B07","B05","B04"]  → SWIR false colour
    custom_bands=["B05","B04","B03"]  → NIR false colour (vegetation)

    as_geotiff: when True, returns a georeferenced GeoTIFF with raw
    FLOAT32 values instead of a display-oriented 8-bit JPEG — use for
    downstream raster-analysis tools (metadata_raster, raster_band_statistics, ...).
    """
    if evalscript is None:
        if custom_bands:
            evalscript = _es_custom_bands(custom_bands, force_raw=as_geotiff)
        elif preset:
            p = preset.lower()
            if p == "true_color":
                evalscript = _es_rgb(
                    "B04", "B03", "B02",
                    gain=1.0 if as_geotiff else 2.5,
                    sample_type="FLOAT32" if as_geotiff else "AUTO",
                )
            else:
                raise ValueError(
                    f"Unknown Landsat OT L1 preset '{preset}'. Choose: true_color"
                )
        else:
            raise ValueError("Provide preset=, custom_bands=, or evalscript=.")

    df_extra: dict = {"mosaickingOrder": mosaicking_order}
    if max_cloud_cover is not None:
        df_extra["maxCloudCoverage"] = max_cloud_cover

    return _fetch(
        collection_type="landsat-ot-l1",
        evalscript=evalscript,
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        width=width,
        height=height,
        data_filter_extra=df_extra,
        save_path=save_path,
        output_format="tiff" if as_geotiff else "jpeg",
    )


# ---------------------------------------------------------------------------
# ── DEM ─────────────────────────────────────────────────────────────────────
# Band: DEM (elevation in metres)
# No time range required — pass any date or use sentinel hub defaults.
# ---------------------------------------------------------------------------

_DEM_HILLSHADE_ES = """//VERSION=3
function setup(){return{input:["DEM"],output:{bands:1,sampleType:"AUTO"}}}
function evaluatePixel(s){
  // Simple greyscale normalisation: 0 m → black, 8000 m → white
  return[Math.max(0,Math.min(1,s.DEM/8000))]
}"""

_DEM_COLORMAP_ES = """//VERSION=3
function setup(){return{input:["DEM"],output:{bands:3,sampleType:"AUTO"}}}
function evaluatePixel(s){
  var v=Math.max(0,Math.min(1,s.DEM/5000));
  // Blue (low) → green → yellow → red (high) ramp
  if(v<0.25)return[0,v*4,1];
  if(v<0.5)return[0,1,(0.5-v)*4];
  if(v<0.75)return[(v-0.5)*4,1,0];
  return[1,(1-v)*4,0];
}"""

_DEM_RAW_ES = """//VERSION=3
function setup(){return{input:["DEM"],output:{bands:1,sampleType:"FLOAT32"}}}
function evaluatePixel(s){return[s.DEM]}"""


def fetch_dem(
    bbox: list[float],
    start_date: str = "2020-01-01",
    end_date: str = "2020-12-31",
    *,
    preset: Optional[str] = "elevation_grey",
    custom_bands: Optional[list[str]] = None,  # typically ["DEM"]
    evalscript: Optional[str] = None,
    dem_instance: str = "COPERNICUS_30", # COPERNICUS_30 | COPERNICUS_90 | MAPZEN
    width: int = 512,
    height: int = 512,
    save_path: Optional[str] = None,
    as_geotiff: bool = False,
) -> dict:
    """
    Fetch a Digital Elevation Model image.
    DEM products are static (not time-dependent); date range is required by the
    API but doesn't filter data.

    Presets
    -------
    "elevation_grey"  – Greyscale 0–8000 m normalised
    "elevation_color" – Colour ramp (blue=low → red=high, 0–5000 m)

    Custom bands
    ------------
    The only band is "DEM" (elevation in metres, float).

    as_geotiff: when True, ignores the display presets above and always
    returns a georeferenced GeoTIFF with raw FLOAT32 elevation values in
    metres (no display normalisation) — use for scientific/analysis use
    (metadata_raster, raster_band_statistics, etc.).

    dem_instance
    ------------
    "COPERNICUS_30"  – Copernicus DEM GLO-30 (default, 30 m)
    "COPERNICUS_90"  – Copernicus DEM GLO-90 (90 m)
    "MAPZEN"         – Mapzen Terrain Tiles
    """
    if evalscript is None:
        if as_geotiff:
            evalscript = _DEM_RAW_ES
        elif custom_bands:
            evalscript = _es_custom_bands(custom_bands)
        elif preset:
            p = preset.lower()
            if p in ("elevation_grey", "elevation_gray"):
                evalscript = _DEM_HILLSHADE_ES
            elif p == "elevation_color":
                evalscript = _DEM_COLORMAP_ES
            else:
                raise ValueError(
                    f"Unknown DEM preset '{preset}'. "
                    "Choose: elevation_grey | elevation_color"
                )
        else:
            raise ValueError("Provide preset=, custom_bands=, or evalscript=.")

    proc: dict = {"demInstance": dem_instance}

    return _fetch(
        collection_type="dem",
        evalscript=evalscript,
        bbox=bbox,
        start_date=start_date,
        end_date=end_date,
        width=width,
        height=height,
        processing_options=proc,
        save_path=save_path,
        output_format="tiff" if as_geotiff else "jpeg",
    )