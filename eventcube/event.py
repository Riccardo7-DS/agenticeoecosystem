"""An event = one ImpactMesh sub-event (e.g. EMSR527_6) plus its Copernicus EMS activation metadata, or a fire-free
control on the same AOI (NegativeEvent, e.g. EMSR527_6NEG60)."""
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path

import requests
import xarray as xr

from .config import AOI_PIXEL_M, EVENT_TIMESTEP, IMPACTMESH_DIR, OUTPUT_DIR, WINDOW_BUFFER
from .grids import Grid, region_grid

CEMS_ACTIVATION_URL = "https://mapping.emergency.copernicus.eu/activations/api/activations/{code}/"
CEMS_LIST_URL = "https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/public-activations-info/"
TILE_NAME = re.compile(r"(?P<event>EMSR\d+)_(?P<sub>[^_]+)_(?P<mgrs>[^_]+)_x(?P<x>\d+)_y(?P<y>\d+)_")
TILE_PX = 256


@dataclass
class Event:
    """Everything the pipeline needs to know about one sub-event, derived from its ID alone."""
    event_id: str        # e.g. "EMSR527"
    subevent_id: str     # e.g. "6"

    @classmethod
    def parse(cls, text):
        """'EMSR527_6' -> Event('EMSR527', '6')."""
        event_id, _, subevent_id = text.upper().partition("_")
        if not subevent_id:
            raise ValueError(f"expected <eventID>_<subeventID>, e.g. EMSR527_6, got {text!r}")
        return cls(event_id, subevent_id)

    @property
    def key(self):
        """'EMSR527_6'."""
        return f"{self.event_id}_{self.subevent_id}"

    @property
    def has_labels(self) -> bool:
        """Whether ImpactMesh tiles (event step, burn mask, DEM) exist for this event; False for a NegativeEvent."""
        return True

    @property
    def out_dir(self) -> Path:
        """Output folder of this event."""
        return OUTPUT_DIR / self.key

    def tiles(self, modality):
        """ImpactMesh files of one modality (S2L2A, S1RTC, MASK, DEM) -> {(x_centre, y_centre) of the top-left pixel: path}."""
        found = {}
        for path in sorted((IMPACTMESH_DIR / modality).glob(f"{self.key}_*")):
            m = TILE_NAME.match(path.name)
            found[(int(m["x"]), int(m["y"]))] = path
        if not found:
            raise FileNotFoundError(f"no ImpactMesh {modality} tiles for {self.key} in {IMPACTMESH_DIR / modality}")
        return found

    @cached_property
    def _reference(self):
        """Attributes of the first S2 and S1 tile: CRS and the four acquisition times of each."""
        ref = {}
        for modality in ("S2L2A", "S1RTC"):
            ds = xr.open_zarr(next(iter(self.tiles(modality).values())))
            ref[modality] = {"epsg": int(ds.attrs["proj_code"].split(";")[0].split(":")[1]),
                             "times": [datetime.fromisoformat(str(t)[:19]) for t in ds.time.values],
                             "platforms": ds.attrs["platform"].split(";"),
                             "orbits": ds.attrs.get("sat_orbit_state", "").split(";")}
        return ref

    def times(self, modality):
        """The four ImpactMesh acquisition times (UTC) of S2L2A or S1RTC."""
        return self._reference[modality]["times"]

    def platforms(self, modality):
        """Platform short names ('S2A', 'S1B') of the four ImpactMesh time steps."""
        return [re.sub(r"(?i)sentinel-", "S", p).upper() for p in self._reference[modality]["platforms"]]

    @cached_property
    def aoi(self) -> Grid:
        """10 m grid covering the union of the sub-event's ImpactMesh tiles (tile names give pixel centres)."""
        xs, ys = zip(*self.tiles("S2L2A"))
        half, edge = AOI_PIXEL_M / 2, TILE_PX * AOI_PIXEL_M
        x_min, y_max = min(xs) - half, max(ys) + half
        return Grid("aoi", self._reference["S2L2A"]["epsg"], x_min, y_max, AOI_PIXEL_M,
                    round((max(xs) - half + edge - x_min) / AOI_PIXEL_M), round((y_max - (min(ys) + half - edge)) / AOI_PIXEL_M))

    def grid(self, product) -> Grid:
        """Target grid of a product: the AOI grid, or the regional box at the product's pixel size."""
        return self.aoi if product.grid == "aoi" else region_grid(self.aoi, product.pixel_m)

    @cached_property
    def cems(self):
        """Activation metadata from the Copernicus EMS API (cached in <out_dir>/cems.json)."""
        cache = self.out_dir / "cems.json"
        if cache.exists():
            return json.loads(cache.read_text())
        response = requests.get(CEMS_ACTIVATION_URL.format(code=self.event_id), timeout=60)
        response.raise_for_status()
        meta = response.json()
        meta["eventTime"] = self._cems_event_time()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(meta, indent=2))
        return meta

    def _cems_event_time(self):
        """Event onset from the rapid-mapping activation list (the per-activation endpoint omits it); None if not listed."""
        url, params = CEMS_LIST_URL, {"limit": 1000}
        while url:
            page = requests.get(url, params=params, timeout=60).json()
            for row in page["results"]:
                if row["code"] == self.event_id:
                    return row["eventTime"]
            url, params = page.get("next"), None
        return None

    @property
    def activation_time(self):
        """Copernicus EMS activation time (UTC)."""
        return datetime.fromisoformat(self.cems["activationTime"])

    @property
    def event_time(self):
        """Latest ImpactMesh event-step acquisition (UTC) across S2 and S1."""
        return max(self.times(m)[EVENT_TIMESTEP] for m in ("S2L2A", "S1RTC"))

    @property
    def onset_time(self):
        """Event onset reported by CEMS (UTC); None for the older activations CEMS lists without one."""
        text = self.cems.get("eventTime")
        return datetime.fromisoformat(text[:19]) if text else None

    @property
    def window(self):
        """(start, end) UTC: from the CEMS onset or the activation, whichever is earlier, to the ImpactMesh event
        timestamp (in whichever order they fall), widened by WINDOW_BUFFER on both sides."""
        start, end = sorted((min(filter(None, (self.onset_time, self.activation_time))), self.event_time))
        return start - WINDOW_BUFFER, end + WINDOW_BUFFER

    def summary(self):
        """JSON-serialisable description of the event, written to event.json."""
        start, end = self.window
        lon, lat = self.aoi.centre_lonlat
        return {"event": self.key, "label": "positive", "name": self.cems.get("name"),
                "category": self.cems.get("category", {}).get("name"),
                "countries": [c["short_name"] for c in self.cems.get("countries", [])],
                "cems_event_time": self.cems.get("eventTime"), "activation_time": self.activation_time.isoformat(),
                "impactmesh_times": {m: [t.isoformat() for t in self.times(m)] for m in ("S2L2A", "S1RTC")},
                "window": [start.isoformat(), end.isoformat()], "window_buffer_h": WINDOW_BUFFER.total_seconds() / 3600, "epsg": self.aoi.epsg, "utm_zone": self.aoi.utm_zone,
                "aoi_centre_lonlat": [lon, lat], "aoi_bounds_m": self.aoi.bounds, "aoi_shape_px": [self.aoi.height, self.aoi.width],
                "region_bounds_m": region_grid(self.aoi).bounds, "impactmesh_tiles": len(self.tiles("S2L2A"))}


@dataclass
class NegativeEvent(Event):
    """Fire-free control on the AOI of a built positive cube: same grids, window and trigger shifted back by offset_days.

    Everything comes from the positive's event.json (no ImpactMesh, no CEMS request). The trigger time is synthetic
    (the positive's activation minus the offset). Whether the shifted window really is fire-free is not checked here."""
    source_key: str = ""         # positive sub-event, e.g. "EMSR527_6"
    offset_days: int = 0         # how far back the window is shifted (days)

    @classmethod
    def of(cls, positive_key, offset_days):
        """'EMSR527_6', 60 -> NegativeEvent with key 'EMSR527_6NEG60' (no '_' in the sub-event: file names split on it)."""
        positive = Event.parse(positive_key)
        if offset_days <= 0:
            raise ValueError(f"offset_days must be positive, got {offset_days}")
        return cls(positive.event_id, f"{positive.subevent_id}NEG{offset_days}", positive.key, offset_days)

    @property
    def has_labels(self) -> bool:
        """No ImpactMesh labels exist for a shifted window."""
        return False

    @property
    def offset(self) -> timedelta:
        """The shift applied to every time of the positive."""
        return timedelta(days=self.offset_days)

    @cached_property
    def source(self) -> dict:
        """event.json of the positive cube; FileNotFoundError if that cube has not been planned."""
        return json.loads((OUTPUT_DIR / self.source_key / "event.json").read_text())

    def _shifted(self, text):
        """ISO time of the positive minus the offset (None stays None)."""
        return datetime.fromisoformat(text[:19]) - self.offset if text else None

    @cached_property
    def aoi(self) -> Grid:
        """The positive's 10 m AOI grid, rebuilt from its bounds and shape."""
        x_min, _, _, y_max = self.source["aoi_bounds_m"]
        height, width = self.source["aoi_shape_px"]
        grid = Grid("aoi", self.source["epsg"], x_min, y_max, AOI_PIXEL_M, width, height)
        if list(region_grid(grid).bounds) != list(self.source["region_bounds_m"]):
            raise ValueError(f"rebuilt region grid of {self.key} differs from {self.source_key}'s region_bounds_m")
        return grid

    @property
    def cems(self):
        """No CEMS activation exists for a control; name and countries come from the positive."""
        return {"name": self.source["name"], "countries": [{"short_name": c} for c in self.source["countries"]]}

    @property
    def activation_time(self):
        """Synthetic trigger: the positive's activation minus the offset (UTC)."""
        return self._shifted(self.source["activation_time"])

    @property
    def onset_time(self):
        """The positive's CEMS onset minus the offset (UTC), or None."""
        return self._shifted(self.source.get("cems_event_time"))

    @property
    def window(self):
        """The positive's window (as recorded in its event.json, overrides included) minus the offset."""
        return tuple(self._shifted(t) for t in self.source["window"])

    def summary(self):
        """event.json content: the keys the agents read, shifted times, and the provenance of the control."""
        start, end = self.window
        lon, lat = self.aoi.centre_lonlat
        onset = self.onset_time
        return {"event": self.key, "label": "negative", "source_event": self.source_key, "offset_days": self.offset_days,
                "synthetic_times": True, "name": self.source["name"], "category": self.source.get("category"),
                "countries": self.source["countries"], "cems_event_time": onset.isoformat() if onset else None,
                "activation_time": self.activation_time.isoformat(), "window": [start.isoformat(), end.isoformat()],
                "window_buffer_h": self.source.get("window_buffer_h"), "epsg": self.aoi.epsg, "utm_zone": self.aoi.utm_zone,
                "aoi_centre_lonlat": [lon, lat], "aoi_bounds_m": self.aoi.bounds,
                "aoi_shape_px": [self.aoi.height, self.aoi.width], "region_bounds_m": region_grid(self.aoi).bounds}
