"""Which satellites flew over the event, and when: historical TLEs from Space-Track propagated with SGP4.

Celestrak only serves the current element set, which is useless for a past event; Space-Track's gp_history class
returns every element set in a date range (needs SPACETRACK_USER / SPACETRACK_PASSWORD)."""
import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import requests
from pyorbital.astronomy import sun_zenith_angle
from pyproj import Transformer
from sgp4.api import Satrec

from .config import REGION_SIZE_M

LOGIN_URL = "https://www.space-track.org/ajaxauth/login"
HISTORY_URL = ("https://www.space-track.org/basicspacedata/query/class/gp_history/NORAD_CAT_ID/{ids}"
               "/EPOCH/{start:%Y-%m-%d}--{end:%Y-%m-%d}/orderby/EPOCH%20asc/format/json")
TLE_MARGIN = timedelta(days=2)          # element sets are fetched this far beyond the window on both sides
STEP_S = 20                             # propagation step (s); a LEO ground track moves ~135 km in that time
EARTH_RADIUS_KM = 6371.0
GEO_MAX_VIEW_ANGLE_DEG = 70.0           # same usability limit as fetchers/eumetsat.py
SUN_SYNC_INCLINATION_DEG = (97.0, 100.0)   # every polar orbiter of the database is sun-synchronous
GEO_REVS_PER_DAY = (0.99, 1.01)
S3_REACH_KM = 1000 + REGION_SIZE_M / 2 ** 0.5 / 1000   # swath edge, plus the half-diagonal of the regional box it can still clip
_ECEF_TO_GEODETIC = Transformer.from_crs(4978, 4326, always_xy=True)


@dataclass(frozen=True)
class Satellite:
    """A platform of the satellite database. reach_km = largest ground distance between the sub-satellite track and a
    point its widest instrument still images (half swath; the far swath edge for side-looking Sentinel-1 and for the
    westward-tilted Sentinel-3 instruments). It is an upper bound: availability.csv says what was actually acquired.
    reach_km = 0 marks a geostationary platform. since/until bound the period the platform could acquire data: a
    retired satellite stays tracked by Space-Track, so its TLEs alone would keep producing passes."""
    code: str               # file-name satellite field
    norad_id: int
    instruments: str
    reach_km: float
    since: str              # launch date (UTC, ISO)
    until: str = ""         # last day of operations (UTC, ISO); empty = still operating

    def operating(self, times):
        """Boolean mask of the times (datetime64 array) at which the platform was in service."""
        return (times >= np.datetime64(self.since)) & (times < np.datetime64(self.until or "9999-12-30") + np.timedelta64(1, "D"))


SATELLITES = (
    Satellite("S1A", 39634, "SAR", 650, "2014-04-03"), Satellite("S1B", 41456, "SAR", 650, "2016-04-25", "2021-12-23"),
    Satellite("S1C", 62261, "SAR", 650, "2024-12-05"), Satellite("S1D", 66315, "SAR", 650, "2025-11-04"),
    Satellite("S2A", 40697, "MSI", 145, "2015-06-23"), Satellite("S2B", 42063, "MSI", 145, "2017-03-07"),
    Satellite("S2C", 60989, "MSI", 145, "2024-09-05"),
    Satellite("S3A", 41335, "OLCI+SLSTR", S3_REACH_KM, "2016-02-16"), Satellite("S3B", 43437, "OLCI+SLSTR", S3_REACH_KM, "2018-04-25"),
    Satellite("TERRA", 25994, "MODIS", 1165, "1999-12-18"), Satellite("AQUA", 27424, "MODIS", 1165, "2002-05-04"),
    Satellite("SNPP", 37849, "VIIRS", 1530, "2011-10-28"), Satellite("NOAA20", 43013, "VIIRS", 1530, "2017-11-18"),
    Satellite("NOAA21", 54234, "VIIRS", 1530, "2022-11-10"),
    Satellite("LANDSAT8", 39084, "OLI+TIRS", 92, "2013-02-11"), Satellite("LANDSAT9", 49260, "OLI2+TIRS2", 92, "2021-09-27"),
    Satellite("MSG2", 28912, "SEVIRI", 0, "2005-12-21"), Satellite("MSG3", 38552, "SEVIRI", 0, "2012-07-05"),
    Satellite("MSG4", 40732, "SEVIRI", 0, "2015-07-15"), Satellite("MTI1", 54743, "FCI", 0, "2022-12-13"),
)


def historical_tles(start, end, cache_path):
    """{norad_id: [(epoch, line1, line2), ...]} for every database satellite between start and end, cached as JSON.

    The cache is reused only if it was fetched for the same satellites and covers the requested period."""
    request = {"ids": [s.norad_id for s in SATELLITES], "start": f"{start - TLE_MARGIN:%Y-%m-%d}", "end": f"{end + TLE_MARGIN:%Y-%m-%d}"}
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if (isinstance(cached, dict) and cached.get("ids") == request["ids"]
            and cached["start"] <= request["start"] and cached["end"] >= request["end"]):
        rows = cached["rows"]
    else:
        session = requests.Session()
        login = session.post(LOGIN_URL, timeout=60, data={"identity": os.environ["SPACETRACK_USER"],
                                                          "password": os.environ["SPACETRACK_PASSWORD"]})
        if login.status_code != 200 or "Failed" in login.text:
            raise RuntimeError(f"Space-Track login failed ({login.status_code})")
        url = HISTORY_URL.format(ids=",".join(map(str, request["ids"])), start=start - TLE_MARGIN, end=end + TLE_MARGIN)
        response = session.get(url, timeout=300)
        response.raise_for_status()
        rows = [{k: r[k] for k in ("NORAD_CAT_ID", "EPOCH", "TLE_LINE1", "TLE_LINE2")} for r in response.json()]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({**request, "rows": rows}))
    tles = {}
    for row in rows:
        tles.setdefault(int(row["NORAD_CAT_ID"]), []).append(
            (datetime.fromisoformat(row["EPOCH"][:19]), row["TLE_LINE1"], row["TLE_LINE2"]))
    return tles


def orbit_anomalies(tles, start, end):
    """Satellites in service between start and end whose element sets contradict the database: none at all, or an orbit
    of the wrong kind (what a wrong NORAD ID looks like). Returns one message per anomaly."""
    in_window, problems = np.array([start, end], dtype="datetime64[s]"), []
    for satellite in SATELLITES:
        if not satellite.operating(in_window).any():
            continue
        elements = tles.get(satellite.norad_id)
        if not elements:
            problems.append(f"{satellite.code}: no element sets for NORAD {satellite.norad_id}")
            continue
        line2 = elements[len(elements) // 2][2]
        inclination_deg, revs_per_day = float(line2[8:16]), float(line2[52:63])
        value, (low, high), what = ((revs_per_day, GEO_REVS_PER_DAY, "rev/day (geostationary expected)") if satellite.reach_km == 0
                                    else (inclination_deg, SUN_SYNC_INCLINATION_DEG, "deg inclination (sun-synchronous expected)"))
        if not low <= value <= high:
            problems.append(f"{satellite.code}: NORAD {satellite.norad_id} has {value:.2f} {what}")
    return problems


def _ground_track(elements, times):
    """Sub-satellite (lat, lon) in degrees at each time, each sample propagated from the element set nearest in epoch.

    SGP4 gives the position in the TEME frame; rotating by Greenwich sidereal time gives Earth-fixed coordinates
    (polar motion and UT1-UTC ignored: under 1 km on the ground)."""
    epochs = np.array([e for e, _, _ in elements], dtype="datetime64[s]")
    wanted = np.array(times, dtype="datetime64[s]")
    after = np.clip(np.searchsorted(epochs, wanted), 1, len(epochs) - 1) if len(epochs) > 1 else np.zeros(len(wanted), int)
    nearest = np.where(np.abs(wanted - epochs[after - 1]) <= np.abs(epochs[after] - wanted), after - 1, after)
    julian = wanted.astype("int64") / 86400.0 + 2440587.5
    day, fraction = np.floor(julian), julian - np.floor(julian)
    teme_km = np.empty((len(times), 3))
    for index in np.unique(nearest):
        chosen = np.flatnonzero(nearest == index)
        _, teme_km[chosen], _ = Satrec.twoline2rv(elements[index][1], elements[index][2]).sgp4_array(day[chosen], fraction[chosen])
    centuries = (julian - 2451545.0) / 36525.0
    sidereal_s = 67310.54841 + (876600 * 3600 + 8640184.812866) * centuries + 0.093104 * centuries ** 2 - 6.2e-6 * centuries ** 3
    theta = np.radians((sidereal_s / 240.0) % 360.0)
    x = np.cos(theta) * teme_km[:, 0] + np.sin(theta) * teme_km[:, 1]
    y = -np.sin(theta) * teme_km[:, 0] + np.cos(theta) * teme_km[:, 1]
    lon, lat, _ = _ECEF_TO_GEODETIC.transform(x * 1000, y * 1000, teme_km[:, 2] * 1000)
    age_h = np.abs(wanted - epochs[nearest]).astype("timedelta64[s]").astype(float) / 3600
    return np.asarray(lat), np.asarray(lon), age_h


def _central_angle_deg(lat, lon, target_lat, target_lon):
    """Great-circle angle (deg) between track points and the target."""
    lat, lon, target_lat, target_lon = map(np.radians, (lat, lon, target_lat, target_lon))
    cosine = np.sin(lat) * np.sin(target_lat) + np.cos(lat) * np.cos(target_lat) * np.cos(lon - target_lon)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def overpasses(lon, lat, start, end, tles):
    """Every pass of every database satellite within reach of (lon, lat) deg between start and end (UTC).

    Returns a time-sorted list of dicts. Polar orbiters get one row per pass at closest approach; a geostationary
    platform that sees the point gets a single row covering the whole window."""
    times = [start + timedelta(seconds=STEP_S * i) for i in range(int((end - start).total_seconds() // STEP_S) + 1)]
    rows, operating_at = [], np.array(times, dtype="datetime64[s]")
    for satellite in SATELLITES:
        elements, operating = tles.get(satellite.norad_id), satellite.operating(operating_at)
        if not elements or not operating.any():
            continue                                        # not in orbit, not tracked or not in service during the window
        track_lat, track_lon, age_h = _ground_track(elements, times)
        angle = _central_angle_deg(track_lat, track_lon, lat, lon)
        common = {"satellite": satellite.code, "norad_id": satellite.norad_id, "instruments": satellite.instruments}
        if satellite.reach_km == 0:
            if angle.mean() <= GEO_MAX_VIEW_ANGLE_DEG:
                rows.append({**common, "time": start, "kind": "geostationary", "ground_distance_km": None,
                             "direction": "", "sun_zenith_deg": None, "subsatellite_lon": round(float(np.median(track_lon)), 2),
                             "view_angle_deg": round(float(angle.mean()), 1), "tle_age_h": round(float(age_h.max()), 1)})
            continue
        distance = np.radians(angle) * EARTH_RADIUS_KM
        near = np.flatnonzero((distance <= satellite.reach_km) & operating)
        for run in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1) if len(near) else []:
            i = run[distance[run].argmin()]
            j = min(i + 1, len(times) - 1)
            rows.append({**common, "time": times[i], "kind": "pass", "ground_distance_km": round(float(distance[i]), 1),
                         "direction": "ASCENDING" if track_lat[j] >= track_lat[j - 1] else "DESCENDING",
                         "sun_zenith_deg": round(float(sun_zenith_angle(times[i], lon, lat)), 1),
                         "subsatellite_lon": round(float(track_lon[i]), 2), "view_angle_deg": None,
                         "tle_age_h": round(float(age_h[i]), 1)})
    return sorted(rows, key=lambda r: (r["time"], r["satellite"]))
