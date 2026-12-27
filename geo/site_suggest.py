"""Where the photos (and a GPS track) say a building is. A suggestion only: nothing here reads or writes a database."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from engine.core.exif import (
    _decode_photo_exif,
    _exif_datetime_to_epoch,
    _on_earth,
    _rational_to_float,
)
from evidence.importers import TrackPoint

# ponytail: linear time-interpolation within a bracket (and nearest point at track edges); 30 s is about 40 m at walking pace
MAX_TIME_GAP_S = 30
# ponytail: one fixed limit (phone GPS noise plus a walk round a house); a very large site would need a setting
MAX_SPREAD_M = 100
_EARTH_RADIUS_M = 6_371_008.8


def _match_track_point(sorted_track: list[TrackPoint], sorted_times: np.ndarray, target_utc: float) -> TrackPoint | None:
    """Match ``target_utc`` to a sorted timed track, interpolating linearly inside a valid bracket."""
    if not len(sorted_times):
        return None
    hi = int(np.searchsorted(sorted_times, target_utc, side="left"))
    if hi < len(sorted_times) and sorted_times[hi] == target_utc:
        return sorted_track[hi]
    if hi == 0:
        return sorted_track[0] if sorted_times[0] - target_utc <= MAX_TIME_GAP_S else None
    if hi == len(sorted_times):
        return sorted_track[-1] if target_utc - sorted_times[-1] <= MAX_TIME_GAP_S else None

    p0, p1 = sorted_track[hi - 1], sorted_track[hi]
    t0, t1 = float(sorted_times[hi - 1]), float(sorted_times[hi])
    dt = t1 - t0
    if dt <= 0.0:
        return p0
    if dt > MAX_TIME_GAP_S or (target_utc - t0) > MAX_TIME_GAP_S or (t1 - target_utc) > MAX_TIME_GAP_S:
        return None

    alpha = (target_utc - t0) / dt
    lat = p0.latitude_deg + alpha * (p1.latitude_deg - p0.latitude_deg)
    dlon = ((p1.longitude_deg - p0.longitude_deg + 180.0) % 360.0) - 180.0
    lon = ((p0.longitude_deg + alpha * dlon + 180.0) % 360.0) - 180.0
    alt = (
        p0.altitude_m + alpha * (p1.altitude_m - p0.altitude_m)
        if p0.altitude_m is not None and p1.altitude_m is not None
        else None
    )
    hdop = max(p0.hdop, p1.hdop) if p0.hdop is not None and p1.hdop is not None else None
    acc = max(p0.accuracy_m, p1.accuracy_m) if p0.accuracy_m is not None and p1.accuracy_m is not None else None
    return TrackPoint(
        latitude_deg=float(lat),
        longitude_deg=float(lon),
        altitude_m=float(alt) if alt is not None else None,
        time_utc=float(target_utc),
        hdop=float(hdop) if hdop is not None else None,
        accuracy_m=float(acc) if acc is not None else None,
    )


def _read_photo(path: Path) -> tuple[TrackPoint | None, float | None]:
    """(own GPS position or None, capture wall clock as if it were UTC, or None)."""
    payload = path.read_bytes()
    _, _, gps = _decode_photo_exif(payload)
    try:
        exif = Image.open(io.BytesIO(payload)).getexif()
        # DateTimeOriginal only: the importer's acquired_at prefers DateTime, which an editor rewrites
        taken = exif.get_ifd(0x8769).get(0x9003)
        h_error = _rational_to_float(exif.get_ifd(0x8825).get(31))  # GPSHPositioningError, metres
    except Exception:  # not an image PIL can read (HEIC, damaged)
        return None, None
    wall = _exif_datetime_to_epoch(taken) if isinstance(taken, str) else None
    lat, lon = gps.get("latitude_deg"), gps.get("longitude_deg")
    if not _on_earth(lat, lon):
        return None, wall
    return TrackPoint(lat, lon, accuracy_m=h_error if h_error is not None and 0 <= h_error < np.inf else None), wall


def suggest_position(photos: list[tuple[str, Path | None]], track: list[TrackPoint] | None,
                     clock_offset_s: float | None) -> dict:
    """``track`` holds only timed points (None = no track given). ``clock_offset_s`` is added to a camera's clock to get
    UTC; without it EXIF time, which has no zone, is not matched."""
    raw_times = np.array([p.time_utc for p in track or []], dtype=float)
    if len(raw_times):
        order = np.argsort(raw_times, kind="stable")
        sorted_track = [track[int(i)] for i in order]
        times = raw_times[order]
    else:
        sorted_track = []
        times = raw_times
    found: list[TrackPoint] = []
    not_used: list[dict] = []
    used = {"photo_gps": 0, "track": 0}
    for photo_id, path in photos:
        own, wall = _read_photo(path) if path else (None, None)
        if own:
            found.append(own)
            used["photo_gps"] += 1
            continue
        if path is None:
            why = "file_missing"
        elif wall is None:
            why = "no_capture_time"
        elif track is None:
            why = "no_gps_and_no_track"
        elif clock_offset_s is None:
            why = "no_clock_offset"
        elif not len(times):
            why = "track_has_no_timed_points"
        else:
            matched = _match_track_point(sorted_track, times, wall + clock_offset_s)
            if matched is not None:
                found.append(matched)
                used["track"] += 1
                continue
            why = "no_track_point_within_time_limit"
        not_used.append({"photo_id": photo_id, "reason": why})

    out = {"suggestion": None, "reason": None, "spread_m": None, "accuracy_m": None, "used": used,
           "not_used": not_used, "clock_offset_s": clock_offset_s,
           "limits": {"max_time_gap_s": MAX_TIME_GAP_S, "max_spread_m": MAX_SPREAD_M}}
    if not found:
        out["reason"] = "no photo has a position" if photos else "no photos were given"
        return out
    # unit vectors, not degrees: correct across longitude 180 and at the poles
    lat, lon = np.radians([[p.latitude_deg, p.longitude_deg] for p in found]).T
    v = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    if len(found) > 1:  # spread = the two positions furthest apart
        chord = max(float(np.linalg.norm(v - a, axis=1).max()) for a in v)
        spread = 2 * _EARTH_RADIUS_M * float(np.arcsin(min(chord / 2, 1.0)))
        out["spread_m"] = round(spread, 1)
        if spread > MAX_SPREAD_M:
            out["reason"] = "these photos are not in one place"
            return out
    x, y, z = v.mean(axis=0)
    out["suggestion"] = {"lat": float(np.degrees(np.arctan2(z, np.hypot(x, y)))),
                         "lon": float(np.degrees(np.arctan2(y, x))),
                         "source": "gnss" if used["track"] else "exif_gps"}
    out["accuracy_m"] = found[0].accuracy_m if len(found) == 1 else None
    return out
