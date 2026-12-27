"""EXIF/GPS decoding shared by evidence, geo and perception (moved unchanged out of ``evidence.importers``)."""

from __future__ import annotations

import io

try:  # pragma: no cover - exercised implicitly by every image test
    from PIL import Image  # type: ignore[import-not-found,unused-ignore]
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment,unused-ignore]


def _on_earth(lat: float | None, lon: float | None) -> bool:
    return lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180


def _rational_to_float(value) -> float | None:
    """EXIF rationals arrive as IFDRational or plain (num, den) tuples
    depending on the IFD."""
    if isinstance(value, tuple):
        if len(value) == 2 and value[1]:
            try:
                return float(value[0]) / float(value[1])
            except (TypeError, ZeroDivisionError):
                return None
        return None
    try:
        return float(value)
    except (TypeError, ZeroDivisionError):
        return None


def _dms_to_degrees(dms) -> float | None:
    """(deg, min, sec) rationals -> signed-free decimal degrees."""
    parts = []
    for component in dms:
        f = _rational_to_float(component)
        if f is None:
            return None
        parts.append(f)
    if len(parts) != 3:
        return None
    d, m, s = parts
    return d + m / 60.0 + s / 3600.0


def _exif_datetime_to_epoch(text: str) -> float | None:
    """EXIF 'YYYY:MM:DD HH:MM:SS' -> epoch seconds (UTC-naive: EXIF
    carries no offset; we parse the wall-clock string as-is, documented
    in the field's sensor metadata). Deterministic -- no clock reads."""
    import calendar
    import time

    text = text.strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            struct_time = time.strptime(text, fmt)
        except ValueError:
            continue
        return float(calendar.timegm(struct_time))
    return None


def _decode_photo_exif(payload: bytes) -> tuple[dict[str, object], float | None, dict[str, object]]:
    """Decode EXIF from payload bytes.

    Returns (sensor_metadata, acquired_at_epoch_or_None, gps_metadata).
    Raise-free on bad EXIF: unreadable metadata degrades to empty dicts
    (the container was validated by the builder; metadata is a bonus,
    not a gate).
    """
    sensor: dict[str, object] = {}
    acquired_at: float | None = None
    gps_meta: dict[str, object] = {}

    if Image is None:
        return sensor, acquired_at, gps_meta
    try:
        image = Image.open(io.BytesIO(payload))
        exif = image.getexif()
    except Exception:
        return sensor, acquired_at, gps_meta

    # Equirectangular / 360-degree panorama detection (Phase 2 Task 2.4)
    try:
        width, height = image.size
        if height > 0 and abs(width / height - 2.0) <= 0.02:
            sensor["is_360"] = True
            sensor["projection"] = "equirectangular"
        raw_info = getattr(image, "info", {}) or {}
        xmp = raw_info.get("xmp") or raw_info.get("XML:com.adobe.xmp")
        if isinstance(xmp, (bytes, str)):
            xmp_str = xmp.decode("utf-8", errors="ignore") if isinstance(xmp, bytes) else xmp
            if "equirectangular" in xmp_str.lower() or "usepanoramaviewer" in xmp_str.lower():
                sensor["is_360"] = True
                sensor["projection"] = "equirectangular"
    except Exception:
        pass

    if not exif:
        return sensor, acquired_at, gps_meta

    # Top-level IFD: camera identity + capture time.
    make = exif.get(0x010F)
    model = exif.get(0x0110)
    if isinstance(make, str) and make.strip():
        sensor["make"] = make.strip()
    if isinstance(model, str) and model.strip():
        sensor["model"] = model.strip()
    for date_tag in (0x0132,):  # DateTime
        raw = exif.get(date_tag)
        if isinstance(raw, str):
            acquired_at = _exif_datetime_to_epoch(raw)
            if acquired_at is not None:
                break

    # Exif sub-IFD: original capture time + exposure identity.
    try:
        sub = exif.get_ifd(0x8769)
    except Exception:
        sub = {}
    exposure_time = _rational_to_float(sub.get(0x829A))
    if exposure_time is not None:
        sensor["exposure_time_s"] = exposure_time
    f_number = _rational_to_float(sub.get(0x829D))
    if f_number is not None:
        sensor["f_number"] = f_number
    iso = sub.get(0x8827)
    if isinstance(iso, int) and iso > 0:
        sensor["iso"] = iso
    focal = _rational_to_float(sub.get(0x920A))
    if focal is not None and focal > 0:
        sensor["focal_length_mm"] = focal
    if acquired_at is None:
        for date_tag in (0x9003, 0x9004):  # DateTimeOriginal, DateTimeDigitized
            raw = sub.get(date_tag)
            if isinstance(raw, str):
                acquired_at = _exif_datetime_to_epoch(raw)
                if acquired_at is not None:
                    break

    # GPS IFD: where on earth.
    try:
        gps = exif.get_ifd(0x8825)
    except Exception:
        gps = {}
    lat_ref = gps.get(1)
    lat_dms = gps.get(2)
    lon_ref = gps.get(3)
    lon_dms = gps.get(4)
    if lat_ref in ("N", "S") and lat_dms is not None and lon_ref in ("E", "W") and lon_dms is not None:
        lat = _dms_to_degrees(lat_dms)
        lon = _dms_to_degrees(lon_dms)
        if lat is not None and lon is not None:
            if lat_ref == "S":
                lat = -lat
            if lon_ref == "W":
                lon = -lon
            gps_meta["latitude_deg"] = lat
            gps_meta["longitude_deg"] = lon
            altitude = _rational_to_float(gps.get(6))
            if altitude is not None:
                alt_ref = gps.get(5)
                if alt_ref == 1:
                    altitude = -altitude
                gps_meta["altitude_m"] = altitude
            gps_time = gps.get(7)
            if gps_time is not None:
                gps_meta["gps_timestamp_raw"] = repr(gps_time)
    if gps_meta:
        gps_meta["gps_datum_note"] = "parsed from EXIF GPS IFD; WGS84 assumed, not verified"

    return sensor, acquired_at, gps_meta
