"""Strict duration parsing and CLI shorthand normalization (e.g. `geofinder --5h`)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from .exceptions import ConfigurationError

_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)", re.IGNORECASE)
_DURATION_FULL_RE = re.compile(
    r"^(?:\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)\s*)+$",
    re.IGNORECASE,
)
# Matches CLI shorthand like `--5h`, `--30m`, `--90s`, `--1d12h`, `--2h30m`
_SHORTHAND_FLAG_RE = re.compile(r"^--(\d+(?:\.\d+)?(?:ms|[smhd])(?:\d+(?:\.\d+)?(?:ms|[smhd]))*)$", re.IGNORECASE)
# Detects likely invalid shorthand attempts such as `--5x` or `--10w`
_BAD_SHORTHAND_RE = re.compile(r"^--(\d+[a-zA-Z]+)$")

_UNIT_SECONDS: dict[str, float] = {
    "ms": 0.001,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
}


def parse_duration(raw: str, *, allow_zero: bool = False, field_name: str = "duration") -> float:
    """Parse human duration strings ('5h', '2h30m', '45s', '1d') into seconds."""
    text = raw.strip()
    if not text:
        raise ConfigurationError(f"{field_name} cannot be empty.")

    # Pure numeric string defaults to seconds
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        seconds = float(text)
    else:
        if not _DURATION_FULL_RE.fullmatch(text):
            raise ConfigurationError(
                f"Invalid {field_name} '{raw}'. Use formats like '30s', '15m', '5h', '2h30m', or '1d'."
            )
        seconds = 0.0
        for value_str, unit in _DURATION_TOKEN_RE.findall(text):
            seconds += float(value_str) * _UNIT_SECONDS[unit.lower()]

    if seconds < 0 or (seconds == 0 and not allow_zero):
        raise ConfigurationError(f"{field_name} must be greater than zero (got '{raw}').")
    return seconds


def parse_until_timestamp(raw: str, *, now: datetime | None = None) -> float:
    """Parse an ISO-8601 deadline ('2026-12-12T08:00:00' or '2026-12-12 08:00') into seconds from now."""
    text = raw.strip()
    try:
        target = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid --until timestamp '{raw}'. Use ISO-8601 format like '2026-12-12T08:00:00'."
        ) from exc

    if target.tzinfo is None:
        current = now if now is not None else datetime.now()
        if current.tzinfo is not None:
            current = current.replace(tzinfo=None)
    else:
        current = now if now is not None else datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)

    delta = (target - current).total_seconds()
    if delta <= 0:
        raise ConfigurationError(
            f"--until timestamp '{raw}' is in the past relative to current time."
        )
    return delta


def format_duration(seconds: float) -> str:
    """Format seconds into a concise human-readable duration string."""
    if seconds < 1.0:
        return f"{seconds * 1000:.0f}ms"
    total = int(round(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs or not parts:
        parts.append(f"{secs}s")
    return "".join(parts)


def normalize_shorthand_args(argv: list[str]) -> list[str]:
    """Rewrite duration shorthand flags like `--5h` or `--30m` into `--duration 5h`."""
    normalized: list[str] = []
    shorthand_seen = False
    for token in argv:
        match = _SHORTHAND_FLAG_RE.fullmatch(token)
        if match:
            if shorthand_seen:
                raise ConfigurationError(
                    f"Multiple duration shorthand flags provided (duplicate: '{token}'). "
                    "Combine them like '--2h30m' or use '--duration 2h30m'."
                )
            shorthand_seen = True
            normalized.extend(["--duration", match.group(1)])
            continue

        bad = _BAD_SHORTHAND_RE.fullmatch(token)
        if bad:
            raise ConfigurationError(
                f"Invalid duration shorthand '{token}'. Valid units are ms, s, m, h, d (e.g. --5h, --30m, --2h30m)."
            )
        normalized.append(token)
    return normalized


def compute_deadline(duration_seconds: float, *, now: datetime | None = None) -> datetime:
    base = now if now is not None else datetime.now(timezone.utc)
    return base + timedelta(seconds=duration_seconds)
