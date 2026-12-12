"""Geolocation backend abstractions, models, and registry."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from ..scene import CapturedFrame


@dataclass(frozen=True)
class Coordinates:
    latitude: float
    longitude: float

    @property
    def maps_url(self) -> str:
        return f"https://www.google.com/maps?q={self.latitude:.6f},{self.longitude:.6f}"


@dataclass(frozen=True)
class SearchSource:
    title: str
    url: str
    kind: str = "web"  # "web" or "maps"
    place_id: Optional[str] = None


@dataclass
class GeoPrediction:
    backend: str
    location_name: Optional[str] = None
    region: Optional[str] = None
    country: Optional[str] = None
    coordinates: Optional[Coordinates] = None
    confidence: Optional[float] = None
    latency_ms: float = 0.0
    attempts: int = 1
    privacy_scope: str = "public_place"  # "public_place" or "broad_region_only"
    visual_cues: list[str] = field(default_factory=list)
    clue_breakdown: dict[str, list[str]] = field(default_factory=dict)
    search_queries: list[str] = field(default_factory=list)
    maps_places: list[str] = field(default_factory=list)
    sources: list[SearchSource] = field(default_factory=list)
    web_entities: list[dict[str, Any]] = field(default_factory=list)
    best_guess_labels: list[str] = field(default_factory=list)
    reasoning: Optional[str] = None
    error: Optional[str] = None
    raw_response: Optional[dict[str, Any]] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def display_location(self) -> str:
        if self.error:
            return f"ERROR: {self.error}"
        parts = [p for p in [self.location_name, self.region, self.country] if p]
        if parts:
            deduped: list[str] = []
            for p in parts:
                if not any(p.lower() in existing.lower() for existing in deduped):
                    deduped.append(p)
            return ", ".join(deduped)
        if self.best_guess_labels:
            return f"(web guess) {self.best_guess_labels[0]}"
        return "(no location identified)"

    def to_dict(self, *, include_raw: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if self.coordinates is not None:
            data["maps_url"] = self.coordinates.maps_url
        if not include_raw:
            data.pop("raw_response", None)
        return data


class GeoBackend(ABC):
    """Strategy interface for all geolocation providers."""

    name: str

    @abstractmethod
    def predict(self, frame: CapturedFrame) -> GeoPrediction:
        """Analyze a validated CapturedFrame and return a GeoPrediction."""
        ...

    @abstractmethod
    def check_credentials(self) -> tuple[bool, str]:
        """Return (is_ready, human_readable_status) without issuing a billed request."""
        ...


class BackendRegistry:
    """Factory registry for pluggable geolocation backends."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., GeoBackend]] = {}

    def register(self, key: str, factory: Callable[..., GeoBackend]) -> None:
        self._factories[key.lower()] = factory

    def create(self, key: str, **kwargs: Any) -> GeoBackend:
        k = key.lower()
        if k not in self._factories:
            raise ValueError(
                f"Unknown backend '{key}'. Registered backends: {', '.join(sorted(self._factories))}."
            )
        return self._factories[k](**kwargs)

    @property
    def keys(self) -> list[str]:
        return sorted(self._factories.keys())


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """Extract the first valid JSON object from raw model text or fenced code blocks."""
    if not text:
        return None

    for candidate in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)

    return None
