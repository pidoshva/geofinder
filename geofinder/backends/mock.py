"""Deterministic offline mock backend for dry-runs and automated verification."""

from __future__ import annotations

from ..scene import CapturedFrame
from .base import Coordinates, GeoBackend, GeoPrediction


class MockGeoBackend(GeoBackend):
    def __init__(self, name: str = "mock") -> None:
        self.name = name

    def check_credentials(self) -> tuple[bool, str]:
        return True, "Offline mock backend (no API keys required)"

    def predict(self, frame: CapturedFrame) -> GeoPrediction:
        return GeoPrediction(
            backend=self.name,
            location_name=f"[dry-run] {frame.source_label}",
            region=f"{frame.width}x{frame.height}",
            country=None,
            coordinates=Coordinates(latitude=0.0, longitude=0.0),
            confidence=0.0,
            latency_ms=0.2,
            reasoning="Dry-run mock prediction; no external API called.",
        )
