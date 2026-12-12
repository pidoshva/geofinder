"""Default backend registry and factory helpers."""

from __future__ import annotations

from ..config import BackendConfig
from .base import BackendRegistry, Coordinates, GeoBackend, GeoPrediction, SearchSource
from .gemini import GeminiGeoBackend
from .mock import MockGeoBackend
from .retry import CircuitBreaker, CircuitState, ResilientBackend
from .vision import CloudVisionBackend


def create_default_registry() -> BackendRegistry:
    registry = BackendRegistry()
    registry.register(
        "vision",
        lambda cfg: CloudVisionBackend(
            max_results=cfg.vision_max_results,
            timeout_sec=cfg.timeout_sec,
        ),
    )
    registry.register(
        "gemini",
        lambda cfg: GeminiGeoBackend(
            model=cfg.gemini_model,
            analysis_mode=cfg.analysis_mode,
            use_search=True,
            use_maps=cfg.use_google_maps,
            location_hint=cfg.location_hint,
            thinking_budget=cfg.thinking_budget,
            timeout_sec=cfg.timeout_sec,
        ),
    )
    registry.register(
        "gemini-no-search",
        lambda cfg: GeminiGeoBackend(
            model=cfg.gemini_model,
            analysis_mode=cfg.analysis_mode,
            use_search=False,
            use_maps=False,
            thinking_budget=cfg.thinking_budget,
            timeout_sec=cfg.timeout_sec,
        ),
    )
    registry.register("mock", lambda cfg: MockGeoBackend(name="mock"))
    return registry


def build_backends(config: BackendConfig, registry: BackendRegistry | None = None) -> list[GeoBackend]:
    reg = registry or create_default_registry()
    instances: list[GeoBackend] = []
    for key in config.backends:
        if config.dry_run:
            label = {
                "vision": "cloud_vision",
                "gemini": "gemini_search",
                "gemini-no-search": "gemini_no_search",
                "mock": "mock",
            }.get(key, key)
            inner: GeoBackend = MockGeoBackend(name=label)
        else:
            inner = reg.create(key, cfg=config)
        instances.append(
            ResilientBackend(
                inner,
                max_retries=config.max_retries,
                base_delay_sec=config.retry_base_delay_sec,
                circuit_failure_threshold=config.circuit_failure_threshold,
                circuit_recovery_sec=config.circuit_recovery_sec,
            )
        )
    return instances


__all__ = [
    "BackendRegistry",
    "CircuitBreaker",
    "CircuitState",
    "CloudVisionBackend",
    "Coordinates",
    "GeminiGeoBackend",
    "GeoBackend",
    "GeoPrediction",
    "MockGeoBackend",
    "ResilientBackend",
    "SearchSource",
    "build_backends",
    "create_default_registry",
]
