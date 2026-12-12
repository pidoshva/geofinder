"""Immutable, strictly validated configuration objects for GeoFinder."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from .exceptions import ConfigurationError

LogLevelName = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
AnalysisMode = Literal["standard", "deep"]
VALID_BACKENDS = {"vision", "gemini", "gemini-no-search", "mock"}
VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR"}
VALID_ANALYSIS_MODES = {"standard", "deep"}


def default_app_data_dir() -> Path:
    """Return an OS-appropriate default directory for GeoFinder sessions and logs."""
    system = platform.system()
    if system == "Windows":
        base = os.getenv("LOCALAPPDATA") or os.getenv("APPDATA")
        if base:
            return Path(base) / "geofinder"
    elif system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "geofinder"
    else:
        xdg = os.getenv("XDG_DATA_HOME")
        if xdg:
            return Path(xdg) / "geofinder"
        return Path.home() / ".local" / "share" / "geofinder"
    return Path.home() / ".geofinder"


@dataclass(frozen=True)
class CameraConfig:
    source: str = "auto"  # "auto", integer index ("0"), RTSP/URL, video file, or image dir
    max_probe_index: int = 8
    width: Optional[int] = None
    height: Optional[int] = None
    warmup_frames: int = 3
    reconnect_attempts: int = 5
    reconnect_base_delay_sec: float = 1.0
    min_frame_width: int = 64
    min_frame_height: int = 64
    min_mean_brightness: float = 4.0  # Rejects pitch-black / lens-covered frames
    min_scene_change: float = 0.0  # 0.0 disables dedup; e.g. 0.03 = 3% pixel diff required

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.source or not self.source.strip():
            errors.append("camera.source cannot be empty.")
        if self.max_probe_index < 0 or self.max_probe_index > 64:
            errors.append("camera.max_probe_index must be between 0 and 64.")
        if self.width is not None and self.width <= 0:
            errors.append("camera.width must be positive.")
        if self.height is not None and self.height <= 0:
            errors.append("camera.height must be positive.")
        if self.warmup_frames < 0 or self.warmup_frames > 30:
            errors.append("camera.warmup_frames must be between 0 and 30.")
        if self.reconnect_attempts < 0 or self.reconnect_attempts > 100:
            errors.append("camera.reconnect_attempts must be between 0 and 100.")
        if self.reconnect_base_delay_sec <= 0:
            errors.append("camera.reconnect_base_delay_sec must be > 0.")
        if self.min_frame_width < 16 or self.min_frame_height < 16:
            errors.append("camera.min_frame_width and min_frame_height must be >= 16.")
        if not (0.0 <= self.min_mean_brightness <= 255.0):
            errors.append("camera.min_mean_brightness must be between 0 and 255.")
        if not (0.0 <= self.min_scene_change <= 1.0):
            errors.append("camera.min_scene_change must be between 0.0 and 1.0.")
        return errors


@dataclass(frozen=True)
class ScheduleConfig:
    duration_sec: Optional[float] = None  # None means run indefinitely until stopped
    interval_sec: float = 30.0
    max_captures: Optional[int] = None
    heartbeat_sec: float = 60.0

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.duration_sec is not None and self.duration_sec <= 0:
            errors.append("schedule.duration_sec must be > 0 when set.")
        if self.interval_sec <= 0:
            errors.append("schedule.interval_sec must be > 0.")
        if self.max_captures is not None and self.max_captures <= 0:
            errors.append("schedule.max_captures must be > 0 when set.")
        if self.heartbeat_sec <= 0:
            errors.append("schedule.heartbeat_sec must be > 0.")
        return errors


@dataclass(frozen=True)
class BackendConfig:
    backends: tuple[str, ...] = ("vision", "gemini")
    gemini_model: str = "gemini-2.5-flash"
    analysis_mode: AnalysisMode = "deep"
    use_google_maps: bool = True
    location_hint: Optional[tuple[float, float]] = None  # Optional (lat, lon) retrieval bias
    thinking_budget: Optional[int] = None  # Optional Gemini thinking token budget
    vision_max_results: int = 5
    timeout_sec: float = 45.0
    max_retries: int = 2
    retry_base_delay_sec: float = 1.0
    circuit_failure_threshold: int = 5
    circuit_recovery_sec: float = 60.0
    parallel: bool = True
    dry_run: bool = False

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.backends:
            errors.append("At least one backend must be selected.")
        for b in self.backends:
            if b not in VALID_BACKENDS:
                errors.append(
                    f"Unknown backend '{b}'. Valid backends: {', '.join(sorted(VALID_BACKENDS))}."
                )
        if not self.gemini_model.strip():
            errors.append("backend.gemini_model cannot be empty.")
        if self.analysis_mode not in VALID_ANALYSIS_MODES:
            errors.append(
                f"Invalid backend.analysis_mode '{self.analysis_mode}'. Valid: standard, deep."
            )
        if self.location_hint is not None:
            lat, lon = self.location_hint
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                errors.append("backend.location_hint must have latitude in [-90, 90] and longitude in [-180, 180].")
        if self.thinking_budget is not None and (self.thinking_budget < 0 or self.thinking_budget > 24576):
            errors.append("backend.thinking_budget must be between 0 and 24576.")
        if self.vision_max_results < 1 or self.vision_max_results > 50:
            errors.append("backend.vision_max_results must be between 1 and 50.")
        if self.timeout_sec <= 0:
            errors.append("backend.timeout_sec must be > 0.")
        if self.max_retries < 0 or self.max_retries > 10:
            errors.append("backend.max_retries must be between 0 and 10.")
        if self.retry_base_delay_sec <= 0:
            errors.append("backend.retry_base_delay_sec must be > 0.")
        if self.circuit_failure_threshold < 1:
            errors.append("backend.circuit_failure_threshold must be >= 1.")
        if self.circuit_recovery_sec <= 0:
            errors.append("backend.circuit_recovery_sec must be > 0.")
        return errors


@dataclass(frozen=True)
class StorageConfig:
    output_dir: Path = field(default_factory=lambda: Path.cwd() / "geofinder_sessions")
    save_frames: bool = False
    max_saved_frames: int = 500
    strip_exif: bool = True
    include_raw_responses: bool = False
    min_free_disk_mb: int = 50

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.max_saved_frames < 1:
            errors.append("storage.max_saved_frames must be >= 1.")
        if self.min_free_disk_mb < 0:
            errors.append("storage.min_free_disk_mb must be >= 0.")
        return errors


@dataclass(frozen=True)
class LoggingConfig:
    level: LogLevelName = "INFO"
    file_level: LogLevelName = "DEBUG"
    max_log_bytes: int = 5 * 1024 * 1024  # 5 MiB per file
    backup_count: int = 5
    json_logs: bool = True
    color_console: bool = True

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.level not in VALID_LOG_LEVELS:
            errors.append(f"Invalid console log level '{self.level}'.")
        if self.file_level not in VALID_LOG_LEVELS:
            errors.append(f"Invalid file log level '{self.file_level}'.")
        if self.max_log_bytes < 1024:
            errors.append("logging.max_log_bytes must be >= 1024.")
        if self.backup_count < 0 or self.backup_count > 50:
            errors.append("logging.backup_count must be between 0 and 50.")
        return errors


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> None:
        """Validate the entire configuration tree and raise ConfigurationError with all issues."""
        errors: list[str] = []
        errors.extend(self.camera.validate())
        errors.extend(self.schedule.validate())
        errors.extend(self.backend.validate())
        errors.extend(self.storage.validate())
        errors.extend(self.logging.validate())
        if errors:
            raise ConfigurationError(errors)
