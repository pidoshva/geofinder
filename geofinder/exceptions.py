"""Domain exception hierarchy for GeoFinder."""

from __future__ import annotations


class GeoFinderError(Exception):
    """Base exception for all GeoFinder errors."""

    exit_code: int = 1


class ConfigurationError(GeoFinderError):
    """Raised when CLI arguments, environment variables, or config files are invalid."""

    exit_code: int = 2

    def __init__(self, errors: list[str] | str) -> None:
        if isinstance(errors, str):
            self.errors = [errors]
        else:
            self.errors = list(errors)
        message = "Configuration validation failed:\n" + "\n".join(
            f"  - {err}" for err in self.errors
        )
        super().__init__(message)


class CameraError(GeoFinderError):
    """Raised on camera acquisition, open, or read failure."""

    exit_code: int = 3


class CameraNotFoundError(CameraError):
    """Raised when no usable camera device can be discovered."""


class FrameValidationError(GeoFinderError):
    """Raised when a captured frame fails quality/integrity validation."""


class BackendError(GeoFinderError):
    """Raised when a geolocation backend encounters a failure."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class CircuitOpenError(BackendError):
    """Raised when a backend's circuit breaker is open due to repeated failures."""

    def __init__(self, backend_name: str, retry_after_sec: float) -> None:
        super().__init__(
            f"Circuit breaker OPEN for backend '{backend_name}' "
            f"(retry in {retry_after_sec:.1f}s)",
            retryable=False,
        )
        self.backend_name = backend_name
        self.retry_after_sec = retry_after_sec


class StorageError(GeoFinderError):
    """Raised when persisting session outputs or logs fails."""

    exit_code: int = 4
