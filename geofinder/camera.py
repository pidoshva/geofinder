"""OS-agnostic camera discovery and pluggable FrameSource abstractions."""

from __future__ import annotations

import io
import logging
import os
import platform
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw

from .config import CameraConfig
from .exceptions import CameraError, CameraNotFoundError
from .scene import CapturedFrame, FrameValidator

logger = logging.getLogger("geofinder.camera")

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class CameraDeviceInfo:
    index: int
    backend_name: str
    width: int
    height: int
    fps: float
    readable: bool


def _import_cv2() -> Any:
    # Quiet verbose OpenCV backend probing noise before importing
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise CameraError(
            "OpenCV ('opencv-python') is not installed. Install it with:\n"
            "  pip install opencv-python\n"
            "Or run against a folder/mock source via '--camera ./images' or '--camera mock'."
        ) from exc
    if hasattr(cv2, "setLogLevel"):
        try:
            cv2.setLogLevel(0)
        except Exception:
            pass
    return cv2


def _preferred_cv2_backends(cv2: Any) -> list[tuple[str, int]]:
    """Return OS-appropriate OpenCV capture backends in priority order."""
    system = platform.system()
    candidates: list[tuple[str, str]] = []
    if system == "Darwin":
        candidates = [("AVFOUNDATION", "CAP_AVFOUNDATION"), ("ANY", "CAP_ANY")]
    elif system == "Windows":
        candidates = [("DSHOW", "CAP_DSHOW"), ("MSMF", "CAP_MSMF"), ("ANY", "CAP_ANY")]
    elif system == "Linux":
        candidates = [("V4L2", "CAP_V4L2"), ("ANY", "CAP_ANY")]
    else:
        candidates = [("ANY", "CAP_ANY")]

    resolved: list[tuple[str, int]] = []
    seen_ids: set[int] = set()
    for label, attr in candidates:
        backend_id = getattr(cv2, attr, None)
        if isinstance(backend_id, int) and backend_id not in seen_ids:
            seen_ids.add(backend_id)
            resolved.append((label, backend_id))
    return resolved


class CameraDiscovery:
    """Cross-platform camera scanner that probes indices cleanly without crashing."""

    @staticmethod
    def list_cameras(max_probe_index: int = 8) -> list[CameraDeviceInfo]:
        cv2 = _import_cv2()
        backends = _preferred_cv2_backends(cv2)
        discovered: list[CameraDeviceInfo] = []

        logger.debug(
            "Probing camera indices 0..%d on %s using backends %s",
            max_probe_index,
            platform.system(),
            [b[0] for b in backends],
        )

        for idx in range(max_probe_index + 1):
            found_for_idx = False
            for backend_name, backend_id in backends:
                cap = None
                try:
                    cap = cv2.VideoCapture(idx, backend_id)
                    if not cap or not cap.isOpened():
                        continue
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    height, width = int(frame.shape[0]), int(frame.shape[1])
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    info = CameraDeviceInfo(
                        index=idx,
                        backend_name=backend_name,
                        width=width,
                        height=height,
                        fps=round(fps, 1),
                        readable=True,
                    )
                    discovered.append(info)
                    logger.debug("Discovered camera index %d via %s (%dx%d)", idx, backend_name, width, height)
                    found_for_idx = True
                    break
                except Exception as exc:
                    logger.debug("Probe failed for index %d (%s): %s", idx, backend_name, exc)
                finally:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
            if found_for_idx:
                continue

        return discovered


class FrameSource(ABC):
    """Abstract frame producer supporting cameras, RTSP streams, folders, and synthetic mocks."""

    @abstractmethod
    def open(self) -> None:
        ...

    @abstractmethod
    def close(self) -> None:
        ...

    @abstractmethod
    def capture(self, frame_id: str) -> CapturedFrame:
        ...

    @abstractmethod
    def describe(self) -> str:
        ...

    def __enter__(self) -> "FrameSource":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class OpenCVCameraSource(FrameSource):
    """Resilient OpenCV capture source with OS-aware backend selection and auto-reconnect."""

    def __init__(
        self,
        *,
        source: int | str,
        config: CameraConfig,
        validator: FrameValidator,
    ) -> None:
        self._requested_source = source
        self._config = config
        self._validator = validator
        self._cap: Any = None
        self._cv2: Any = None
        self._active_backend_name: str = "UNKNOWN"
        self._resolved_source: int | str = source

    def _open_capture(self) -> None:
        cv2 = _import_cv2()
        self._cv2 = cv2

        target = self._requested_source
        if target == "auto":
            cameras = CameraDiscovery.list_cameras(max_probe_index=self._config.max_probe_index)
            if not cameras:
                raise CameraNotFoundError(
                    f"No usable camera found across indices 0..{self._config.max_probe_index} on "
                    f"{platform.system()}. Check camera connection and OS camera permissions."
                )
            chosen = cameras[0]
            target = chosen.index
            logger.info(
                "Auto-selected camera index %d (%s, %dx%d)",
                chosen.index,
                chosen.backend_name,
                chosen.width,
                chosen.height,
            )

        self._resolved_source = target
        cap = None
        if isinstance(target, int):
            for backend_name, backend_id in _preferred_cv2_backends(cv2):
                candidate = cv2.VideoCapture(target, backend_id)
                if candidate and candidate.isOpened():
                    cap = candidate
                    self._active_backend_name = backend_name
                    break
                if candidate is not None:
                    candidate.release()
        else:
            candidate = cv2.VideoCapture(str(target))
            if candidate and candidate.isOpened():
                cap = candidate
                self._active_backend_name = "STREAM/FILE"

        if cap is None or not cap.isOpened():
            raise CameraNotFoundError(
                f"Failed to open camera source '{target}' on {platform.system()}."
            )

        if self._config.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
        if self._config.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)

        # Discard initial warmup frames so auto-exposure stabilizes
        for _ in range(self._config.warmup_frames):
            cap.read()

        self._cap = cap
        logger.info("Opened camera source '%s' via %s", target, self._active_backend_name)

    def open(self) -> None:
        self._open_capture()

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:
                logger.warning("Error releasing camera handle: %s", exc)
            finally:
                self._cap = None

    def _reconnect(self) -> None:
        self.close()
        attempts = max(1, self._config.reconnect_attempts)
        for attempt in range(1, attempts + 1):
            delay = min(30.0, self._config.reconnect_base_delay_sec * (2 ** (attempt - 1)))
            logger.warning(
                "Camera read failed; attempting reconnect %d/%d in %.1fs...",
                attempt,
                attempts,
                delay,
            )
            time.sleep(delay)
            try:
                self._open_capture()
                logger.info("Camera reconnected successfully on attempt %d.", attempt)
                return
            except CameraError as exc:
                logger.warning("Reconnect attempt %d failed: %s", attempt, exc)
        raise CameraError(
            f"Camera source '{self._resolved_source}' disconnected and could not recover after {attempts} attempts."
        )

    def capture(self, frame_id: str) -> CapturedFrame:
        if self._cap is None:
            self.open()

        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._reconnect()
            ok, frame = self._cap.read()
            if not ok or frame is None:
                raise CameraError(f"Failed to read frame from camera '{self._resolved_source}'.")

        encoded_ok, buf = self._cv2.imencode(".jpg", frame, [int(self._cv2.IMWRITE_JPEG_QUALITY), 90])
        if not encoded_ok:
            raise CameraError("OpenCV failed to encode captured frame as JPEG.")

        return self._validator.validate_and_normalize(
            buf.tobytes(),
            frame_id=frame_id,
            source_label=self.describe(),
        )

    def describe(self) -> str:
        return f"camera:{self._resolved_source}({self._active_backend_name})"


class DirectoryFrameSource(FrameSource):
    """Replays image files from a single file or directory (useful for headless testing/benchmarks)."""

    def __init__(self, path: Path, validator: FrameValidator, *, loop: bool = True) -> None:
        self._path = path
        self._validator = validator
        self._loop = loop
        self._files: list[Path] = []
        self._cursor: int = 0

    def open(self) -> None:
        if self._path.is_file():
            if self._path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                raise CameraError(f"Unsupported image file extension: '{self._path.suffix}'.")
            self._files = [self._path]
        elif self._path.is_dir():
            self._files = sorted(
                p for p in self._path.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )
            if not self._files:
                raise CameraNotFoundError(f"No supported images found in directory: {self._path}")
        else:
            raise CameraNotFoundError(f"Image source path does not exist: {self._path}")
        self._cursor = 0
        logger.info("Opened file/directory frame source: %s (%d image(s))", self._path, len(self._files))

    def close(self) -> None:
        pass

    def capture(self, frame_id: str) -> CapturedFrame:
        if not self._files:
            self.open()
        if self._cursor >= len(self._files):
            if not self._loop:
                raise StopIteration("All images in directory source have been processed.")
            self._cursor = 0
        img_path = self._files[self._cursor]
        self._cursor += 1
        return self._validator.validate_and_normalize(
            img_path.read_bytes(),
            frame_id=frame_id,
            source_label=f"file:{img_path.name}",
        )

    def describe(self) -> str:
        return f"path:{self._path}"


class SyntheticFrameSource(FrameSource):
    """Generates clean synthetic test images in memory for dry-runs and automated tests."""

    def __init__(self, validator: FrameValidator, *, vary_frames: bool = True) -> None:
        self._validator = validator
        self._vary_frames = vary_frames
        self._counter = 0

    def open(self) -> None:
        logger.info("Opened synthetic mock frame source (no physical camera required).")

    def close(self) -> None:
        pass

    def capture(self, frame_id: str) -> CapturedFrame:
        self._counter += 1
        base = (80 + (self._counter * 29) % 140) if self._vary_frames else 120
        img = Image.new("RGB", (320, 240), color=(base, (base + 40) % 255, (base + 90) % 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 40, 280, 200], outline=(255, 255, 255), width=3)
        draw.text((60, 105), f"GEOFINDER {frame_id}", fill=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return self._validator.validate_and_normalize(
            buf.getvalue(),
            frame_id=frame_id,
            source_label=f"mock:frame_{self._counter}",
            captured_at=datetime.now(timezone.utc).isoformat(),
        )

    def describe(self) -> str:
        return "mock:synthetic"


def create_frame_source(
    config: CameraConfig,
    validator: FrameValidator,
    *,
    dry_run: bool = False,
) -> FrameSource:
    """Factory creating the appropriate FrameSource from CameraConfig."""
    raw = config.source.strip()
    if raw.lower() == "mock":
        return SyntheticFrameSource(validator=validator)

    if raw.lower() == "auto":
        if dry_run:
            # Prefer a real camera only if OpenCV is installed and finds one; otherwise fall back cleanly
            try:
                cameras = CameraDiscovery.list_cameras(max_probe_index=config.max_probe_index)
                if cameras:
                    return OpenCVCameraSource(source=cameras[0].index, config=config, validator=validator)
            except CameraError:
                pass
            logger.info("Dry-run mode with no physical camera detected; using synthetic mock frame source.")
            return SyntheticFrameSource(validator=validator)
        return OpenCVCameraSource(source="auto", config=config, validator=validator)

    if raw.isdigit():
        return OpenCVCameraSource(source=int(raw), config=config, validator=validator)

    path = Path(raw)
    if path.exists():
        if path.is_dir() or path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            return DirectoryFrameSource(path=path, validator=validator)
        # Existing video file (mp4, mov, avi, etc.)
        return OpenCVCameraSource(source=str(path), config=config, validator=validator)

    if raw.startswith(("rtsp://", "http://", "https://")):
        return OpenCVCameraSource(source=raw, config=config, validator=validator)

    raise CameraNotFoundError(
        f"Camera source '{raw}' is not a valid index, URL, 'auto', 'mock', or existing path."
    )
