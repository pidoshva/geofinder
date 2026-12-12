"""Frame validation, EXIF stripping, and lightweight scene-change detection."""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

from .exceptions import FrameValidationError

logger = logging.getLogger("geofinder.scene")


@dataclass(frozen=True)
class CapturedFrame:
    frame_id: str
    captured_at: str
    image_bytes: bytes
    mime_type: str
    width: int
    height: int
    source_label: str
    mean_brightness: float
    sha256: str


class FrameValidator:
    """Validates frame integrity, dimensions, brightness, and optionally strips EXIF metadata."""

    def __init__(
        self,
        *,
        min_width: int = 64,
        min_height: int = 64,
        min_mean_brightness: float = 4.0,
        strip_exif: bool = True,
    ) -> None:
        self.min_width = min_width
        self.min_height = min_height
        self.min_mean_brightness = min_mean_brightness
        self.strip_exif = strip_exif

    def validate_and_normalize(
        self,
        raw_bytes: bytes,
        *,
        frame_id: str,
        source_label: str,
        captured_at: Optional[str] = None,
    ) -> CapturedFrame:
        if not raw_bytes:
            raise FrameValidationError("Captured frame is empty (0 bytes).")

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                orig_fmt = (img.format or "JPEG").upper()
                img = ImageOps.exif_transpose(img)
                img.load()
                width, height = img.size

                if width < self.min_width or height < self.min_height:
                    raise FrameValidationError(
                        f"Frame resolution {width}x{height} is below minimum "
                        f"{self.min_width}x{self.min_height}."
                    )

                gray = img.convert("L")
                mean_brightness = float(ImageStat.Stat(gray).mean[0])
                if mean_brightness < self.min_mean_brightness:
                    raise FrameValidationError(
                        f"Frame is too dark (mean brightness {mean_brightness:.1f} < "
                        f"{self.min_mean_brightness:.1f}); camera lens may be covered or warming up."
                    )

                fmt = orig_fmt if orig_fmt in {"JPEG", "PNG", "WEBP"} else "JPEG"
                if self.strip_exif:
                    out_img = img.convert("RGB") if fmt == "JPEG" and img.mode not in ("RGB", "L") else img
                    buf = io.BytesIO()
                    save_kwargs = {"quality": 90} if fmt == "JPEG" else {}
                    out_img.save(buf, format=fmt, **save_kwargs)
                    final_bytes = buf.getvalue()
                else:
                    final_bytes = raw_bytes

                mime_type = f"image/{fmt.lower()}"
        except FrameValidationError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise FrameValidationError(f"Corrupt or unreadable image data: {exc}") from exc

        ts = captured_at or datetime.now(timezone.utc).isoformat()
        digest = hashlib.sha256(final_bytes).hexdigest()
        return CapturedFrame(
            frame_id=frame_id,
            captured_at=ts,
            image_bytes=final_bytes,
            mime_type=mime_type,
            width=width,
            height=height,
            source_label=source_label,
            mean_brightness=round(mean_brightness, 2),
            sha256=digest,
        )


class SceneChangeDetector:
    """Detects visual change between consecutive frames using 32x32 grayscale MAD."""

    def __init__(self, threshold: float = 0.0) -> None:
        self.threshold = threshold
        self._last_signature: Optional[bytes] = None

    @staticmethod
    def _compute_signature(image_bytes: bytes) -> bytes:
        with Image.open(io.BytesIO(image_bytes)) as img:
            small = img.convert("L").resize((32, 32))
            return small.tobytes()

    def should_process(self, frame: CapturedFrame) -> tuple[bool, float]:
        """Return (should_process, normalized_diff_0_to_1)."""
        sig = self._compute_signature(frame.image_bytes)
        if self._last_signature is None:
            self._last_signature = sig
            return True, 1.0

        total_diff = sum(abs(a - b) for a, b in zip(sig, self._last_signature))
        normalized_diff = total_diff / (len(sig) * 255.0)

        if self.threshold <= 0.0 or normalized_diff >= self.threshold:
            self._last_signature = sig
            return True, round(normalized_diff, 4)

        logger.debug(
            "Frame %s skipped by scene-change filter (diff=%.4f < threshold=%.4f)",
            frame.frame_id,
            normalized_diff,
            self.threshold,
        )
        return False, round(normalized_diff, 4)

    def reset(self) -> None:
        self._last_signature = None
