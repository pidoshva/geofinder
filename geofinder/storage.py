"""Crash-safe session storage with atomic writes, JSONL append logs, and frame retention."""

from __future__ import annotations

import csv
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from . import __version__
from .config import AppConfig
from .exceptions import StorageError
from .scene import CapturedFrame

logger = logging.getLogger("geofinder.storage")


def atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically using a temporary file in the same directory + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise StorageError(f"Atomic write failed for '{path}': {exc}") from exc


def check_disk_space(path: Path, min_free_mb: int) -> tuple[bool, float]:
    """Return (is_sufficient, free_mb) for the filesystem containing `path`."""
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_mb = usage.free / (1024.0 * 1024.0)
    return free_mb >= float(min_free_mb), round(free_mb, 1)


def check_writable_dir(path: Path) -> tuple[bool, str]:
    """Verify directory can be created and written to cleanly."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".geofinder_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True, f"Writable ({path})"
    except Exception as exc:
        return False, f"Not writable ({path}): {exc}"


class SessionStore:
    """Thread-safe repository persisting session metadata, JSONL events, snapshots, and summaries."""

    CSV_FIELDS = [
        "frame_id",
        "captured_at",
        "source_label",
        "skipped",
        "skip_reason",
        "scene_diff",
        "backend",
        "location_name",
        "region",
        "country",
        "latitude",
        "longitude",
        "maps_url",
        "confidence",
        "latency_ms",
        "attempts",
        "search_queries",
        "maps_places",
        "error",
    ]

    def __init__(self, session_id: str, config: AppConfig) -> None:
        self.session_id = session_id
        self.config = config
        self.session_dir = config.storage.output_dir / session_id
        self.logs_dir = self.session_dir / "logs"
        self.frames_dir = self.session_dir / "frames"
        self.events_path = self.session_dir / "events.jsonl"
        self.csv_path = self.session_dir / "results.csv"
        self.meta_path = self.session_dir / "session_meta.json"
        self.summary_path = self.session_dir / "summary.json"
        self._lock = threading.Lock()
        self._saved_frames: list[Path] = []

    def initialize(self) -> None:
        ok, msg = check_writable_dir(self.config.storage.output_dir)
        if not ok:
            raise StorageError(msg)

        disk_ok, free_mb = check_disk_space(
            self.config.storage.output_dir,
            self.config.storage.min_free_disk_mb,
        )
        if not disk_ok:
            raise StorageError(
                f"Insufficient disk space at '{self.config.storage.output_dir}': "
                f"{free_mb:.1f} MiB free < required {self.config.storage.min_free_disk_mb} MiB."
            )

        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        if self.config.storage.save_frames:
            self.frames_dir.mkdir(parents=True, exist_ok=True)

        # Initialize CSV header once
        with self.csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.CSV_FIELDS)
            writer.writeheader()

    def write_metadata(self, *, started_at: str, ended_at: Optional[str] = None, stop_reason: Optional[str] = None) -> None:
        payload = {
            "app": "geofinder",
            "version": __version__,
            "session_id": self.session_id,
            "started_at": started_at,
            "ended_at": ended_at,
            "stop_reason": stop_reason,
            "environment": {
                "os": platform.system(),
                "os_release": platform.release(),
                "machine": platform.machine(),
                "python": sys.version.split()[0],
            },
            "config": _serialize_config(self.config),
        }
        with self._lock:
            atomic_write_text(self.meta_path, json.dumps(payload, indent=2))

    def save_frame(self, frame: CapturedFrame) -> Optional[Path]:
        if not self.config.storage.save_frames:
            return None

        ext = {"image/png": ".png", "image/webp": ".webp"}.get(frame.mime_type, ".jpg")
        dest = self.frames_dir / f"{frame.frame_id}{ext}"
        with self._lock:
            dest.write_bytes(frame.image_bytes)
            self._saved_frames.append(dest)
            # Prune oldest snapshots to bound disk consumption on long unattended runs
            while len(self._saved_frames) > self.config.storage.max_saved_frames:
                oldest = self._saved_frames.pop(0)
                try:
                    oldest.unlink(missing_ok=True)
                    logger.debug("Pruned old frame snapshot %s (retention limit %d)", oldest.name, self.config.storage.max_saved_frames)
                except Exception as exc:
                    logger.warning("Failed to prune old frame %s: %s", oldest, exc)
        return dest

    def append_record(self, record_dict: dict[str, Any]) -> None:
        """Append one capture event to events.jsonl (flushed) and results.csv."""
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record_dict, default=str) + "\n")
                fh.flush()

            predictions = record_dict.get("predictions") or []
            with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.CSV_FIELDS)
                if not predictions:
                    writer.writerow(
                        {
                            "frame_id": record_dict.get("frame_id", ""),
                            "captured_at": record_dict.get("captured_at", ""),
                            "source_label": record_dict.get("source_label", ""),
                            "skipped": record_dict.get("skipped", False),
                            "skip_reason": record_dict.get("skip_reason", "") or "",
                            "scene_diff": record_dict.get("scene_diff", ""),
                            "backend": "",
                            "location_name": "",
                            "region": "",
                            "country": "",
                            "latitude": "",
                            "longitude": "",
                            "maps_url": "",
                            "confidence": "",
                            "latency_ms": "",
                            "attempts": "",
                            "search_queries": "",
                            "maps_places": "",
                            "error": record_dict.get("error", "") or "",
                        }
                    )
                else:
                    for pred in predictions:
                        coords = pred.get("coordinates") or {}
                        writer.writerow(
                            {
                                "frame_id": record_dict.get("frame_id", ""),
                                "captured_at": record_dict.get("captured_at", ""),
                                "source_label": record_dict.get("source_label", ""),
                                "skipped": False,
                                "skip_reason": "",
                                "scene_diff": record_dict.get("scene_diff", ""),
                                "backend": pred.get("backend", ""),
                                "location_name": pred.get("location_name") or "",
                                "region": pred.get("region") or "",
                                "country": pred.get("country") or "",
                                "latitude": coords.get("latitude", ""),
                                "longitude": coords.get("longitude", ""),
                                "maps_url": pred.get("maps_url", ""),
                                "confidence": pred.get("confidence") if pred.get("confidence") is not None else "",
                                "latency_ms": pred.get("latency_ms", ""),
                                "attempts": pred.get("attempts", ""),
                                "search_queries": " | ".join(pred.get("search_queries") or []),
                                "maps_places": " | ".join(pred.get("maps_places") or []),
                                "error": pred.get("error") or "",
                            }
                        )

    def write_summary(self, summary_dict: dict[str, Any]) -> None:
        with self._lock:
            atomic_write_text(self.summary_path, json.dumps(summary_dict, indent=2, default=str))


def _serialize_config(config: AppConfig) -> dict[str, Any]:
    raw = asdict(config)
    raw["storage"]["output_dir"] = str(config.storage.output_dir)
    raw["backend"]["backends"] = list(config.backend.backends)
    return raw
