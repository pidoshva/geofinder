"""SessionRunner state machine for continuous or timed camera geolocation sessions."""

from __future__ import annotations

import logging
import signal
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

from .backends import GeoBackend, GeoPrediction, build_backends
from .camera import FrameSource, create_frame_source
from .config import AppConfig
from .duration import format_duration
from .exceptions import CameraError, FrameValidationError, GeoFinderError
from .logging_setup import configure_logging, set_log_context
from .scene import CapturedFrame, FrameValidator, SceneChangeDetector
from .storage import SessionStore
from .ui import LiveDashboard

logger = logging.getLogger("geofinder.runner")


class SessionState(str, Enum):
    IDLE = "IDLE"
    VALIDATING = "VALIDATING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class CaptureRecord:
    frame_id: str
    captured_at: str
    source_label: str
    width: int = 0
    height: int = 0
    mean_brightness: float = 0.0
    scene_diff: Optional[float] = None
    skipped: bool = False
    skip_reason: Optional[str] = None
    saved_frame_path: Optional[str] = None
    predictions: list[GeoPrediction] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self, *, include_raw: bool = False) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "captured_at": self.captured_at,
            "source_label": self.source_label,
            "width": self.width,
            "height": self.height,
            "mean_brightness": self.mean_brightness,
            "scene_diff": self.scene_diff,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "saved_frame_path": self.saved_frame_path,
            "predictions": [p.to_dict(include_raw=include_raw) for p in self.predictions],
            "error": self.error,
        }


@dataclass
class SessionSummary:
    session_id: str
    session_dir: str
    state: str
    stop_reason: str
    started_at: str
    ended_at: str
    elapsed_sec: float
    captures_attempted: int
    captures_processed: int
    captures_skipped_scene: int
    frame_validation_errors: int
    camera_errors: int
    per_backend: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SessionRunner:
    """Orchestrates validated capture loops with graceful shutdown, heartbeats, and crash-safe persistence."""

    def __init__(
        self,
        config: AppConfig,
        *,
        frame_source: Optional[FrameSource] = None,
        backends: Optional[list[GeoBackend]] = None,
        on_capture: Optional[Callable[[CaptureRecord], None]] = None,
        configure_logs: bool = True,
        dashboard: Optional[LiveDashboard] = None,
    ) -> None:
        self.config = config
        self._injected_source = frame_source
        self._injected_backends = backends
        self._on_capture = on_capture
        self._configure_logs = configure_logs
        self._dashboard = dashboard

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.session_id = f"session_{ts}_{uuid.uuid4().hex[:6]}"
        self.state = SessionState.IDLE
        self._stop_event = threading.Event()
        self._stop_reason: str = "completed"
        self.store = SessionStore(self.session_id, config)

    def request_stop(self, reason: str = "external_stop") -> None:
        if not self._stop_event.is_set():
            self._stop_reason = reason
            self.state = SessionState.STOPPING
            self._stop_event.set()

    def _install_signal_handlers(self) -> dict[int, Any]:
        """Install OS-agnostic SIGINT/SIGTERM handlers if running on the main thread."""
        if threading.current_thread() is not threading.main_thread():
            return {}
        previous: dict[int, Any] = {}
        handled_signals = [signal.SIGINT]
        if hasattr(signal, "SIGTERM"):
            handled_signals.append(signal.SIGTERM)
        if hasattr(signal, "SIGBREAK"):
            handled_signals.append(signal.SIGBREAK)

        def _handler(signum: int, _frame: Any) -> None:
            sig_name = signal.Signals(signum).name
            logger.info("Received %s; initiating graceful shutdown...", sig_name)
            self.request_stop(reason=f"signal:{sig_name}")

        for sig in handled_signals:
            try:
                previous[sig] = signal.getsignal(sig)
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                pass
        return previous

    @staticmethod
    def _restore_signal_handlers(previous: dict[int, Any]) -> None:
        for sig, handler in previous.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    def _run_backends(self, backends: list[GeoBackend], frame: CapturedFrame) -> list[GeoPrediction]:
        if self.config.backend.parallel and len(backends) > 1:
            with ThreadPoolExecutor(max_workers=len(backends)) as pool:
                futures = [pool.submit(b.predict, frame) for b in backends]
                return [f.result() for f in futures]
        return [b.predict(frame) for b in backends]

    def run(self) -> SessionSummary:
        self.state = SessionState.VALIDATING
        self.config.validate()
        self.store.initialize()

        set_log_context(session_id=self.session_id, frame_id="-")
        if self._configure_logs:
            configure_logging(
                self.config.logging,
                log_dir=self.store.logs_dir,
                enable_console=(self._dashboard is None),
            )

        started_at = datetime.now(timezone.utc).isoformat()
        start_mono = time.monotonic()
        deadline_mono = (
            start_mono + self.config.schedule.duration_sec
            if self.config.schedule.duration_sec is not None
            else None
        )
        self.store.write_metadata(started_at=started_at)

        validator = FrameValidator(
            min_width=self.config.camera.min_frame_width,
            min_height=self.config.camera.min_frame_height,
            min_mean_brightness=self.config.camera.min_mean_brightness,
            strip_exif=self.config.storage.strip_exif,
        )
        scene_detector = SceneChangeDetector(threshold=self.config.camera.min_scene_change)
        backends = (
            self._injected_backends
            if self._injected_backends is not None
            else build_backends(self.config.backend)
        )
        source = (
            self._injected_source
            if self._injected_source is not None
            else create_frame_source(
                self.config.camera,
                validator,
                dry_run=self.config.backend.dry_run,
            )
        )

        # Log credential readiness upfront so misconfigurations are obvious immediately
        for backend in backends:
            ready, msg = backend.check_credentials()
            if ready:
                logger.info("Backend '%s' ready: %s", backend.name, msg)
            else:
                logger.warning("%s not ready: %s", backend.name, msg)

        prev_signals = self._install_signal_handlers()

        captures_attempted = 0
        captures_processed = 0
        captures_skipped_scene = 0
        frame_validation_errors = 0
        camera_errors = 0
        backend_stats: dict[str, dict[str, Any]] = {
            b.name: {
                "calls": 0,
                "identified": 0,
                "errors": 0,
                "latencies_ms": [],
                "search_queries": 0,
                "maps_hits": 0,
                "last_location": None,
            }
            for b in backends
        }

        last_heartbeat = start_mono
        duration_label = (
            format_duration(self.config.schedule.duration_sec)
            if self.config.schedule.duration_sec is not None
            else "indefinite (Ctrl+C to stop)"
        )
        logger.info(
            "Starting GeoFinder session %s | duration=%s | interval=%s | backends=%s | output=%s",
            self.session_id,
            duration_label,
            format_duration(self.config.schedule.interval_sec),
            [b.name for b in backends],
            self.store.session_dir,
        )

        try:
            with source:
                self.state = SessionState.RUNNING
                if self._dashboard is not None:
                    self._dashboard.update_status(
                        "SCANNING",
                        source_label=source.describe(),
                        log_path=str(self.store.logs_dir / "geofinder.log"),
                    )
                    self._dashboard.start()
                frame_seq = 0
                while not self._stop_event.is_set():
                    now_mono = time.monotonic()
                    if deadline_mono is not None and now_mono >= deadline_mono:
                        self._stop_reason = "duration_elapsed"
                        logger.info("Configured duration elapsed; stopping session cleanly.")
                        break
                    if (
                        self.config.schedule.max_captures is not None
                        and captures_attempted >= self.config.schedule.max_captures
                    ):
                        self._stop_reason = "max_captures_reached"
                        logger.info("Reached max_captures=%d; stopping session cleanly.", self.config.schedule.max_captures)
                        break

                    frame_seq += 1
                    frame_id = f"f{frame_seq:06d}"
                    set_log_context(frame_id=frame_id)
                    captures_attempted += 1
                    cycle_start = time.monotonic()
                    if self._dashboard is not None:
                        self._dashboard.update_status("SCANNING", source_label=source.describe())

                    try:
                        frame = source.capture(frame_id)
                    except StopIteration:
                        self._stop_reason = "source_exhausted"
                        logger.info("Frame source exhausted; stopping session cleanly.")
                        captures_attempted -= 1
                        break
                    except FrameValidationError as exc:
                        frame_validation_errors += 1
                        logger.warning("Frame validation rejected %s: %s", frame_id, exc)
                        record = CaptureRecord(
                            frame_id=frame_id,
                            captured_at=datetime.now(timezone.utc).isoformat(),
                            source_label=source.describe(),
                            skipped=True,
                            skip_reason="frame_validation_failed",
                            error=str(exc),
                        )
                        self.store.append_record(record.to_dict(include_raw=False))
                        if self._dashboard is not None:
                            self._dashboard.record_capture(record)
                        if self._on_capture:
                            self._on_capture(record)
                    except CameraError as exc:
                        camera_errors += 1
                        logger.error("Camera error on %s: %s", frame_id, exc)
                        record = CaptureRecord(
                            frame_id=frame_id,
                            captured_at=datetime.now(timezone.utc).isoformat(),
                            source_label=source.describe(),
                            skipped=True,
                            skip_reason="camera_error",
                            error=str(exc),
                        )
                        self.store.append_record(record.to_dict(include_raw=False))
                        if self._dashboard is not None:
                            self._dashboard.record_capture(record)
                        if self._on_capture:
                            self._on_capture(record)
                        # Abort if consecutive fatal camera failures exceed threshold
                        if camera_errors >= max(3, self.config.camera.reconnect_attempts):
                            self._stop_reason = "camera_unrecoverable"
                            logger.error("Too many unrecoverable camera errors (%d); aborting session.", camera_errors)
                            self.state = SessionState.FAILED
                            break
                    else:
                        should_run, diff = scene_detector.should_process(frame)
                        if not should_run:
                            captures_skipped_scene += 1
                            record = CaptureRecord(
                                frame_id=frame_id,
                                captured_at=frame.captured_at,
                                source_label=frame.source_label,
                                width=frame.width,
                                height=frame.height,
                                mean_brightness=frame.mean_brightness,
                                scene_diff=diff,
                                skipped=True,
                                skip_reason="unchanged_scene",
                            )
                            self.store.append_record(record.to_dict(include_raw=False))
                            logger.info(
                                "Skipped unchanged scene (diff=%.4f < %.4f)",
                                diff,
                                self.config.camera.min_scene_change,
                            )
                            if self._dashboard is not None:
                                self._dashboard.record_capture(record)
                            if self._on_capture:
                                self._on_capture(record)
                        else:
                            saved_path = self.store.save_frame(frame)
                            if self._dashboard is not None:
                                self._dashboard.update_status("ANALYZING")
                            predictions = self._run_backends(backends, frame)
                            captures_processed += 1

                            for pred in predictions:
                                st = backend_stats[pred.backend]
                                st["calls"] += 1
                                if pred.latency_ms > 0:
                                    st["latencies_ms"].append(pred.latency_ms)
                                st["search_queries"] += len(pred.search_queries)
                                st["maps_hits"] += len(pred.maps_places)
                                if pred.error:
                                    st["errors"] += 1
                                elif pred.location_name or pred.best_guess_labels:
                                    st["identified"] += 1
                                    st["last_location"] = pred.display_location

                                logger.info(
                                    "[%s] %s | conf=%s | latency=%.0fms%s%s",
                                    pred.backend,
                                    pred.display_location,
                                    f"{pred.confidence:.2f}" if pred.confidence is not None else "-",
                                    pred.latency_ms,
                                    f" | queries={pred.search_queries}" if pred.search_queries else "",
                                    f" | maps={pred.maps_places}" if pred.maps_places else "",
                                )

                            record = CaptureRecord(
                                frame_id=frame.frame_id,
                                captured_at=frame.captured_at,
                                source_label=frame.source_label,
                                width=frame.width,
                                height=frame.height,
                                mean_brightness=frame.mean_brightness,
                                scene_diff=diff,
                                saved_frame_path=str(saved_path) if saved_path else None,
                                predictions=predictions,
                            )
                            self.store.append_record(
                                record.to_dict(include_raw=self.config.storage.include_raw_responses)
                            )
                            if self._dashboard is not None:
                                self._dashboard.record_capture(record)
                            if self._on_capture:
                                self._on_capture(record)

                    set_log_context(frame_id="-")

                    # Periodic heartbeat for long unattended sessions
                    now_after = time.monotonic()
                    if (now_after - last_heartbeat) >= self.config.schedule.heartbeat_sec:
                        last_heartbeat = now_after
                        rem_str = (
                            format_duration(max(0.0, deadline_mono - now_after))
                            if deadline_mono is not None
                            else "inf"
                        )
                        logger.info(
                            "[HEARTBEAT] elapsed=%s remaining=%s processed=%d skipped=%d cam_err=%d val_err=%d",
                            format_duration(now_after - start_mono),
                            rem_str,
                            captures_processed,
                            captures_skipped_scene,
                            camera_errors,
                            frame_validation_errors,
                        )

                    # Re-check termination conditions before sleeping
                    if (
                        self.config.schedule.max_captures is not None
                        and captures_attempted >= self.config.schedule.max_captures
                    ):
                        self._stop_reason = "max_captures_reached"
                        break

                    cycle_elapsed = time.monotonic() - cycle_start
                    wait_sec = max(0.0, self.config.schedule.interval_sec - cycle_elapsed)
                    if deadline_mono is not None:
                        remaining = deadline_mono - time.monotonic()
                        if remaining <= 0:
                            self._stop_reason = "duration_elapsed"
                            break
                        wait_sec = min(wait_sec, remaining)

                    if wait_sec > 0:
                        if self._dashboard is not None:
                            self._dashboard.update_status("WAITING", next_capture_in=wait_sec)
                        self._stop_event.wait(timeout=wait_sec)

            if self.state != SessionState.FAILED:
                self.state = SessionState.COMPLETED
        except GeoFinderError as exc:
            # Expected failures (missing camera, bad path, missing OpenCV) are reported
            # cleanly by the CLI; the traceback goes to the debug log file only.
            self.state = SessionState.FAILED
            self._stop_reason = "camera_error" if isinstance(exc, CameraError) else "error"
            logger.debug("Session aborted: %s", exc, exc_info=True)
            raise
        except Exception:
            self.state = SessionState.FAILED
            self._stop_reason = "unhandled_exception"
            logger.exception("Unhandled exception during GeoFinder session")
            raise
        finally:
            if self._dashboard is not None:
                self._dashboard.update_status(self.state.value)
                self._dashboard.stop()
            self._restore_signal_handlers(prev_signals)
            set_log_context(frame_id="-")
            ended_at = datetime.now(timezone.utc).isoformat()
            elapsed_sec = round(time.monotonic() - start_mono, 3)

            per_backend_summary: dict[str, dict[str, Any]] = {}
            for name, st in backend_stats.items():
                lats = st["latencies_ms"]
                per_backend_summary[name] = {
                    "calls": st["calls"],
                    "identified": st["identified"],
                    "errors": st["errors"],
                    "avg_latency_ms": round(statistics.mean(lats), 1) if lats else None,
                    "total_search_queries": st["search_queries"],
                    "total_maps_hits": st["maps_hits"],
                    "last_location": st["last_location"],
                }

            summary = SessionSummary(
                session_id=self.session_id,
                session_dir=str(self.store.session_dir),
                state=self.state.value,
                stop_reason=self._stop_reason,
                started_at=started_at,
                ended_at=ended_at,
                elapsed_sec=elapsed_sec,
                captures_attempted=captures_attempted,
                captures_processed=captures_processed,
                captures_skipped_scene=captures_skipped_scene,
                frame_validation_errors=frame_validation_errors,
                camera_errors=camera_errors,
                per_backend=per_backend_summary,
            )
            try:
                self.store.write_metadata(
                    started_at=started_at,
                    ended_at=ended_at,
                    stop_reason=self._stop_reason,
                )
                self.store.write_summary(summary.to_dict())
            except Exception as exc:
                logger.error("Failed writing final session summary: %s", exc)

            logger.info(
                "Session %s finished | state=%s | reason=%s | elapsed=%s | processed=%d | skipped=%d",
                self.session_id,
                summary.state,
                summary.stop_reason,
                format_duration(elapsed_sec),
                captures_processed,
                captures_skipped_scene,
            )

        return summary
