"""Comprehensive unit and integration test suite for GeoFinder."""

from __future__ import annotations

import base64
import csv
import io
import json
import logging
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

from geofinder.backends import (
    CircuitState,
    Coordinates,
    GeoBackend,
    GeoPrediction,
    MockGeoBackend,
    ResilientBackend,
)
from geofinder.backends.gemini import parse_gemini_rest_response
from geofinder.backends.vision import parse_vision_response
from geofinder.camera import SyntheticFrameSource
from geofinder.cli import main as cli_main
from geofinder.config import (
    AppConfig,
    BackendConfig,
    CameraConfig,
    LoggingConfig,
    ScheduleConfig,
    StorageConfig,
)
from geofinder.duration import (
    format_duration,
    normalize_shorthand_args,
    parse_duration,
    parse_until_timestamp,
)
from geofinder.exceptions import BackendError, ConfigurationError, FrameValidationError
from geofinder.logging_setup import close_logging, configure_logging, redact_secrets, set_log_context
from geofinder.runner import SessionRunner
from geofinder.scene import CapturedFrame, FrameValidator, SceneChangeDetector
from geofinder.storage import SessionStore
from geofinder.ui import (
    LiveDashboard,
    Spinner,
    play_banner,
    render_box,
    truncate_visible,
    visible_len,
)
from geofinder.web import GeoFinderWebApp, WebServerConfig


def _make_jpeg_bytes(size: tuple[int, int] = (128, 128), color: tuple[int, int, int] = (100, 120, 140)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class FlakyBackend(GeoBackend):
    name = "flaky"

    def __init__(self, fail_times: int, *, retryable: bool = True) -> None:
        self.fail_times = fail_times
        self.retryable = retryable
        self.calls = 0

    def check_credentials(self) -> tuple[bool, str]:
        return True, "ok"

    def predict(self, frame: CapturedFrame) -> GeoPrediction:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise BackendError(
                f"HTTP 429 transient error for ?key=SECRET12345 (call {self.calls})",
                retryable=self.retryable,
            )
        return GeoPrediction(
            backend=self.name,
            location_name="Recovered Landmark",
            coordinates=Coordinates(48.8584, 2.2945),
            confidence=0.91,
            latency_ms=12.0,
        )


class TestDurationAndShorthand(unittest.TestCase):
    def test_parse_duration_valid(self) -> None:
        self.assertEqual(parse_duration("5h"), 18000.0)
        self.assertEqual(parse_duration("2h30m"), 9000.0)
        self.assertEqual(parse_duration("1d12h"), 129600.0)
        self.assertEqual(parse_duration("45s"), 45.0)
        self.assertEqual(parse_duration("500ms"), 0.5)
        self.assertEqual(parse_duration("120"), 120.0)

    def test_parse_duration_invalid(self) -> None:
        for bad in ["", "0s", "-5h", "5x", "abc"]:
            with self.assertRaises(ConfigurationError):
                parse_duration(bad)

    def test_shorthand_normalization(self) -> None:
        self.assertEqual(
            normalize_shorthand_args(["run", "--5h", "--interval", "30s"]),
            ["run", "--duration", "5h", "--interval", "30s"],
        )
        self.assertEqual(
            normalize_shorthand_args(["run", "--2h30m"]),
            ["run", "--duration", "2h30m"],
        )
        with self.assertRaises(ConfigurationError):
            normalize_shorthand_args(["run", "--5x"])
        with self.assertRaises(ConfigurationError):
            normalize_shorthand_args(["run", "--5h", "--30m"])

    def test_until_timestamp(self) -> None:
        now = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)
        future = (now + timedelta(hours=2)).isoformat()
        self.assertAlmostEqual(parse_until_timestamp(future, now=now), 7200.0, places=1)
        past = (now - timedelta(minutes=5)).isoformat()
        with self.assertRaises(ConfigurationError):
            parse_until_timestamp(past, now=now)

    def test_format_duration(self) -> None:
        self.assertEqual(format_duration(9000), "2h30m")
        self.assertEqual(format_duration(0.25), "250ms")


class TestConfigAndLogging(unittest.TestCase):
    def test_config_aggregates_all_validation_errors(self) -> None:
        cfg = AppConfig(
            camera=CameraConfig(source="", min_scene_change=1.5),
            schedule=ScheduleConfig(duration_sec=-10, interval_sec=0),
            backend=BackendConfig(backends=("nonexistent",), max_retries=99),
        )
        with self.assertRaises(ConfigurationError) as ctx:
            cfg.validate()
        self.assertGreaterEqual(len(ctx.exception.errors), 5)

    def test_secret_redaction_and_dual_log_files(self) -> None:
        sample = (
            "GET https://vision.googleapis.com/v1/images:annotate?key=AIzaSyD1234567890ABCDEFGHIJKLMN "
            "Authorization: Bearer super_secret_token_999"
        )
        redacted = redact_secrets(sample)
        self.assertNotIn("AIzaSyD1234567890", redacted)
        self.assertNotIn("super_secret_token_999", redacted)
        self.assertIn("[REDACTED]", redacted)

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            logger = configure_logging(LoggingConfig(level="DEBUG", file_level="DEBUG"), log_dir=log_dir)
            set_log_context(session_id="sess_test", frame_id="f000001")
            logger.info("Calling endpoint ?key=AIzaSyD1234567890ABCDEFGHIJKLMN")
            for h in logger.handlers:
                h.flush()

            text_log = (log_dir / "geofinder.log").read_text(encoding="utf-8")
            jsonl_log = (log_dir / "geofinder.jsonl").read_text(encoding="utf-8")
            self.assertIn("sess_test", text_log)
            self.assertIn("f000001", text_log)
            self.assertNotIn("AIzaSyD1234567890", text_log)
            parsed_line = json.loads(jsonl_log.strip().splitlines()[-1])
            self.assertEqual(parsed_line["session_id"], "sess_test")
            self.assertNotIn("AIzaSyD1234567890", parsed_line["message"])
            close_logging()


class TestFrameValidationAndSceneChange(unittest.TestCase):
    def test_frame_validator_rejects_bad_frames(self) -> None:
        validator = FrameValidator(min_width=64, min_height=64, min_mean_brightness=5.0)

        with self.assertRaises(FrameValidationError):
            validator.validate_and_normalize(b"", frame_id="f1", source_label="test")

        with self.assertRaises(FrameValidationError):
            validator.validate_and_normalize(b"not-an-image", frame_id="f2", source_label="test")

        # Too small
        with self.assertRaises(FrameValidationError):
            validator.validate_and_normalize(_make_jpeg_bytes((32, 32)), frame_id="f3", source_label="test")

        # Pitch black (lens covered)
        with self.assertRaises(FrameValidationError):
            validator.validate_and_normalize(
                _make_jpeg_bytes((128, 128), color=(0, 0, 0)),
                frame_id="f4",
                source_label="test",
            )

        # Valid bright frame passes
        frame = validator.validate_and_normalize(_make_jpeg_bytes((128, 128)), frame_id="f5", source_label="test")
        self.assertEqual(frame.width, 128)
        self.assertEqual(frame.mime_type, "image/jpeg")

    def test_scene_change_detector_filters_static_frames(self) -> None:
        validator = FrameValidator()
        detector = SceneChangeDetector(threshold=0.05)

        f1 = validator.validate_and_normalize(_make_jpeg_bytes(color=(100, 100, 100)), frame_id="f1", source_label="cam")
        f2 = validator.validate_and_normalize(_make_jpeg_bytes(color=(101, 101, 101)), frame_id="f2", source_label="cam")
        f3 = validator.validate_and_normalize(_make_jpeg_bytes(color=(210, 210, 210)), frame_id="f3", source_label="cam")

        ok1, _ = detector.should_process(f1)
        ok2, diff2 = detector.should_process(f2)
        ok3, diff3 = detector.should_process(f3)

        self.assertTrue(ok1)
        self.assertFalse(ok2)
        self.assertLess(diff2, 0.05)
        self.assertTrue(ok3)
        self.assertGreater(diff3, 0.3)


class TestRetryCircuitBreakerAndParsers(unittest.TestCase):
    def test_resilient_backend_retries_and_recovers(self) -> None:
        validator = FrameValidator()
        frame = validator.validate_and_normalize(_make_jpeg_bytes(), frame_id="f1", source_label="test")

        flaky = FlakyBackend(fail_times=2, retryable=True)
        wrapped = ResilientBackend(flaky, max_retries=3, base_delay_sec=0.01, sleep_fn=lambda _: None)
        pred = wrapped.predict(frame)

        self.assertTrue(pred.ok)
        self.assertEqual(pred.location_name, "Recovered Landmark")
        self.assertEqual(pred.attempts, 3)
        self.assertEqual(wrapped.circuit.state, CircuitState.CLOSED)

    def test_circuit_breaker_opens_and_recovers(self) -> None:
        now = [100.0]
        validator = FrameValidator()
        frame = validator.validate_and_normalize(_make_jpeg_bytes(), frame_id="f1", source_label="test")

        always_fail = FlakyBackend(fail_times=99, retryable=False)
        wrapped = ResilientBackend(
            always_fail,
            max_retries=0,
            circuit_failure_threshold=2,
            circuit_recovery_sec=30.0,
            sleep_fn=lambda _: None,
            clock=lambda: now[0],
        )

        # Two consecutive failures trip the circuit OPEN
        p1 = wrapped.predict(frame)
        p2 = wrapped.predict(frame)
        self.assertFalse(p1.ok)
        self.assertFalse(p2.ok)
        self.assertNotIn("SECRET12345", p1.error or "")
        self.assertEqual(wrapped.circuit.state, CircuitState.OPEN)

        # Next call is short-circuited without hitting backend
        calls_before = always_fail.calls
        p3 = wrapped.predict(frame)
        self.assertEqual(always_fail.calls, calls_before)
        self.assertIn("Circuit breaker OPEN", p3.error or "")

        # Advance virtual clock past cooldown -> HALF_OPEN -> allow recovery
        now[0] += 31.0
        self.assertEqual(wrapped.circuit.state, CircuitState.HALF_OPEN)
        always_fail.fail_times = 0
        p4 = wrapped.predict(frame)
        self.assertTrue(p4.ok)
        self.assertEqual(wrapped.circuit.state, CircuitState.CLOSED)

    def test_vision_and_gemini_parsers(self) -> None:
        v_pred = parse_vision_response(
            {
                "responses": [
                    {
                        "landmarkAnnotations": [
                            {
                                "description": "Colosseum",
                                "score": 0.96,
                                "locations": [{"latLng": {"latitude": 41.8902, "longitude": 12.4922}}],
                            }
                        ]
                    }
                ]
            },
            latency_ms=145.0,
        )
        self.assertEqual(v_pred.location_name, "Colosseum")
        self.assertIsNotNone(v_pred.coordinates)

        g_pred = parse_gemini_rest_response(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '```json\n{"location_name": "Colosseum", "region": "Rome", "country": "Italy", "latitude": 41.8902, "longitude": 12.4922, "confidence": 0.99}\n```'
                                }
                            ]
                        },
                        "groundingMetadata": {
                            "webSearchQueries": ["Colosseum Rome coordinates"],
                            "groundingChunks": [
                                {"web": {"uri": "https://example.com/rome", "title": "Rome"}},
                                {
                                    "maps": {
                                        "uri": "https://maps.google.com/?cid=12345",
                                        "title": "Colosseum",
                                        "placeId": "places/ChIJrRMgU7ZhLxMRxAOFkC7I8Sg",
                                    }
                                },
                            ],
                        },
                    }
                ]
            },
            latency_ms=610.0,
        )
        self.assertEqual(g_pred.location_name, "Colosseum")
        self.assertEqual(g_pred.search_queries, ["Colosseum Rome coordinates"])
        self.assertEqual(g_pred.maps_places, ["Colosseum"])
        self.assertEqual(len(g_pred.sources), 2)
        self.assertEqual(g_pred.sources[1].kind, "maps")
        self.assertEqual(g_pred.sources[1].place_id, "places/ChIJrRMgU7ZhLxMRxAOFkC7I8Sg")

        # Verify deep micro-clue breakdown + server-side privacy guardrail strips coords for private interiors
        indoor_pred = parse_gemini_rest_response(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '```json\n{"privacy_scope": "broad_region_only", '
                                        '"location_name": "Central European Apartment Interior", '
                                        '"region": "DACH Region", "country": "Germany / Austria", '
                                        '"latitude": 52.52, "longitude": 13.40, "confidence": 0.81, '
                                        '"clue_breakdown": {"fixtures_and_standards": ["Type F Schuko outlet", "Tilt-and-turn PVC window"], '
                                        '"architecture": ["Panel radiator below windowsill"]}}\n```'
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
            latency_ms=410.0,
        )
        self.assertEqual(indoor_pred.privacy_scope, "broad_region_only")
        self.assertIsNone(indoor_pred.coordinates)  # Guardrail must suppress pinpoint coords
        self.assertIn("fixtures_and_standards", indoor_pred.clue_breakdown)
        self.assertEqual(len(indoor_pred.clue_breakdown["fixtures_and_standards"]), 2)


class TestStorageRunnerAndCLI(unittest.TestCase):
    def test_storage_frame_retention_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                storage=StorageConfig(output_dir=Path(tmp), save_frames=True, max_saved_frames=2),
            )
            store = SessionStore("sess_retention", cfg)
            store.initialize()
            validator = FrameValidator()
            for i in range(4):
                frame = validator.validate_and_normalize(_make_jpeg_bytes(), frame_id=f"f{i}", source_label="cam")
                store.save_frame(frame)
            saved = sorted(p.name for p in store.frames_dir.glob("*.jpg"))
            self.assertEqual(saved, ["f2.jpg", "f3.jpg"])

    def test_runner_graceful_stop_and_scene_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                camera=CameraConfig(source="mock", min_scene_change=0.05),
                schedule=ScheduleConfig(duration_sec=None, interval_sec=0.05, heartbeat_sec=10.0),
                backend=BackendConfig(backends=("mock",), dry_run=True),
                storage=StorageConfig(output_dir=Path(tmp), save_frames=True),
                logging=LoggingConfig(level="WARNING"),
            )
            validator = FrameValidator()
            # Static frames -> first processed, subsequent ones skipped by scene-change filter
            static_source = SyntheticFrameSource(validator=validator, vary_frames=False)
            runner = SessionRunner(
                cfg,
                frame_source=static_source,
                backends=[MockGeoBackend("mock")],
                configure_logs=True,
            )

            def _stop_soon() -> None:
                time.sleep(0.25)
                runner.request_stop("test_stop")

            stopper = threading.Thread(target=_stop_soon, daemon=True)
            stopper.start()
            summary = runner.run()
            stopper.join(timeout=2.0)

            self.assertEqual(summary.state, "COMPLETED")
            self.assertEqual(summary.stop_reason, "test_stop")
            self.assertEqual(summary.captures_processed, 1)
            self.assertGreaterEqual(summary.captures_skipped_scene, 1)

            sdir = Path(summary.session_dir)
            self.assertTrue((sdir / "summary.json").is_file())
            self.assertTrue((sdir / "session_meta.json").is_file())
            self.assertTrue((sdir / "events.jsonl").is_file())
            self.assertTrue((sdir / "results.csv").is_file())
            self.assertTrue((sdir / "logs" / "geofinder.log").is_file())
            self.assertTrue((sdir / "logs" / "geofinder.jsonl").is_file())
            close_logging()

    def test_cli_shorthand_timed_run_doctor_and_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "sessions"
            imgs_dir = tmp_dir / "imgs"
            imgs_dir.mkdir()
            (imgs_dir / "a.jpg").write_bytes(_make_jpeg_bytes(color=(120, 140, 160)))
            (imgs_dir / "b.jpg").write_bytes(_make_jpeg_bytes(color=(200, 110, 80)))

            # 1. Shorthand duration run: `geofinder --500ms --interval 150ms --dry-run`
            code_run = cli_main(
                [
                    "--500ms",
                    "--interval",
                    "150ms",
                    "--camera",
                    "mock",
                    "--compare-search",
                    "--dry-run",
                    "--save-frames",
                    "--output-dir",
                    str(out_dir),
                    "--log-level",
                    "WARNING",
                ]
            )
            self.assertEqual(code_run, 0)

            # 2. Validate-only with --5h shorthand
            code_val = cli_main(
                [
                    "--5h",
                    "--validate-only",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(code_val, 0)

            # 3. Doctor subcommand
            code_doc = cli_main(["doctor", "--skip-camera-probe", "--output-dir", str(out_dir)])
            self.assertEqual(code_doc, 0)

            # 4. Inspect subcommand on image folder
            code_ins = cli_main(
                [
                    "inspect",
                    str(imgs_dir),
                    "--dry-run",
                    "--output-dir",
                    str(out_dir),
                    "--log-level",
                    "WARNING",
                ]
            )
            self.assertEqual(code_ins, 0)

            # Verify CSV rows produced for the inspect session
            # Session names only have second resolution plus a random suffix, so order by write time.
            csvs = sorted(out_dir.glob("*/results.csv"), key=lambda f: f.stat().st_mtime_ns)
            self.assertGreaterEqual(len(csvs), 2)
            latest_csv = csvs[-1]
            with latest_csv.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            # 2 images x 2 backends (vision, gemini) = 4 rows
            self.assertEqual(len(rows), 4)

            # 5. Invalid shorthand returns configuration exit code 2
            code_bad = cli_main(["--5x"])
            self.assertEqual(code_bad, 2)

            # 6. Demo command runs end-to-end with Maps & Search showcase telemetry
            code_demo = cli_main(
                [
                    "demo",
                    "--fast",
                    "--frames",
                    "2",
                    "--plain",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(code_demo, 0)

            # 7. Location hint & thinking budget validation
            code_bad_hint = cli_main(["--5h", "--location-hint", "999,0", "--validate-only"])
            self.assertEqual(code_bad_hint, 2)
            close_logging()


class TestAnimatedUI(unittest.TestCase):
    def test_banner_box_spinner_and_dashboard_render(self) -> None:
        buf = io.StringIO()
        play_banner(animate=False, color=True, stream=buf)
        banner_out = buf.getvalue()
        self.assertIn("Gemini Search & Maps Grounding", banner_out)

        # Visible truncation never exceeds width even with ANSI color codes
        colored = "\x1b[1m\x1b[38;2;66;133;244mVery Long Landmark Name That Should Truncate Cleanly\x1b[0m"
        clipped = truncate_visible(colored, 16)
        self.assertLessEqual(visible_len(clipped), 16)

        box = render_box("TITLE", ["Line 1", "__SEP__Section", "Line 2"], footer="Footer", width=64, color=False)
        self.assertIn("╭─", box)
        self.assertIn("╰─", box)

        dash_buf = io.StringIO()
        dash = LiveDashboard(
            session_id="sess_ui",
            duration_sec=300.0,
            interval_sec=30.0,
            log_path="/tmp/geofinder.log",
            animate=False,
            color=False,
            stream=dash_buf,
        )
        dash.update_status("WAITING", source_label="camera:0", next_capture_in=12.0)
        frame_text = dash._build_frame()
        self.assertIn("GEOFINDER", frame_text)
        self.assertIn("camera:0", frame_text)

        spin_buf = io.StringIO()
        with Spinner("Testing...", animate=False, color=False, stream=spin_buf) as sp:
            sp.finish("Done", ok=True)


class TestWebApp(unittest.TestCase):
    def test_web_subpath_disclaimer_analyze_token_and_rate_limit(self) -> None:
        cfg = WebServerConfig(
            host="127.0.0.1",
            port=8080,
            base_path="/geofinder",
            public_url="https://geleus.io/geofinder",
            demo_mode=True,
            rate_limit_per_min=2,
            access_token="secret-test-pass",
        )
        app = GeoFinderWebApp(cfg)

        # 1. /robots.txt blocks crawlers
        st, _, robots_body = app.dispatch(method="GET", raw_path="/robots.txt")
        self.assertEqual(st, 200)
        self.assertIn(b"Disallow: /", robots_body)

        # 2. /geofinder redirects cleanly to /geofinder/
        st, hdrs, _ = app.dispatch(method="GET", raw_path="/geofinder")
        self.assertEqual(st, 301)
        self.assertEqual(hdrs["Location"], "/geofinder/")

        # 3. /geofinder/ returns HTML with testing disclaimer and noindex headers
        st, hdrs, html_bytes = app.dispatch(method="GET", raw_path="/geofinder/")
        self.assertEqual(st, 200)
        self.assertIn("noindex", hdrs["X-Robots-Tag"])
        html = html_bytes.decode("utf-8")
        self.assertIn("https://geleus.io/geofinder", html)
        self.assertIn("Testing Only", html)
        self.assertIn("noindex, nofollow", html)

        # 4. Health endpoint
        st, _, health_bytes = app.dispatch(method="GET", raw_path="/geofinder/api/health")
        self.assertEqual(st, 200)
        health = json.loads(health_bytes.decode("utf-8"))
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["demo_mode"])
        self.assertTrue(health["token_required"])

        # 5. Missing token -> 401
        valid_b64 = base64.b64encode(_make_jpeg_bytes((128, 128), color=(110, 140, 180))).decode("ascii")
        st, _, _ = app.dispatch(
            method="POST",
            raw_path="/geofinder/api/analyze",
            body=json.dumps({"image_base64": valid_b64}).encode("utf-8"),
        )
        self.assertEqual(st, 401)

        # 6. Valid token + valid image -> 200 with Vision + Gemini Search/Maps + Gemini No-Search
        auth_headers = {"X-GeoFinder-Token": "secret-test-pass"}
        st, _, res1_bytes = app.dispatch(
            method="POST",
            raw_path="/geofinder/api/analyze",
            headers=auth_headers,
            body=json.dumps(
                {
                    "image_base64": f"data:image/jpeg;base64,{valid_b64}",
                    "backends": ["vision", "gemini"],
                    "compare_search": True,
                }
            ).encode("utf-8"),
            client_ip="203.0.113.10",
        )
        self.assertEqual(st, 200)
        res1 = json.loads(res1_bytes.decode("utf-8"))
        self.assertEqual(len(res1["predictions"]), 3)

        # 7. Pitch-black image rejected with 400 validation error (uses 2nd rate-limit slot)
        black_b64 = base64.b64encode(_make_jpeg_bytes((128, 128), color=(0, 0, 0))).decode("ascii")
        st, _, _ = app.dispatch(
            method="POST",
            raw_path="/geofinder/api/analyze",
            headers=auth_headers,
            body=json.dumps({"image_base64": black_b64}).encode("utf-8"),
            client_ip="203.0.113.10",
        )
        self.assertEqual(st, 400)

        # 8. 3rd request from same IP within 60s -> 429 Rate Limit Exceeded
        st, hdrs, _ = app.dispatch(
            method="POST",
            raw_path="/geofinder/api/analyze",
            headers=auth_headers,
            body=json.dumps({"image_base64": valid_b64}).encode("utf-8"),
            client_ip="203.0.113.10",
        )
        self.assertEqual(st, 429)
        self.assertIn("Retry-After", hdrs)

    def test_web_multipart_and_raw_image_uploads(self) -> None:
        cfg = WebServerConfig(
            host="127.0.0.1",
            port=8080,
            base_path="/geofinder",
            demo_mode=True,
            rate_limit_per_min=20,
        )
        app = GeoFinderWebApp(cfg)

        # Build a valid multipart/form-data upload payload with PNG bytes
        png_buf = io.BytesIO()
        Image.new("RGB", (160, 120), color=(90, 150, 210)).save(png_buf, format="PNG")
        png_bytes = png_buf.getvalue()

        boundary = "----GeoFinderTestBoundary12345"
        parts = [
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="landmark.png"\r\n'
            f"Content-Type: image/png\r\n\r\n".encode("utf-8") + png_bytes + b"\r\n",
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="backends"\r\n\r\nvision,gemini\r\n'.encode("utf-8"),
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="analysis_mode"\r\n\r\ndeep\r\n'.encode("utf-8"),
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="compare_search"\r\n\r\ntrue\r\n'.encode("utf-8"),
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="location_hint"\r\n\r\n37.7749,-122.4194\r\n'.encode("utf-8"),
            f"--{boundary}--\r\n".encode("utf-8"),
        ]
        mp_body = b"".join(parts)

        st, _, resp_bytes = app.dispatch(
            method="POST",
            raw_path="/geofinder/api/analyze",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            body=mp_body,
        )
        self.assertEqual(st, 200)
        data = json.loads(resp_bytes.decode("utf-8"))
        self.assertEqual(data["image"]["width"], 160)
        self.assertEqual(data["image"]["mime_type"], "image/png")
        self.assertEqual(len(data["predictions"]), 3)
        gemini_pred = next(p for p in data["predictions"] if p["backend"] == "gemini_search")
        self.assertIn("solar_and_lighting", gemini_pred["clue_breakdown"])

        # Raw image/jpeg binary upload
        jpg_bytes = _make_jpeg_bytes((128, 128), color=(140, 120, 100))
        st_raw, _, raw_resp = app.dispatch(
            method="POST",
            raw_path="/geofinder/api/analyze",
            headers={"Content-Type": "image/jpeg"},
            body=jpg_bytes,
        )
        self.assertEqual(st_raw, 200)
        raw_data = json.loads(raw_resp.decode("utf-8"))
        self.assertEqual(raw_data["image"]["mime_type"], "image/jpeg")

        # Corrupt raw image upload -> 400
        st_bad, _, _ = app.dispatch(
            method="POST",
            raw_path="/geofinder/api/analyze",
            headers={"Content-Type": "image/jpeg"},
            body=b"not-valid-jpeg-bytes",
        )
        self.assertEqual(st_bad, 400)



class TestCliPolish(unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        import contextlib

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_bare_command_prints_welcome_instead_of_opening_camera(self) -> None:
        code, out, _ = self._run([])
        self.assertEqual(code, 0)
        self.assertIn("geofinder demo", out)
        self.assertIn("GEMINI_API_KEY", out)

    def test_typo_suggests_closest_command(self) -> None:
        code, _, err = self._run(["demi"])
        self.assertEqual(code, 2)
        self.assertIn("Did you mean 'geofinder demo'?", err)

    def test_missing_inspect_target_fails_fast_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sessions"
            code, _, err = self._run(["inspect", str(Path(tmp) / "nope.jpg"), "-o", str(out_dir), "--plain"])
            self.assertEqual(code, 3)
            self.assertIn("No such file or folder", err)
            self.assertNotIn("Traceback", err)
            self.assertFalse(out_dir.exists(), "no session folder should be created for a bad path")

    def test_help_lists_examples_and_groups(self) -> None:
        import contextlib

        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli_main(["run", "-h"])
        text = out.getvalue()
        for heading in ("schedule:", "camera:", "analysis:", "output:", "examples:"):
            self.assertIn(heading, text)


class TestStaticExport(unittest.TestCase):
    def test_export_writes_self_contained_browser_page(self) -> None:
        import re

        with tempfile.TemporaryDirectory() as tmp:
            code = cli_main(["web", "--export", tmp])
            self.assertEqual(code, 0)
            html = (Path(tmp) / "index.html").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"__[A-Z_]+__", html), [], "every template placeholder is filled")
        self.assertIn('const MODE = "browser"', html)
        self.assertIn("Systematically examine even subtle", html, "deep prompt comes from the Python backend")
        self.assertIn("[Demo] Golden Gate Bridge", html)

    def test_server_page_stays_in_server_mode(self) -> None:
        app = GeoFinderWebApp(WebServerConfig(demo_mode=True))
        html = app.render_index_html().decode("utf-8")
        self.assertIn('const MODE = "server"', html)
        self.assertIn("const PROMPTS = {}", html)


if __name__ == "__main__":
    unittest.main()
