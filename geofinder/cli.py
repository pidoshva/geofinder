"""User-friendly animated CLI supporting `geofinder --5h`, `run`, `cameras`, `doctor`, `inspect`, and `demo`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

from . import __version__
from .backends import Coordinates, GeoBackend, GeoPrediction, SearchSource
from .camera import CameraDiscovery, DirectoryFrameSource, SyntheticFrameSource
from .config import (
    AppConfig,
    BackendConfig,
    CameraConfig,
    LoggingConfig,
    ScheduleConfig,
    StorageConfig,
)
from .diagnostics import run_diagnostics
from .duration import (
    normalize_shorthand_args,
    parse_duration,
    parse_until_timestamp,
)
from .exceptions import CameraError, ConfigurationError, GeoFinderError
from .logging_setup import configure_logging
from .runner import CaptureRecord, SessionRunner
from .scene import CapturedFrame, FrameValidator
from .ui import (
    LiveDashboard,
    Spinner,
    enable_windows_ansi,
    play_banner,
    render_cameras_box,
    render_diagnostics_box,
    render_summary_box,
    should_animate,
    should_use_color,
)
from .web import WebServerConfig, serve_forever

SUBCOMMANDS = {"run", "cameras", "doctor", "inspect", "demo", "web"}


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def _load_json_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigurationError(f"Config file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"Invalid JSON in config file '{path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"Config file '{path}' must contain a JSON object at top level.")
    return data


def _parse_backend_list(raw: str, compare_search: bool) -> tuple[str, ...]:
    items = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if "all" in items:
        items = ["vision", "gemini"]
    if compare_search and "gemini" in items and "gemini-no-search" not in items:
        items.append("gemini-no-search")
    return tuple(dict.fromkeys(items))


def _parse_location_hint(raw: Optional[str]) -> Optional[tuple[float, float]]:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ConfigurationError(
            f"Invalid --location-hint '{raw}'. Expected 'LAT,LON' (e.g. '37.7749,-122.4194')."
        )
    try:
        return float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid --location-hint '{raw}'. Both latitude and longitude must be numbers."
        ) from exc


def _ui_flags(args: argparse.Namespace) -> tuple[bool, bool]:
    plain = bool(getattr(args, "plain", False))
    no_color = bool(getattr(args, "no_color", False)) or plain
    animate = should_animate(plain=plain)
    color = should_use_color(no_color=no_color)
    return animate, color


def _maybe_show_banner(args: argparse.Namespace) -> tuple[bool, bool]:
    animate, color = _ui_flags(args)
    if not bool(getattr(args, "no_banner", False)) and not bool(getattr(args, "plain", False)):
        play_banner(animate=animate, color=color)
    return animate, color


def _build_app_config(args: argparse.Namespace) -> AppConfig:
    file_cfg = _load_json_config(args.config) if getattr(args, "config", None) else {}

    def pick(section: str, key: str, cli_val: Any, default: Any) -> Any:
        if cli_val is not None:
            return cli_val
        sec = file_cfg.get(section)
        if isinstance(sec, dict) and key in sec:
            return sec[key]
        return default

    duration_sec: Optional[float] = None
    cli_duration = getattr(args, "duration", None)
    cli_until = getattr(args, "until", None)
    if cli_duration and cli_until:
        raise ConfigurationError("Specify either --duration (e.g. --5h) or --until, not both.")
    if cli_duration:
        duration_sec = parse_duration(cli_duration, field_name="duration")
    elif cli_until:
        duration_sec = parse_until_timestamp(cli_until)
    elif isinstance(file_cfg.get("schedule"), dict) and file_cfg["schedule"].get("duration"):
        duration_sec = parse_duration(
            str(file_cfg["schedule"]["duration"]), field_name="schedule.duration"
        )

    interval_raw = pick("schedule", "interval", getattr(args, "interval", None), "30s")
    interval_sec = parse_duration(str(interval_raw), field_name="interval")

    heartbeat_raw = pick("schedule", "heartbeat", getattr(args, "heartbeat", None), "60s")
    heartbeat_sec = parse_duration(str(heartbeat_raw), field_name="heartbeat")

    backends_raw = pick("backend", "backends", getattr(args, "backends", None), "all")
    if isinstance(backends_raw, list):
        backends_raw = ",".join(str(x) for x in backends_raw)
    backends = _parse_backend_list(str(backends_raw), bool(getattr(args, "compare_search", False)))

    hint_raw = pick("backend", "location_hint", getattr(args, "location_hint", None), None)
    if isinstance(hint_raw, (list, tuple)) and len(hint_raw) == 2:
        location_hint: Optional[tuple[float, float]] = (float(hint_raw[0]), float(hint_raw[1]))
    else:
        location_hint = _parse_location_hint(str(hint_raw) if hint_raw else None)

    thinking_val = pick("backend", "thinking_budget", getattr(args, "thinking_budget", None), None)
    thinking_budget = int(thinking_val) if thinking_val is not None else None

    use_maps_default = pick("backend", "use_google_maps", None, True)
    use_google_maps = False if getattr(args, "no_maps_grounding", False) else bool(use_maps_default)

    log_level = str(pick("logging", "level", getattr(args, "log_level", None), "INFO")).upper()
    if getattr(args, "verbose", False):
        log_level = "DEBUG"

    output_dir_val = pick(
        "storage",
        "output_dir",
        getattr(args, "output_dir", None),
        str(Path.cwd() / "geofinder_sessions"),
    )

    cfg = AppConfig(
        camera=CameraConfig(
            source=str(pick("camera", "source", getattr(args, "camera", None), "auto")),
            max_probe_index=int(pick("camera", "max_probe_index", getattr(args, "max_probe_index", None), 8)),
            width=pick("camera", "width", getattr(args, "width", None), None),
            height=pick("camera", "height", getattr(args, "height", None), None),
            warmup_frames=int(pick("camera", "warmup_frames", getattr(args, "warmup_frames", None), 3)),
            reconnect_attempts=int(pick("camera", "reconnect_attempts", getattr(args, "reconnect_attempts", None), 5)),
            min_mean_brightness=float(pick("camera", "min_mean_brightness", getattr(args, "min_brightness", None), 4.0)),
            min_scene_change=float(pick("camera", "min_scene_change", getattr(args, "min_scene_change", None), 0.0)),
        ),
        schedule=ScheduleConfig(
            duration_sec=duration_sec,
            interval_sec=interval_sec,
            max_captures=pick("schedule", "max_captures", getattr(args, "max_captures", None), None),
            heartbeat_sec=heartbeat_sec,
        ),
        backend=BackendConfig(
            backends=backends,
            gemini_model=str(pick("backend", "gemini_model", getattr(args, "gemini_model", None), "gemini-2.5-flash")),
            analysis_mode=str(pick("backend", "analysis_mode", getattr(args, "analysis_mode", None), "deep")),  # type: ignore[arg-type]
            use_google_maps=use_google_maps,
            location_hint=location_hint,
            thinking_budget=thinking_budget,
            vision_max_results=int(pick("backend", "vision_max_results", getattr(args, "vision_max_results", None), 5)),
            timeout_sec=float(pick("backend", "timeout_sec", getattr(args, "timeout", None), 45.0)),
            max_retries=int(pick("backend", "max_retries", getattr(args, "max_retries", None), 2)),
            parallel=not bool(getattr(args, "sequential", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
        ),
        storage=StorageConfig(
            output_dir=Path(output_dir_val),
            save_frames=bool(pick("storage", "save_frames", True if getattr(args, "save_frames", False) else None, False)),
            max_saved_frames=int(pick("storage", "max_saved_frames", getattr(args, "max_saved_frames", None), 500)),
            strip_exif=not bool(getattr(args, "keep_exif", False)),
            include_raw_responses=bool(getattr(args, "include_raw", False)),
        ),
        logging=LoggingConfig(
            level=log_level,  # type: ignore[arg-type]
            color_console=not bool(getattr(args, "no_color", False)),
        ),
    )
    cfg.validate()
    return cfg


class _DemoShowcaseBackend(GeoBackend):
    """Curated showcase backend for `geofinder demo` demonstrating the live animated UI."""

    _SCENES = [
        {
            "vision": ("Golden Gate Bridge", "San Francisco", "USA", 37.8199, -122.4783, 0.96, 178.0),
            "gemini": (
                "Golden Gate Bridge",
                "San Francisco, CA",
                "United States",
                37.8199,
                -122.4783,
                0.98,
                540.0,
                ["Golden Gate Bridge Art Deco towers San Francisco"],
                ["Golden Gate Bridge", "Marin Headlands"],
            ),
        },
        {
            "vision": ("Eiffel Tower", "Paris", "France", 48.8584, 2.2945, 0.95, 192.0),
            "gemini": (
                "Eiffel Tower",
                "Paris",
                "France",
                48.8584,
                2.2945,
                0.99,
                495.0,
                ["Eiffel Tower Champ de Mars Paris coordinates"],
                ["Eiffel Tower", "Champ de Mars"],
            ),
        },
        {
            "vision": ("Shibuya Crossing", "Tokyo", "Japan", 35.6595, 139.7004, 0.91, 204.0),
            "gemini": (
                "Shibuya Scramble Crossing",
                "Shibuya, Tokyo",
                "Japan",
                35.6595,
                139.7004,
                0.97,
                615.0,
                ["Shibuya Scramble Crossing QFRONT Tokyo"],
                ["Shibuya Scramble Crossing", "Shibuya Station"],
            ),
        },
    ]

    def __init__(self, kind: str, *, fast: bool = False) -> None:
        self._kind = kind
        self._fast = fast
        self.name = "cloud_vision" if kind == "vision" else "gemini_search"
        self._idx = 0

    def check_credentials(self) -> tuple[bool, str]:
        return True, "Interactive demo mode (no API keys required)"

    def predict(self, frame: CapturedFrame) -> GeoPrediction:
        scene = self._SCENES[self._idx % len(self._SCENES)]
        self._idx += 1
        if not self._fast:
            time.sleep(0.28 if self._kind == "vision" else 0.48)

        if self._kind == "vision":
            loc, reg, ctry, lat, lon, conf, ms = scene["vision"]
            return GeoPrediction(
                backend=self.name,
                location_name=loc,
                region=reg,
                country=ctry,
                coordinates=Coordinates(lat, lon),
                confidence=conf,
                latency_ms=ms,
                best_guess_labels=[loc.lower()],
            )

        loc, reg, ctry, lat, lon, conf, ms, queries, places = scene["gemini"]
        return GeoPrediction(
            backend=self.name,
            location_name=loc,
            region=reg,
            country=ctry,
            coordinates=Coordinates(lat, lon),
            confidence=conf,
            latency_ms=ms,
            search_queries=list(queries),
            maps_places=list(places),
            sources=[
                SearchSource(
                    title=places[0],
                    url=f"https://www.google.com/maps?q={lat:.4f},{lon:.4f}",
                    kind="maps",
                )
            ],
        )


def _cmd_cameras(args: argparse.Namespace) -> int:
    animate, color = _maybe_show_banner(args)
    configure_logging(LoggingConfig(level="DEBUG" if args.verbose else "WARNING"))
    with Spinner(
        f"Scanning camera devices (indices 0..{args.max_probe_index})...",
        animate=animate,
        color=color,
    ) as sp:
        cameras = CameraDiscovery.list_cameras(max_probe_index=args.max_probe_index)
        sp.finish(
            f"Camera scan complete ({len(cameras)} unit(s) found)",
            ok=len(cameras) > 0,
        )

    if not cameras:
        print(f"No readable cameras found across indices 0..{args.max_probe_index}.")
        return 3
    print("\n" + render_cameras_box(cameras, color=color))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    animate, color = _maybe_show_banner(args)
    cfg = _build_app_config(args)
    with Spinner("Running GeoFinder preflight diagnostics...", animate=animate, color=color) as sp:
        checks = run_diagnostics(cfg, probe_cameras=not args.skip_camera_probe)
        fails = sum(1 for c in checks if c.status == "FAIL")
        sp.finish("Preflight diagnostics complete", ok=(fails == 0))
    print("\n" + render_diagnostics_box(checks, color=color))
    return 1 if any(c.status == "FAIL" for c in checks) else 0


def _cmd_run(args: argparse.Namespace) -> int:
    animate, color = _maybe_show_banner(args)
    cfg = _build_app_config(args)
    if args.validate_only:
        checks = run_diagnostics(cfg, probe_cameras=False)
        print("\n" + render_diagnostics_box(checks, color=color))
        return 1 if any(c.status == "FAIL" for c in checks) else 0

    dashboard = (
        LiveDashboard(
            session_id="initializing",
            duration_sec=cfg.schedule.duration_sec,
            interval_sec=cfg.schedule.interval_sec,
            animate=True,
            color=color,
        )
        if animate
        else None
    )
    runner = SessionRunner(cfg, dashboard=dashboard)
    if dashboard is not None:
        dashboard._snap.session_id = runner.session_id
    summary = runner.run()
    print("\n" + render_summary_box(summary, color=color))
    return 0 if summary.state == "COMPLETED" else 1


def _cmd_inspect(args: argparse.Namespace) -> int:
    animate, color = _maybe_show_banner(args)
    cfg = _build_app_config(args)
    target = Path(args.target)
    validator = FrameValidator(
        min_width=cfg.camera.min_frame_width,
        min_height=cfg.camera.min_frame_height,
        min_mean_brightness=cfg.camera.min_mean_brightness,
        strip_exif=cfg.storage.strip_exif,
    )
    source = DirectoryFrameSource(path=target, validator=validator, loop=False)

    fast_cfg = AppConfig(
        camera=cfg.camera,
        schedule=ScheduleConfig(
            duration_sec=cfg.schedule.duration_sec,
            interval_sec=0.001,
            max_captures=cfg.schedule.max_captures,
            heartbeat_sec=cfg.schedule.heartbeat_sec,
        ),
        backend=cfg.backend,
        storage=cfg.storage,
        logging=cfg.logging,
    )
    dashboard = (
        LiveDashboard(
            session_id="inspect",
            duration_sec=None,
            interval_sec=0.001,
            animate=True,
            color=color,
        )
        if animate
        else None
    )
    records: list[CaptureRecord] = []
    runner = SessionRunner(fast_cfg, frame_source=source, on_capture=records.append, dashboard=dashboard)
    if dashboard is not None:
        dashboard._snap.session_id = runner.session_id
    summary = runner.run()
    print("\n" + render_summary_box(summary, color=color))
    return 0 if summary.state == "COMPLETED" else 1


def _cmd_demo(args: argparse.Namespace) -> int:
    animate, color = _maybe_show_banner(args)
    fast = bool(args.fast)
    interval_sec = 0.05 if fast else 1.4
    cfg = AppConfig(
        camera=CameraConfig(source="mock"),
        schedule=ScheduleConfig(
            duration_sec=None,
            interval_sec=interval_sec,
            max_captures=args.frames,
            heartbeat_sec=60.0,
        ),
        backend=BackendConfig(backends=("vision", "gemini"), dry_run=False),
        storage=StorageConfig(output_dir=Path(args.output_dir), save_frames=False),
        logging=LoggingConfig(level="WARNING"),
    )
    validator = FrameValidator()
    source = SyntheticFrameSource(validator=validator, vary_frames=True)
    backends: list[GeoBackend] = [
        _DemoShowcaseBackend("vision", fast=fast),
        _DemoShowcaseBackend("gemini", fast=fast),
    ]
    dashboard = (
        LiveDashboard(
            session_id="demo",
            duration_sec=interval_sec * args.frames,
            interval_sec=interval_sec,
            animate=True,
            color=color,
        )
        if animate
        else None
    )
    runner = SessionRunner(cfg, frame_source=source, backends=backends, dashboard=dashboard)
    if dashboard is not None:
        dashboard._snap.session_id = runner.session_id
    summary = runner.run()
    print("\n" + render_summary_box(summary, color=color))
    return 0 if summary.state == "COMPLETED" else 1


def _cmd_web(args: argparse.Namespace) -> int:
    _maybe_show_banner(args)
    import os

    token = args.access_token or os.getenv("GEOFINDER_WEB_TOKEN")
    cfg = WebServerConfig(
        host=args.host,
        port=args.port,
        base_path=args.base_path,
        public_url=args.public_url,
        gemini_model=args.gemini_model,
        analysis_mode=args.analysis_mode,
        use_google_maps=not args.no_maps_grounding,
        thinking_budget=args.thinking_budget,
        vision_max_results=args.vision_max_results,
        timeout_sec=args.timeout,
        max_retries=args.max_retries,
        rate_limit_per_min=args.rate_limit,
        trust_proxy=args.trust_proxy,
        access_token=token,
        demo_mode=args.demo_mode,
        log_dir=Path(args.log_dir) if args.log_dir else None,
        log_level="DEBUG" if args.verbose else args.log_level,
    )
    serve_forever(cfg)
    return 0


def _add_ui_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plain", action="store_true", help="Disable animations and colors (CI/log-friendly).")
    parser.add_argument("--no-banner", action="store_true", help="Skip the startup splash banner.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")


def _add_shared_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON configuration file.")
    parser.add_argument(
        "-d",
        "--duration",
        default=None,
        help="How long to run (e.g. '5h', '30m', '2h30m', '90s'). Shorthand '--5h' also works. Omit to run until Ctrl+C.",
    )
    parser.add_argument(
        "--until",
        default=None,
        help="ISO-8601 stop timestamp (e.g. '2026-12-12T08:00:00'). Mutually exclusive with --duration.",
    )
    parser.add_argument(
        "-i",
        "--interval",
        default=None,
        help="Capture interval between frames (e.g. '30s', '2m'). Default: 30s.",
    )
    parser.add_argument("--max-captures", type=int, default=None, help="Stop after N capture cycles.")
    parser.add_argument("--heartbeat", default=None, help="Status heartbeat interval (default: 60s).")

    parser.add_argument(
        "-c",
        "--camera",
        default=None,
        help="Camera source: 'auto' (default), device index ('0'), RTSP URL, video/image path, or 'mock'.",
    )
    parser.add_argument("--max-probe-index", type=int, default=None, help="Max camera index to probe (default: 8).")
    parser.add_argument("--width", type=int, default=None, help="Requested capture width.")
    parser.add_argument("--height", type=int, default=None, help="Requested capture height.")
    parser.add_argument("--warmup-frames", type=int, default=None, help="Warmup frames to discard on open (default: 3).")
    parser.add_argument("--reconnect-attempts", type=int, default=None, help="Reconnect attempts on camera drop (default: 5).")
    parser.add_argument(
        "--min-brightness",
        type=float,
        default=None,
        help="Minimum frame brightness 0-255 to reject covered/black frames (default: 4.0).",
    )
    parser.add_argument(
        "--min-scene-change",
        type=float,
        default=None,
        help="Skip unchanged frames below normalized pixel diff 0.0-1.0 (e.g. 0.03 saves API calls).",
    )

    parser.add_argument(
        "--backends",
        default=None,
        help="Comma-separated backends: all (vision,gemini), vision, gemini, gemini-no-search, mock.",
    )
    parser.add_argument(
        "--compare-search",
        action="store_true",
        help="Also run Gemini WITHOUT Google Search/Maps grounding for A/B comparison.",
    )
    parser.add_argument("--gemini-model", default=None, help="Gemini model ID (default: gemini-2.5-flash).")
    parser.add_argument(
        "--analysis-mode",
        default=None,
        choices=["standard", "deep"],
        help="Clue analysis depth: 'deep' (default, inspects architecture/fixtures/outlets/signage) or 'standard'.",
    )
    parser.add_argument(
        "--no-maps-grounding",
        action="store_true",
        help="Disable Google Maps grounding tool (keep Google Search grounding only).",
    )
    parser.add_argument(
        "--location-hint",
        default=None,
        help="Optional 'LAT,LON' retrieval bias passed to Google Maps grounding (e.g. '37.7749,-122.4194').",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Optional Gemini thinking token budget (0-24576).",
    )
    parser.add_argument("--vision-max-results", type=int, default=None, help="Max Cloud Vision landmarks (default: 5).")
    parser.add_argument("--timeout", type=float, default=None, help="Backend request timeout in seconds (default: 45).")
    parser.add_argument("--max-retries", type=int, default=None, help="Retries per transient backend failure (default: 2).")
    parser.add_argument("--sequential", action="store_true", help="Run backends sequentially instead of in parallel.")
    parser.add_argument("--dry-run", action="store_true", help="Run full pipeline without calling external APIs.")

    parser.add_argument("-o", "--output-dir", default=None, help="Directory for session outputs & logs.")
    parser.add_argument("--save-frames", action="store_true", help="Save processed camera snapshots to session/frames/.")
    parser.add_argument("--max-saved-frames", type=int, default=None, help="Max retained snapshots per session (default: 500).")
    parser.add_argument("--keep-exif", action="store_true", help="Do not strip EXIF metadata before API upload.")
    parser.add_argument("--include-raw", action="store_true", help="Include raw API payloads in events.jsonl.")

    parser.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Console log level.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Shorthand for --log-level DEBUG.")
    _add_ui_args(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="geofinder",
        description=(
            "OS-agnostic animated camera geolocation CLI powered by Gemini Search & Maps Grounding "
            "and Google Cloud Vision (e.g. `geofinder --5h --interval 30s`)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"geofinder {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_run = subparsers.add_parser("run", help="Run continuous or timed camera geolocation (default command).")
    _add_shared_run_args(p_run)
    p_run.add_argument("--validate-only", action="store_true", help="Validate config & environment then exit.")
    p_run.set_defaults(func=_cmd_run)

    p_cams = subparsers.add_parser("cameras", help="Discover and probe attached camera units.")
    p_cams.add_argument("--max-probe-index", type=int, default=8, help="Max index to probe (default: 8).")
    p_cams.add_argument("-v", "--verbose", action="store_true", help="Enable debug probe logging.")
    _add_ui_args(p_cams)
    p_cams.set_defaults(func=_cmd_cameras)

    p_doc = subparsers.add_parser("doctor", help="Run full environment, camera, credential, and disk diagnostics.")
    _add_shared_run_args(p_doc)
    p_doc.add_argument("--skip-camera-probe", action="store_true", help="Skip live camera probing.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_ins = subparsers.add_parser("inspect", help="Inspect a single image or directory of images once.")
    p_ins.add_argument("target", type=Path, help="Image file or directory path.")
    _add_shared_run_args(p_ins)
    p_ins.set_defaults(func=_cmd_inspect)

    p_demo = subparsers.add_parser("demo", help="Run an animated live showcase (no camera or API keys needed).")
    p_demo.add_argument("--frames", type=int, default=3, help="Number of showcase scenes (default: 3).")
    p_demo.add_argument("--fast", action="store_true", help="Run demo without animation pacing delays.")
    p_demo.add_argument("-o", "--output-dir", default=str(Path.cwd() / "geofinder_sessions"), help="Output directory.")
    _add_ui_args(p_demo)
    p_demo.set_defaults(func=_cmd_demo)

    p_web = subparsers.add_parser("web", help="Launch the camera-enabled web UI (compatible with geleus.io/geofinder).")
    p_web.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; use 0.0.0.0 in containers).")
    p_web.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    p_web.add_argument("--base-path", default="/geofinder", help="URL subpath mount (default: /geofinder; use '/' for root).")
    p_web.add_argument("--public-url", default="https://geleus.io/geofinder", help="Public URL shown in testing disclaimer.")
    p_web.add_argument("--gemini-model", default="gemini-2.5-flash", help="Gemini model ID (default: gemini-2.5-flash).")
    p_web.add_argument(
        "--analysis-mode",
        default="deep",
        choices=["standard", "deep"],
        help="Default clue analysis depth: 'deep' (micro-clues) or 'standard'.",
    )
    p_web.add_argument("--no-maps-grounding", action="store_true", help="Disable Google Maps grounding tool.")
    p_web.add_argument("--thinking-budget", type=int, default=None, help="Optional Gemini thinking token budget.")
    p_web.add_argument("--vision-max-results", type=int, default=5, help="Max Cloud Vision landmarks.")
    p_web.add_argument("--timeout", type=float, default=45.0, help="Backend request timeout in seconds.")
    p_web.add_argument("--max-retries", type=int, default=2, help="Retries per transient backend failure.")
    p_web.add_argument("--rate-limit", type=int, default=20, help="Max analyze requests per IP per minute (default: 20).")
    p_web.add_argument("--trust-proxy", action="store_true", help="Trust X-Forwarded-For and stripped subpath behind Nginx/Caddy.")
    p_web.add_argument("--access-token", default=None, help="Optional passcode required in X-GeoFinder-Token (or GEOFINDER_WEB_TOKEN).")
    p_web.add_argument("--demo-mode", action="store_true", help="Run web UI with simulated demo responses (no API charges).")
    p_web.add_argument("--log-dir", default=None, help="Optional directory for rotating web server logs.")
    p_web.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Log level.")
    p_web.add_argument("-v", "--verbose", action="store_true", help="Enable DEBUG logging.")
    _add_ui_args(p_web)
    p_web.set_defaults(func=_cmd_web)

    return parser


def _route_default_subcommand(argv: list[str]) -> list[str]:
    if not argv:
        return ["run"]
    first = argv[0]
    if first in SUBCOMMANDS or first in ("-h", "--help", "--version"):
        return argv
    return ["run", *argv]


def main(argv: Optional[list[str]] = None) -> int:
    enable_windows_ansi()
    _load_dotenv()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        routed = _route_default_subcommand(raw_argv)
        normalized = normalize_shorthand_args(routed)
        parser = build_parser()
        args = parser.parse_args(normalized)
        return int(args.func(args))
    except ConfigurationError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return exc.exit_code
    except CameraError as exc:
        print(f"\n[CAMERA ERROR] {exc}", file=sys.stderr)
        return exc.exit_code
    except GeoFinderError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
