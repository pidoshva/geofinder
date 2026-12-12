"""User-friendly animated CLI supporting `geofinder --5h`, `run`, `cameras`, `doctor`, `inspect`, and `demo`."""

from __future__ import annotations

import argparse
import difflib
import json
import os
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
    BOLD,
    CYAN,
    DIM,
    G_BLUE,
    G_RED,
    G_YELLOW,
    WHITE,
    LiveDashboard,
    Spinner,
    enable_windows_ansi,
    play_banner,
    render_cameras_box,
    render_diagnostics_box,
    render_summary_box,
    should_animate,
    should_use_color,
    style,
)
from .web import WebServerConfig, export_static_site, serve_forever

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
        dashboard.set_session_id(runner.session_id)
    summary = runner.run()
    print("\n" + render_summary_box(summary, color=color))
    return 0 if summary.state == "COMPLETED" else 1


def _cmd_inspect(args: argparse.Namespace) -> int:
    animate, color = _maybe_show_banner(args)
    target = Path(args.target)
    if not target.exists():
        raise CameraError(f"No such file or folder: {target}")
    cfg = _build_app_config(args)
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
        dashboard.set_session_id(runner.session_id)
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
        dashboard.set_session_id(runner.session_id)
    summary = runner.run()
    print("\n" + render_summary_box(summary, color=color))
    return 0 if summary.state == "COMPLETED" else 1


def _cmd_web(args: argparse.Namespace) -> int:
    if args.export:
        target = export_static_site(
            Path(args.export), public_url=args.public_url, gemini_model=args.gemini_model
        )
        color = should_use_color()
        print(f"{style('✔', BOLD, G_BLUE, enabled=color)} Wrote {target}")
        print(style("  Static page: visitors use their own API keys, calls go straight to Google.", DIM, enabled=color))
        return 0
    _maybe_show_banner(args)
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


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Wider option column and terminal-aware width so help reads as a table."""

    def __init__(self, prog: str) -> None:
        import shutil

        width = min(100, shutil.get_terminal_size((100, 24)).columns - 2)
        super().__init__(prog, max_help_position=30, width=width)

    def _format_action(self, action: argparse.Action) -> str:
        # Drop argparse's "<command>" header row and list the subcommands directly.
        if isinstance(action, argparse._SubParsersAction):
            return "".join(self._format_action(sub) for sub in action._get_subactions())
        return super()._format_action(action)


def _examples(*lines: str) -> str:
    return "examples:\n" + "\n".join(f"  {line}" if line else "" for line in lines)


def _add_ui_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("display")
    group.add_argument("--plain", action="store_true", help="No animation or color (CI, Docker, log files).")
    group.add_argument("--no-banner", action="store_true", help="Skip the startup banner.")
    group.add_argument("--no-color", action="store_true", help="Disable ANSI colors (also honors NO_COLOR).")


def _add_shared_run_args(parser: argparse.ArgumentParser) -> None:
    sched = parser.add_argument_group("schedule")
    sched.add_argument(
        "-d",
        "--duration",
        default=None,
        metavar="TIME",
        help="How long to run: 90s, 30m, 5h, 2h30m. Shorthand: --5h. Default: until Ctrl+C.",
    )
    sched.add_argument("--until", default=None, metavar="ISO", help="Stop at a timestamp, e.g. 2026-12-12T08:00.")
    sched.add_argument("-i", "--interval", default=None, metavar="TIME", help="Time between captures (default: 30s).")
    sched.add_argument("--max-captures", type=int, default=None, metavar="N", help="Stop after N captures.")
    sched.add_argument("--heartbeat", default=None, metavar="TIME", help="Status log interval (default: 60s).")

    cam = parser.add_argument_group("camera")
    cam.add_argument(
        "-c",
        "--camera",
        default=None,
        metavar="SRC",
        help="auto (default), device index, RTSP URL, video/image path, folder, or mock.",
    )
    cam.add_argument("--max-probe-index", type=int, default=None, metavar="N", help="Highest device index to probe (default: 8).")
    cam.add_argument("--width", type=int, default=None, metavar="PX", help="Requested capture width.")
    cam.add_argument("--height", type=int, default=None, metavar="PX", help="Requested capture height.")
    cam.add_argument("--warmup-frames", type=int, default=None, metavar="N", help="Frames to discard after opening (default: 3).")
    cam.add_argument("--reconnect-attempts", type=int, default=None, metavar="N", help="Reconnects after a camera drop (default: 5).")
    cam.add_argument(
        "--min-brightness",
        type=float,
        default=None,
        metavar="0-255",
        help="Reject darker frames, e.g. a covered lens (default: 4).",
    )
    cam.add_argument(
        "--min-scene-change",
        type=float,
        default=None,
        metavar="0-1",
        help="Skip frames that changed less than this (0.03 saves API calls).",
    )

    be = parser.add_argument_group("analysis")
    be.add_argument(
        "--backends",
        default=None,
        metavar="LIST",
        help="Comma list: vision, gemini, gemini-no-search, mock, or all (default).",
    )
    be.add_argument("--compare-search", action="store_true", help="Also run Gemini without grounding, for A/B.")
    be.add_argument("--gemini-model", default=None, metavar="ID", help="Gemini model (default: gemini-2.5-flash).")
    be.add_argument(
        "--analysis-mode",
        default=None,
        choices=["standard", "deep"],
        help="deep (default) reads fixtures, signage, shadows; standard is faster.",
    )
    be.add_argument("--no-maps-grounding", action="store_true", help="Use Google Search grounding only.")
    be.add_argument("--location-hint", default=None, metavar="LAT,LON", help="Bias Maps grounding near a point.")
    be.add_argument("--thinking-budget", type=int, default=None, metavar="N", help="Gemini thinking tokens (0-24576).")
    be.add_argument("--vision-max-results", type=int, default=None, metavar="N", help="Cloud Vision landmarks to keep (default: 5).")
    be.add_argument("--timeout", type=float, default=None, metavar="SEC", help="Per-request timeout (default: 45).")
    be.add_argument("--max-retries", type=int, default=None, metavar="N", help="Retries on transient errors (default: 2).")
    be.add_argument("--sequential", action="store_true", help="Call backends one at a time instead of in parallel.")
    be.add_argument("--dry-run", action="store_true", help="Run the whole pipeline without calling any API.")

    out = parser.add_argument_group("output")
    out.add_argument("--config", type=Path, default=None, metavar="FILE", help="Load settings from a JSON file.")
    out.add_argument("-o", "--output-dir", default=None, metavar="DIR", help="Where sessions go (default: ./geofinder_sessions).")
    out.add_argument("--save-frames", action="store_true", help="Keep analyzed snapshots in <session>/frames/.")
    out.add_argument("--max-saved-frames", type=int, default=None, metavar="N", help="Snapshot cap per session (default: 500).")
    out.add_argument("--keep-exif", action="store_true", help="Send images with EXIF intact (stripped by default).")
    out.add_argument("--include-raw", action="store_true", help="Store raw API responses in events.jsonl.")
    out.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Console log level.")
    out.add_argument("-v", "--verbose", action="store_true", help="Same as --log-level DEBUG.")
    _add_ui_args(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="geofinder",
        formatter_class=_HelpFormatter,
        description=(
            "Point a camera at the world and find out where it is.\n"
            "Runs Gemini (with Google Search + Maps grounding) and Google Cloud Vision side by side."
        ),
        epilog=_examples(
            "geofinder demo                     # try it, no camera or keys needed",
            "geofinder doctor                   # check keys, cameras, disk",
            "geofinder --2h --interval 30s      # watch the default camera for 2 hours",
            "geofinder inspect ./photos         # geolocate images once",
            "geofinder web --demo-mode          # browser UI at http://127.0.0.1:8080/geofinder/",
            "",
            "Run 'geofinder <command> -h' for a command's options.",
        ),
    )
    parser.add_argument("--version", action="version", version=f"geofinder {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True, metavar="<command>", title="commands")

    p_run = subparsers.add_parser(
        "run",
        help="Watch a camera on a timer (default; 'geofinder --5h' means 'geofinder run --5h')",
        formatter_class=_HelpFormatter,
        usage="geofinder [run] [options]",
        description="Capture frames on an interval and geolocate each one until the time is up or you press Ctrl+C.",
        epilog=_examples(
            "geofinder --5h",
            "geofinder --2h30m --interval 15s --min-scene-change 0.03 --save-frames",
            "geofinder --until 2026-12-12T08:00 --interval 1m",
            "geofinder --interval 30s --compare-search",
            "geofinder run --camera ./images --dry-run",
        ),
    )
    _add_shared_run_args(p_run)
    p_run.add_argument("--validate-only", action="store_true", help="Check the configuration and exit.")
    p_run.set_defaults(func=_cmd_run)

    p_ins = subparsers.add_parser(
        "inspect",
        help="Geolocate one image or a folder of images",
        formatter_class=_HelpFormatter,
        usage="geofinder inspect <image-or-folder> [options]",
        description="Run every image through the backends once and write a session report.",
        epilog=_examples("geofinder inspect photo.jpg", "geofinder inspect ./photos --backends gemini"),
    )
    p_ins.add_argument("target", type=Path, help="Image file or folder.")
    _add_shared_run_args(p_ins)
    p_ins.set_defaults(func=_cmd_inspect)

    p_demo = subparsers.add_parser(
        "demo",
        help="Animated showcase with sample landmarks (no camera or keys)",
        formatter_class=_HelpFormatter,
    )
    p_demo.add_argument("--frames", type=int, default=3, metavar="N", help="Number of sample scenes (default: 3).")
    p_demo.add_argument("--fast", action="store_true", help="Skip the pacing delays.")
    p_demo.add_argument("-o", "--output-dir", default=str(Path.cwd() / "geofinder_sessions"), metavar="DIR", help="Output directory.")
    _add_ui_args(p_demo)
    p_demo.set_defaults(func=_cmd_demo)

    p_doc = subparsers.add_parser(
        "doctor",
        help="Check Python, OpenCV, cameras, API keys, and disk",
        formatter_class=_HelpFormatter,
        usage="geofinder doctor [options]",
        description="Preflight checks. Exits 1 if anything fails, so it works in CI.",
    )
    p_doc.add_argument("--skip-camera-probe", action="store_true", help="Don't open camera devices.")
    _add_shared_run_args(p_doc)
    p_doc.set_defaults(func=_cmd_doctor)

    p_cams = subparsers.add_parser("cameras", help="List cameras attached to this machine", formatter_class=_HelpFormatter)
    p_cams.add_argument("--max-probe-index", type=int, default=8, metavar="N", help="Highest device index to probe (default: 8).")
    p_cams.add_argument("-v", "--verbose", action="store_true", help="Log each probe.")
    _add_ui_args(p_cams)
    p_cams.set_defaults(func=_cmd_cameras)

    p_web = subparsers.add_parser(
        "web",
        help="Serve the browser UI (camera capture, uploads, side-by-side results)",
        formatter_class=_HelpFormatter,
        usage="geofinder web [options]",
        description="Zero-dependency web server for the browser UI. Mounts at --base-path, ready for a reverse proxy.",
        epilog=_examples(
            "geofinder web --demo-mode",
            "geofinder web --base-path / --port 9000",
            "geofinder web --trust-proxy --public-url https://example.com/geofinder --rate-limit 20",
            "geofinder web --export ./site/geofinder   # static page for GitHub Pages etc.",
        ),
    )
    srv = p_web.add_argument_group("server")
    srv.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1; 0.0.0.0 in containers).")
    srv.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    srv.add_argument("--base-path", default="/geofinder", metavar="PATH", help="URL prefix (default: /geofinder; '/' for root).")
    srv.add_argument("--public-url", default="https://geleus.io/geofinder", metavar="URL", help="Public URL shown in the page notice.")
    srv.add_argument("--trust-proxy", action="store_true", help="Trust X-Forwarded-For from Nginx/Caddy.")
    srv.add_argument("--rate-limit", type=int, default=20, metavar="N", help="Analyze requests per IP per minute (default: 20).")
    srv.add_argument("--access-token", default=None, metavar="TOKEN", help="Require a passcode (or set GEOFINDER_WEB_TOKEN).")
    srv.add_argument("--demo-mode", action="store_true", help="Serve canned results; no API calls or charges.")
    srv.add_argument(
        "--export",
        default=None,
        metavar="DIR",
        help="Write a static index.html to DIR instead of serving: it runs in the browser on the visitor's keys.",
    )
    ana = p_web.add_argument_group("analysis")
    ana.add_argument("--gemini-model", default="gemini-2.5-flash", metavar="ID", help="Gemini model (default: gemini-2.5-flash).")
    ana.add_argument("--analysis-mode", default="deep", choices=["standard", "deep"], help="Default analysis depth.")
    ana.add_argument("--no-maps-grounding", action="store_true", help="Use Google Search grounding only.")
    ana.add_argument("--thinking-budget", type=int, default=None, metavar="N", help="Gemini thinking tokens.")
    ana.add_argument("--vision-max-results", type=int, default=5, metavar="N", help="Cloud Vision landmarks to keep.")
    ana.add_argument("--timeout", type=float, default=45.0, metavar="SEC", help="Per-request timeout.")
    ana.add_argument("--max-retries", type=int, default=2, metavar="N", help="Retries on transient errors.")
    logs = p_web.add_argument_group("logging")
    logs.add_argument("--log-dir", default=None, metavar="DIR", help="Write rotating server logs here.")
    logs.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Log level.")
    logs.add_argument("-v", "--verbose", action="store_true", help="Same as --log-level DEBUG.")
    _add_ui_args(p_web)
    p_web.set_defaults(func=_cmd_web)

    return parser


_COMMAND_SUMMARY = [
    ("demo", "Animated showcase, no camera or keys needed"),
    ("doctor", "Check Python, OpenCV, cameras, API keys, disk"),
    ("cameras", "List attached cameras"),
    ("run", "Watch a camera: geofinder --2h --interval 30s"),
    ("inspect", "Geolocate an image or folder: geofinder inspect ./photos"),
    ("web", "Browser UI: geofinder web --demo-mode"),
]


def _print_welcome() -> int:
    """What a bare `geofinder` prints: a short map of the tool instead of silently opening a camera."""
    animate = should_animate()
    color = should_use_color()
    play_banner(animate=animate, color=color)

    def key_state(var: str, alt: str = "") -> str:
        if os.getenv(var) or (alt and os.getenv(alt)):
            return style("● set", G_BLUE, enabled=color)
        return style("○ not set", G_YELLOW, enabled=color)

    print(style("  Commands", BOLD, WHITE, enabled=color))
    for name, text in _COMMAND_SUMMARY:
        print(f"    {style(f'{name:<9}', BOLD, CYAN, enabled=color)} {text}")
    print()
    print(style("  API keys", BOLD, WHITE, enabled=color))
    print(f"    GEMINI_API_KEY               {key_state('GEMINI_API_KEY')}")
    print(
        f"    GOOGLE_CLOUD_VISION_API_KEY  "
        f"{key_state('GOOGLE_CLOUD_VISION_API_KEY', 'GOOGLE_APPLICATION_CREDENTIALS')}"
    )
    print()
    print(style("  Start with 'geofinder demo', or 'geofinder -h' for every option.", DIM, enabled=color))
    return 0


def _route_default_subcommand(argv: list[str]) -> list[str]:
    first = argv[0]
    if first in SUBCOMMANDS or first in ("-h", "--help", "--version"):
        return argv
    if not first.startswith("-"):
        close = difflib.get_close_matches(first, sorted(SUBCOMMANDS), n=1, cutoff=0.6)
        hint = f" Did you mean 'geofinder {close[0]}'?" if close else " Run 'geofinder -h' for the list."
        raise ConfigurationError(f"Unknown command '{first}'.{hint}")
    return ["run", *argv]


def _print_error(label: str, exc: GeoFinderError) -> None:
    color = should_use_color(stream=sys.stderr)
    errors = getattr(exc, "errors", None) or [str(exc)]
    head = style(f"✖ {label}:", BOLD, G_RED, enabled=color)
    if len(errors) == 1:
        first, *rest = str(errors[0]).splitlines()
        print(f"\n{head} {first}", file=sys.stderr)
        for line in rest:
            print(f"  {style(line.strip(), DIM, enabled=color)}", file=sys.stderr)
    else:
        print(f"\n{head}", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)


def main(argv: Optional[list[str]] = None) -> int:
    enable_windows_ansi()
    _load_dotenv()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if not raw_argv:
            return _print_welcome()
        routed = _route_default_subcommand(raw_argv)
        normalized = normalize_shorthand_args(routed)
        parser = build_parser()
        args = parser.parse_args(normalized)
        return int(args.func(args))
    except ConfigurationError as exc:
        _print_error("error", exc)
        return exc.exit_code
    except CameraError as exc:
        _print_error("camera", exc)
        return exc.exit_code
    except GeoFinderError as exc:
        _print_error("error", exc)
        return exc.exit_code
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
