"""OS-agnostic animated terminal UI: splash banner, spinners, live HUD dashboard, and boxed tables."""

from __future__ import annotations

import os
import platform
import re
import shutil
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from . import __version__
from .backends import GeoPrediction
from .duration import format_duration

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

# Google-inspired palette (24-bit truecolor with clean disable switch)
RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
G_BLUE = "\x1b[38;2;66;133;244m"
G_RED = "\x1b[38;2;234;67;53m"
G_YELLOW = "\x1b[38;2;251;188;5m"
G_GREEN = "\x1b[38;2;52;168;83m"
CYAN = "\x1b[38;2;56;189;248m"
SLATE = "\x1b[38;2;148;163;184m"
WHITE = "\x1b[97m"

SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
RADAR_FRAMES = [
    "[●·····]",
    "[·●····]",
    "[··●···]",
    "[···●··]",
    "[····●·]",
    "[·····●]",
    "[····●·]",
    "[···●··]",
    "[··●···]",
    "[·●····]",
]
GLOBE_FRAMES = ["◐", "◓", "◑", "◒"]

LOGO_LINES = [
    "  ██████╗ ███████╗ ██████╗ ███████╗██╗███╗   ██╗██████╗ ███████╗██████╗ ",
    " ██╔════╝ ██╔════╝██╔═══██╗██╔════╝██║████╗  ██║██╔══██╗██╔════╝██╔══██╗",
    " ██║  ███╗█████╗  ██║   ██║█████╗  ██║██╔██╗ ██║██║  ██║█████╗  ██████╔╝",
    " ██║   ██║██╔══╝  ██║   ██║██╔══╝  ██║██║╚██╗██║██║  ██║██╔══╝  ██╔══██╗",
    " ╚██████╔╝███████╗╚██████╔╝██║     ██║██║ ╚████║██████╔╝███████╗██║  ██║",
    "  ╚═════╝ ╚══════╝ ╚═════╝ ╚═╝     ╚═╝╚═╝  ╚═══╝╚═════╝ ╚══════╝╚═╝  ╚═╝",
]


def enable_windows_ansi() -> None:
    """Enable VT100 ANSI escape processing and UTF-8 output safely on Windows consoles."""
    if os.name != "nt":
        return
    # Ensure stdout/stderr can render Unicode box-drawing chars without cp1252 crashes
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
            return
    except Exception:
        pass
    try:
        os.system("")
    except Exception:
        pass


def is_interactive_tty(stream: Any = None) -> bool:
    s = stream if stream is not None else sys.stdout
    return bool(hasattr(s, "isatty") and s.isatty())


def should_use_color(*, no_color: bool = False, stream: Any = None) -> bool:
    if no_color or os.getenv("NO_COLOR"):
        return False
    return is_interactive_tty(stream)


def should_animate(*, plain: bool = False, stream: Any = None) -> bool:
    if plain or os.getenv("CI") or os.getenv("GEOFINDER_PLAIN"):
        return False
    return is_interactive_tty(stream)


def visible_len(text: str) -> int:
    return len(_ANSI_ESCAPE_RE.sub("", text))


def truncate_visible(text: str, max_width: int) -> str:
    """Truncate text containing ANSI escapes to at most `max_width` visible characters."""
    if max_width <= 0:
        return ""
    if visible_len(text) <= max_width:
        return text

    out: list[str] = []
    vis = 0
    idx = 0
    n = len(text)
    limit = max(1, max_width - 1)
    while idx < n and vis < limit:
        if text[idx] == "\x1b":
            m = _ANSI_ESCAPE_RE.match(text, idx)
            if m:
                out.append(m.group(0))
                idx = m.end()
                continue
        out.append(text[idx])
        vis += 1
        idx += 1
    out.append("…")
    if "\x1b[" in text:
        out.append(RESET)
    return "".join(out)


def pad_visible(text: str, width: int) -> str:
    clipped = truncate_visible(text, width)
    pad = max(0, width - visible_len(clipped))
    return clipped + (" " * pad)


def style(text: str, *codes: str, enabled: bool = True) -> str:
    if not enabled or not codes:
        return text
    return "".join(codes) + text + RESET


def colorize_logo_line(line: str, enabled: bool = True) -> str:
    """Paint the banner across Google's signature 4-color gradient."""
    if not enabled:
        return line
    palette = [G_BLUE, G_BLUE, G_RED, G_YELLOW, G_GREEN, CYAN]
    chunk = max(1, len(line) // len(palette))
    parts: list[str] = []
    for i, color in enumerate(palette):
        start = i * chunk
        end = len(line) if i == len(palette) - 1 else (i + 1) * chunk
        parts.append(f"{BOLD}{color}{line[start:end]}{RESET}")
    return "".join(parts)


def render_progress_bar(fraction: float, width: int = 22, *, color: bool = True) -> str:
    clamped = max(0.0, min(1.0, fraction))
    filled = int(round(clamped * width))
    empty = width - filled
    bar = ("█" * filled) + ("░" * empty)
    if not color:
        return f"[{bar}]"
    return f"{SLATE}[{RESET}{G_BLUE}{'█' * filled}{RESET}{DIM}{'░' * empty}{RESET}{SLATE}]{RESET}"


def render_confidence_bar(confidence: Optional[float], *, color: bool = True) -> str:
    if confidence is None:
        return style("·····  - ", DIM, enabled=color)
    clamped = max(0.0, min(1.0, confidence))
    filled = int(round(clamped * 5))
    empty = 5 - filled
    pct = f"{int(round(clamped * 100)):3d}%"
    bar = ("█" * filled) + ("░" * empty)
    if not color:
        return f"{bar} {pct}"
    bar_color = G_GREEN if clamped >= 0.75 else (G_YELLOW if clamped >= 0.45 else G_RED)
    return f"{bar_color}{bar}{RESET} {pct}"


def box_width(width: Optional[int] = None) -> int:
    """Box width that fits the terminal: 68-108 columns, never wider than the window."""
    term_w = shutil.get_terminal_size((96, 24)).columns
    return min(width or max(68, min(term_w - 2, 108)), max(48, term_w - 1))


def wrap_visible(text: str, width: int, *, indent: int = 0) -> list[str]:
    """Word-wrap plain text to `width` columns; continuation lines get `indent` spaces."""
    import textwrap

    if width <= indent + 8 or len(text) <= width:
        return [text]
    lines = textwrap.wrap(text, width=width, subsequent_indent=" " * indent, break_on_hyphens=False)
    return lines or [text]


def render_box(
    title: str,
    body_lines: list[str],
    *,
    footer: str = "",
    width: Optional[int] = None,
    color: bool = True,
) -> str:
    box_w = box_width(width)
    inner_w = box_w - 4

    border = (lambda s: style(s, G_BLUE, enabled=color))
    top_title = f" {title} " if title else ""
    top_fill = max(1, box_w - 3 - visible_len(top_title))
    top = border("╭─") + top_title + border("─" * top_fill + "╮")

    lines = [top]
    for raw in body_lines:
        if raw.startswith("__SEP__"):
            label = raw[len("__SEP__"):].strip()
            if label:
                tag = f" {style(label, BOLD, CYAN, enabled=color)} "
                fill = max(1, box_w - 3 - visible_len(tag))
                lines.append(border("├─") + tag + border("─" * fill + "┤"))
            else:
                lines.append(border("├" + "─" * (box_w - 2) + "┤"))
        else:
            content = pad_visible(raw, inner_w)
            lines.append(f"{border('│')} {content} {border('│')}")

    if footer:
        foot_tag = f" {footer} "
        foot_fill = max(1, box_w - 3 - visible_len(foot_tag))
        bottom = border("╰─") + foot_tag + border("─" * foot_fill + "╯")
    else:
        bottom = border("╰" + "─" * (box_w - 2) + "╯")
    lines.append(bottom)
    return "\n".join(lines)


def play_banner(*, animate: bool = True, color: bool = True, stream: Any = None) -> None:
    """Display the GeoFinder splash banner with a snappy animated reveal on interactive TTYs."""
    enable_windows_ansi()
    out = stream if stream is not None else sys.stdout

    if animate:
        for line in LOGO_LINES:
            out.write(colorize_logo_line(line, enabled=color) + "\n")
            out.flush()
            time.sleep(0.035)
    else:
        for line in LOGO_LINES:
            out.write(colorize_logo_line(line, enabled=color) + "\n")

    subtitle = (
        f"  {style('v' + __version__, BOLD, WHITE, enabled=color)}  "
        f"{style('│', SLATE, enabled=color)}  "
        f"{style('Gemini Search & Maps Grounding', BOLD, G_BLUE, enabled=color)} "
        f"{style('+', SLATE, enabled=color)} "
        f"{style('Google Cloud Vision', BOLD, G_GREEN, enabled=color)}  "
        f"{style('│', SLATE, enabled=color)}  "
        f"{style(platform.system(), G_YELLOW, enabled=color)}"
    )
    out.write(subtitle + "\n\n")
    out.flush()


class Spinner:
    """Smooth threaded terminal spinner for camera discovery and preflight checks."""

    def __init__(self, message: str, *, animate: bool = True, color: bool = True, stream: Any = None) -> None:
        self._message = message
        self._animate = animate
        self._color = color
        self._stream = stream if stream is not None else sys.stdout
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        idx = 0
        while not self._stop.is_set():
            spin = SPINNER_FRAMES[idx % len(SPINNER_FRAMES)]
            radar = RADAR_FRAMES[idx % len(RADAR_FRAMES)]
            line = (
                f"\r  {style(spin, BOLD, G_BLUE, enabled=self._color)} "
                f"{style(radar, CYAN, enabled=self._color)} {self._message}   "
            )
            self._stream.write(line)
            self._stream.flush()
            idx += 1
            self._stop.wait(0.08)

    def __enter__(self) -> "Spinner":
        enable_windows_ansi()
        if self._animate:
            self._stream.write("\x1b[?25l")
            self._stream.flush()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def finish(self, final_message: str, *, ok: bool = True) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        if self._animate:
            icon = style("✔", BOLD, G_GREEN, enabled=self._color) if ok else style("✖", BOLD, G_RED, enabled=self._color)
            self._stream.write(f"\r\x1b[2K  {icon} {final_message}\n\x1b[?25h")
            self._stream.flush()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        if self._animate:
            self._stream.write("\r\x1b[2K\x1b[?25h")
            self._stream.flush()


@dataclass
class _DashboardSnapshot:
    status: str = "INITIALIZING"
    source_label: str = "auto"
    session_id: str = "-"
    log_path: str = "-"
    duration_sec: Optional[float] = None
    interval_sec: float = 30.0
    started_mono: float = 0.0
    next_capture_mono: float = 0.0
    processed: int = 0
    skipped: int = 0
    errors: int = 0
    search_queries: int = 0
    maps_hits: int = 0


class LiveDashboard:
    """Real-time 10 FPS animated terminal HUD rendered safely in-place on TTYs."""

    def __init__(
        self,
        *,
        session_id: str,
        duration_sec: Optional[float],
        interval_sec: float,
        log_path: str = "",
        animate: bool = True,
        color: bool = True,
        stream: Any = None,
    ) -> None:
        self._animate = animate
        self._color = color
        self._stream = stream if stream is not None else sys.stdout
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_line_count = 0
        self._tick = 0

        now = time.monotonic()
        self._snap = _DashboardSnapshot(
            session_id=session_id,
            duration_sec=duration_sec,
            interval_sec=interval_sec,
            log_path=log_path,
            started_mono=now,
            next_capture_mono=now,
        )
        self._latest_preds: dict[str, GeoPrediction] = {}
        self._activity: deque[str] = deque(maxlen=4)

    def set_session_id(self, session_id: str) -> None:
        with self._lock:
            self._snap.session_id = session_id

    def start(self) -> None:
        enable_windows_ansi()
        with self._lock:
            self._snap.started_mono = time.monotonic()
        if not self._animate:
            return
        self._stream.write("\x1b[?25l")
        self._stream.flush()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._animate:
            self._render_once()
            self._stream.write("\n\x1b[?25h")
            self._stream.flush()

    def __enter__(self) -> "LiveDashboard":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def update_status(
        self,
        status: str,
        *,
        source_label: Optional[str] = None,
        next_capture_in: Optional[float] = None,
        log_path: Optional[str] = None,
    ) -> None:
        with self._lock:
            self._snap.status = status
            if source_label is not None:
                self._snap.source_label = source_label
            if next_capture_in is not None:
                self._snap.next_capture_mono = time.monotonic() + max(0.0, next_capture_in)
            if log_path is not None:
                self._snap.log_path = log_path

    def record_capture(self, record: Any) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            if record.skipped:
                if record.skip_reason == "unchanged_scene":
                    self._snap.skipped += 1
                    diff_s = f"{record.scene_diff:.4f}" if record.scene_diff is not None else "-"
                    self._activity.appendleft(
                        f"{style(ts, DIM, enabled=self._color)} "
                        f"{style('○', G_YELLOW, enabled=self._color)} {record.frame_id}  "
                        f"Skipped static frame (diff={diff_s})"
                    )
                else:
                    self._snap.errors += 1
                    self._activity.appendleft(
                        f"{style(ts, DIM, enabled=self._color)} "
                        f"{style('✖', G_RED, enabled=self._color)} {record.frame_id}  "
                        f"{record.skip_reason}: {record.error or ''}"
                    )
                return

            self._snap.processed += 1
            best_loc = "(no landmark identified)"
            max_lat = 0.0
            for pred in record.predictions:
                self._latest_preds[pred.backend] = pred
                self._snap.search_queries += len(pred.search_queries)
                self._snap.maps_hits += len(pred.maps_places)
                max_lat = max(max_lat, pred.latency_ms)
                if pred.error:
                    self._snap.errors += 1
                elif pred.location_name:
                    best_loc = pred.display_location

            self._activity.appendleft(
                f"{style(ts, DIM, enabled=self._color)} "
                f"{style('✔', G_GREEN, enabled=self._color)} {record.frame_id}  "
                f"{best_loc}  {style(f'· {len(record.predictions)} backends · {max_lat:.0f}ms', DIM, enabled=self._color)}"
            )

    def _build_frame(self) -> str:
        with self._lock:
            snap = self._snap
            preds = dict(self._latest_preds)
            activity = list(self._activity)
            tick = self._tick

        now = time.monotonic()
        elapsed = max(0.0, now - snap.started_mono)
        spin = SPINNER_FRAMES[tick % len(SPINNER_FRAMES)]
        radar = RADAR_FRAMES[tick % len(RADAR_FRAMES)]
        globe = GLOBE_FRAMES[(tick // 2) % len(GLOBE_FRAMES)]

        status_color = {
            "SCANNING": G_BLUE,
            "ANALYZING": G_YELLOW,
            "WAITING": G_GREEN,
            "STOPPING": G_RED,
            "COMPLETED": G_GREEN,
            "FAILED": G_RED,
        }.get(snap.status, CYAN)

        title = (
            f"{style(globe, BOLD, G_BLUE, enabled=self._color)} "
            f"{style('GEOFINDER', BOLD, WHITE, enabled=self._color)} "
            f"{style(snap.session_id, DIM, enabled=self._color)}"
        )

        # Schedule row
        finished = snap.status in ("COMPLETED", "FAILED")
        if snap.duration_sec is not None and snap.duration_sec > 0 and not finished:
            frac = min(1.0, elapsed / snap.duration_sec)
            rem = max(0.0, snap.duration_sec - elapsed)
            bar = render_progress_bar(frac, width=22, color=self._color)
            sched_line = (
                f"{style('Schedule', BOLD, SLATE, enabled=self._color)}  {bar} "
                f"{frac * 100:5.1f}% │ Elapsed {format_duration(elapsed)} │ Left {format_duration(rem)}"
            )
        elif finished:
            done = 1.0 if snap.status == "COMPLETED" else min(1.0, elapsed / snap.duration_sec) if snap.duration_sec else 0.0
            bar = render_progress_bar(done, width=22, color=self._color)
            sched_line = (
                f"{style('Schedule', BOLD, SLATE, enabled=self._color)}  {bar} "
                f"{done * 100:5.1f}% │ Ran {format_duration(elapsed)}"
            )
        else:
            pulse = style("● LIVE", BOLD, G_GREEN, enabled=self._color)
            sched_line = (
                f"{style('Schedule', BOLD, SLATE, enabled=self._color)}  {pulse}  "
                f"Indefinite mode │ Uptime {format_duration(elapsed)}"
            )

        # Countdown row
        rem_next = max(0.0, snap.next_capture_mono - now)
        if snap.status == "WAITING" and snap.interval_sec > 0:
            wait_frac = 1.0 - min(1.0, rem_next / snap.interval_sec)
            cd_bar = render_progress_bar(wait_frac, width=16, color=self._color)
            cycle_line = f"{style('Cycle   ', BOLD, SLATE, enabled=self._color)}  Next capture in {rem_next:4.1f}s  {cd_bar}"
        elif snap.status in ("COMPLETED", "FAILED", "STOPPING"):
            msg = {
                "COMPLETED": "Session completed cleanly.",
                "STOPPING": "Stopping gracefully...",
                "FAILED": "Session stopped due to error.",
            }[snap.status]
            cycle_line = f"{style('Cycle   ', BOLD, SLATE, enabled=self._color)}  {style(msg, status_color, enabled=self._color)}"
        else:
            cycle_line = (
                f"{style('Cycle   ', BOLD, SLATE, enabled=self._color)}  "
                f"{style(spin + ' ' + radar, CYAN, enabled=self._color)}  {snap.status.title()} frame..."
            )

        status_line = (
            f"{style('Status  ', BOLD, SLATE, enabled=self._color)}  "
            f"{style('● ' + snap.status, BOLD, status_color, enabled=self._color)}  "
            f"{style('│', SLATE, enabled=self._color)}  Source: {style(snap.source_label, WHITE, enabled=self._color)}"
        )
        metrics_line = (
            f"{style('Metrics ', BOLD, SLATE, enabled=self._color)}  "
            f"Processed {style(str(snap.processed), BOLD, G_GREEN, enabled=self._color)} │ "
            f"Skipped {style(str(snap.skipped), BOLD, G_YELLOW, enabled=self._color)} │ "
            f"Errors {style(str(snap.errors), BOLD, G_RED if snap.errors else G_GREEN, enabled=self._color)} │ "
            f"Search Q {style(str(snap.search_queries), BOLD, G_BLUE, enabled=self._color)} │ "
            f"Maps {style(str(snap.maps_hits), BOLD, CYAN, enabled=self._color)}"
        )

        body = [status_line, sched_line, cycle_line, metrics_line, "__SEP__Latest Detections"]

        if not preds:
            body.append(style("  Waiting for first geolocation result...", DIM, enabled=self._color))
        else:
            inner_w = box_width() - 4
            # dot, name, coords, confidence and latency take ~56 columns; the location gets the rest
            loc_w = max(14, min(48, inner_w - 55))
            for name, pred in preds.items():
                dot = style("●", G_GREEN if pred.ok else G_RED, enabled=self._color)
                coord_s = (
                    f"{pred.coordinates.latitude:7.4f},{pred.coordinates.longitude:8.4f}"
                    if pred.coordinates
                    else "        -       "
                )
                conf_s = render_confidence_bar(pred.confidence, color=self._color)
                loc_s = truncate_visible(pred.display_location, loc_w)
                body.append(
                    f"{dot} {pad_visible(style(name, BOLD, WHITE, enabled=self._color), 14)} "
                    f"{pad_visible(loc_s, loc_w)} {style(coord_s, SLATE, enabled=self._color)} "
                    f"{conf_s} {pred.latency_ms:4.0f}ms"
                )
                meta_bits: list[str] = []
                if pred.search_queries:
                    meta_bits.append(f"Search: {pred.search_queries[0]!r}")
                if pred.maps_places:
                    meta_bits.append(f"Maps: {', '.join(pred.maps_places[:2])}")
                if meta_bits:
                    body.append(style("    ↳ " + " │ ".join(meta_bits), DIM, enabled=self._color))

        body.append("__SEP__Live Activity")
        if not activity:
            body.append(style("  Session started; awaiting frames...", DIM, enabled=self._color))
        else:
            body.extend(activity)

        footer_bits = [] if snap.status in ("COMPLETED", "FAILED") else ["Ctrl+C to stop"]
        if snap.log_path:
            footer_bits.append(f"log: {Path(snap.log_path).name}")
        footer = style("  │  ".join(footer_bits), DIM, enabled=self._color) if footer_bits else ""

        return render_box(title, body, footer=footer, color=self._color)

    def _render_once(self) -> None:
        frame_text = self._build_frame()
        lines = frame_text.splitlines()
        buf: list[str] = []
        if self._last_line_count > 0:
            buf.append(f"\x1b[{self._last_line_count}F")
        for line in lines:
            buf.append(f"\x1b[2K{line}\n")
        # Clear any leftover lines if frame shrank
        if self._last_line_count > len(lines):
            for _ in range(self._last_line_count - len(lines)):
                buf.append("\x1b[2K\n")
            buf.append(f"\x1b[{self._last_line_count - len(lines)}F")
        self._last_line_count = len(lines)
        self._stream.write("".join(buf))
        self._stream.flush()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._tick += 1
            try:
                self._render_once()
            except Exception:
                pass
            self._stop.wait(0.1)


def render_diagnostics_box(checks: list[Any], *, color: bool = True) -> str:
    body: list[str] = []
    name_w = max([22] + [len(c.name) + 1 for c in checks])
    detail_w = box_width() - 4 - 8 - name_w - 1
    for chk in checks:
        if chk.status == "PASS":
            badge = style("● PASS", BOLD, G_GREEN, enabled=color)
        elif chk.status == "WARN":
            badge = style("▲ WARN", BOLD, G_YELLOW, enabled=color)
        else:
            badge = style("✖ FAIL", BOLD, G_RED, enabled=color)
        detail_lines = wrap_visible(chk.detail, detail_w)
        body.append(f"{badge}  {pad_visible(style(chk.name, BOLD, WHITE, enabled=color), name_w)} {detail_lines[0]}")
        for extra in detail_lines[1:]:
            body.append(" " * (8 + name_w + 1) + style(extra, DIM, enabled=color))

    fails = sum(1 for c in checks if c.status == "FAIL")
    warns = sum(1 for c in checks if c.status == "WARN")
    summary = (
        style("All checks healthy", G_GREEN, enabled=color)
        if fails == 0 and warns == 0
        else f"{fails} failed · {warns} warning{'s' if warns != 1 else ''}"
    )
    return render_box(
        style("PREFLIGHT CHECKS", BOLD, WHITE, enabled=color),
        body,
        footer=summary,
        color=color,
    )


def render_cameras_box(cameras: list[Any], *, color: bool = True) -> str:
    body: list[str] = []
    for cam in cameras:
        fps_str = f"{cam.fps:.1f} FPS" if cam.fps else "auto FPS"
        body.append(
            f"{style('●', BOLD, G_GREEN, enabled=color)} "
            f"{style(f'Camera #{cam.index}', BOLD, WHITE, enabled=color)}  │  "
            f"{pad_visible(cam.backend_name, 14)} │  "
            f"{cam.width}x{cam.height}  │  {fps_str}"
        )
    return render_box(
        style("CAMERAS", BOLD, WHITE, enabled=color),
        body,
        footer=f"{len(cameras)} ready · use --camera <index>",
        color=color,
    )


def _display_path(path: str) -> str:
    """Show a path relative to the working directory when it lives under it."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        home = str(Path.home())
        return "~" + path[len(home):] if path.startswith(home) else path


def render_summary_box(summary: Any, *, color: bool = True) -> str:
    ok = summary.state == "COMPLETED"
    state_color = G_GREEN if ok else G_RED
    reason = str(summary.stop_reason or "-").replace("_", " ")
    sep = style("│", SLATE, enabled=color)
    label = lambda t: style(f"{t:<8}", BOLD, SLATE, enabled=color)  # noqa: E731

    capture_bits = [
        f"{style(str(summary.captures_processed), BOLD, G_GREEN, enabled=color)} analyzed",
        f"{summary.captures_attempted} attempted",
    ]
    if summary.captures_skipped_scene:
        capture_bits.append(f"{summary.captures_skipped_scene} unchanged")
    if summary.frame_validation_errors:
        capture_bits.append(style(f"{summary.frame_validation_errors} invalid", G_YELLOW, enabled=color))
    if summary.camera_errors:
        capture_bits.append(style(f"{summary.camera_errors} camera errors", G_RED, enabled=color))

    body = [
        f"{label('State')}  {style('● ' + summary.state, BOLD, state_color, enabled=color)}  "
        f"{sep}  {reason}  {sep}  {format_duration(summary.elapsed_sec)}",
        f"{label('Frames')}  " + f"  {sep}  ".join(capture_bits),
        f"{label('Saved')}  {style(_display_path(summary.session_dir), WHITE, enabled=color)}",
    ]

    if summary.per_backend:
        body.append("__SEP__Backends")
        for name, st in summary.per_backend.items():
            avg_lat = f"{st['avg_latency_ms']:.0f}ms" if st["avg_latency_ms"] is not None else "-"
            hit_color = G_GREEN if st["identified"] else SLATE
            hits = f"{st['identified']}/{st['calls']}"
            extras = []
            if st["total_search_queries"]:
                extras.append(f"{st['total_search_queries']} searches")
            if st.get("total_maps_hits", 0):
                extras.append(f"{st['total_maps_hits']} maps")
            if st["errors"]:
                extras.append(style(f"{st['errors']} errors", G_RED, enabled=color))
            body.append(
                f"{style('●', G_GREEN if not st['errors'] else G_RED, enabled=color)} "
                f"{pad_visible(style(name, BOLD, WHITE, enabled=color), 18)}"
                f"{style(hits, BOLD, hit_color, enabled=color)} found  "
                f"{sep} avg {avg_lat:>6}  {sep} "
                f"{pad_visible(', '.join(extras) or '-', 22)} {sep} "
                f"{style(str(st['last_location'] or '-'), DIM, enabled=color)}"
            )

    return render_box(
        style(f"SESSION {summary.session_id}", BOLD, WHITE, enabled=color),
        body,
        footer=style("results.csv · events.jsonl · summary.json", DIM, enabled=color),
        color=color,
    )
