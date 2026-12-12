"""Centralized structured & human-readable logging with secret redaction and correlation IDs."""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional

from .config import LoggingConfig

_session_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("session_id", default="-")
_frame_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("frame_id", default="-")

# Patterns matching API keys in query strings, headers, or Google API key prefixes
_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"([?&]key=)[^&\s\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:api_key|apikey|token|secret)\s*[:=]\s*['\"]?)[^\s,'\"&}]+"), r"\1[REDACTED]"),
]


def set_log_context(*, session_id: Optional[str] = None, frame_id: Optional[str] = None) -> None:
    if session_id is not None:
        _session_id_var.set(session_id)
    if frame_id is not None:
        _frame_id_var.set(frame_id)


def redact_secrets(text: str) -> str:
    result = text
    for pattern, replacement in _SECRET_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


class ContextAndRedactionFilter(logging.Filter):
    """Injects session/frame correlation IDs and redacts API keys before log formatting."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.session_id = _session_id_var.get()
        record.frame_id = _frame_id_var.get()

        # Format message cleanly first, then redact any sensitive strings
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_secrets(rendered)
        record.args = ()

        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        return True


class ColorConsoleFormatter(logging.Formatter):
    """Readable terminal formatter with optional ANSI colors on TTY streams."""

    COLORS = {
        logging.DEBUG: "\033[36m",     # Cyan
        logging.INFO: "\033[32m",      # Green
        logging.WARNING: "\033[33m",   # Yellow
        logging.ERROR: "\033[31m",     # Red
        logging.CRITICAL: "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    def __init__(self, use_color: bool = True) -> None:
        super().__init__(
            fmt="%(asctime)s %(levelname)-5s %(message)s",
            datefmt="%H:%M:%S",
        )
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        # Short level names keep console lines scannable; the full context lives in the log files.
        original_level = record.levelname
        record.levelname = {"WARNING": "WARN", "CRITICAL": "CRIT"}.get(original_level, original_level)
        frame_id = getattr(record, "frame_id", "-")
        original_msg = record.msg
        if frame_id and frame_id != "-":
            record.msg = f"[{frame_id}] {original_msg}"
        try:
            formatted = super().format(record)
        finally:
            record.levelname = original_level
            record.msg = original_msg
        if not self.use_color:
            return formatted
        color = self.COLORS.get(record.levelno, "")
        return f"{color}{formatted}{self.RESET}" if color else formatted


class JsonLinesFormatter(logging.Formatter):
    """Structured JSONL log formatter for automated debugging and telemetry."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "session_id": getattr(record, "session_id", "-"),
            "frame_id": getattr(record, "frame_id", "-"),
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "event_data", None)
        if isinstance(extra_data, dict):
            payload["data"] = extra_data
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def _supports_color(stream: Any) -> bool:
    if os.getenv("NO_COLOR"):
        return False
    return bool(hasattr(stream, "isatty") and stream.isatty())


def configure_logging(
    config: LoggingConfig,
    log_dir: Optional[Path] = None,
    *,
    logger_name: str = "geofinder",
    enable_console: bool = True,
) -> logging.Logger:
    """Configure console + rotating text + rotating JSONL loggers cleanly."""
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Close and remove any existing handlers to avoid duplicate lines across runs/tests
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        try:
            existing.close()
        except Exception:
            pass

    ctx_filter = ContextAndRedactionFilter()

    # 1. Console handler (disabled when interactive LiveDashboard owns the terminal)
    if enable_console:
        console = logging.StreamHandler(sys.stderr)
        console.setLevel(getattr(logging, config.level))
        console.addFilter(ctx_filter)
        console.setFormatter(
            ColorConsoleFormatter(use_color=config.color_console and _supports_color(sys.stderr))
        )
        logger.addHandler(console)

    # 2. Optional rotating file handlers
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_level = getattr(logging, config.file_level)

        text_handler = RotatingFileHandler(
            log_dir / "geofinder.log",
            maxBytes=config.max_log_bytes,
            backupCount=config.backup_count,
            encoding="utf-8",
        )
        text_handler.setLevel(file_level)
        text_handler.addFilter(ctx_filter)
        text_handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(session_id)s | %(frame_id)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        logger.addHandler(text_handler)

        if config.json_logs:
            json_handler = RotatingFileHandler(
                log_dir / "geofinder.jsonl",
                maxBytes=config.max_log_bytes,
                backupCount=config.backup_count,
                encoding="utf-8",
            )
            json_handler.setLevel(file_level)
            json_handler.addFilter(ctx_filter)
            json_handler.setFormatter(JsonLinesFormatter())
            logger.addHandler(json_handler)

    return logger


def close_logging(logger_name: str = "geofinder") -> None:
    """Flush and close all handlers cleanly (prevents locked log files on Windows)."""
    logger = logging.getLogger(logger_name)
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        logger.removeHandler(handler)
