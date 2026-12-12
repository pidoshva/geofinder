"""OS-agnostic threaded web server serving the GeoFinder UI & API under a configurable base path (e.g. /geofinder)."""

from __future__ import annotations

import base64
import email.parser
import email.policy
import hmac
import json
import logging
import os
import platform
import sys
import threading
import time
import urllib.parse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from . import __version__
from .backends import Coordinates, GeoBackend, GeoPrediction, SearchSource, build_backends
from .config import BackendConfig, LoggingConfig
from .exceptions import FrameValidationError
from .logging_setup import configure_logging, redact_secrets, set_log_context
from .scene import CapturedFrame, FrameValidator

logger = logging.getLogger("geofinder.web")

MAX_BODY_BYTES = 15 * 1024 * 1024  # 15 MiB max upload payload
WEB_ASSETS_DIR = Path(__file__).resolve().parent / "web_assets"


def _parse_bool_field(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_multipart_upload(content_type: str, body: bytes) -> dict[str, Any]:
    """Parse multipart/form-data cleanly using stdlib email.parser (Python 3.10–3.13+ compatible)."""
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise ValueError("Request body is not valid multipart/form-data.")

    payload: dict[str, Any] = {}
    image_bytes: Optional[bytes] = None
    filename: Optional[str] = None

    for part in msg.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        if not field_name:
            continue
        part_filename = part.get_filename()
        part_bytes = part.get_payload(decode=True) or b""
        if part_filename or field_name in {"file", "image"}:
            image_bytes = part_bytes
            filename = part_filename or "upload.jpg"
        else:
            payload[field_name] = part_bytes.decode("utf-8", errors="replace").strip()

    if image_bytes is None:
        raise ValueError("Multipart upload missing 'file' or 'image' field.")

    payload["image_bytes"] = image_bytes
    if "source_label" not in payload:
        payload["source_label"] = f"web:upload:{filename}"
    if "compare_search" in payload:
        payload["compare_search"] = _parse_bool_field(payload["compare_search"])
    if "use_google_maps" in payload:
        payload["use_google_maps"] = _parse_bool_field(payload["use_google_maps"], default=True)
    if "demo_mode" in payload:
        payload["demo_mode"] = _parse_bool_field(payload["demo_mode"])
    if "location_hint" in payload and isinstance(payload["location_hint"], str):
        raw_hint = payload["location_hint"].strip()
        if raw_hint:
            parts = [p.strip() for p in raw_hint.split(",")]
            if len(parts) == 2:
                payload["location_hint"] = {"latitude": parts[0], "longitude": parts[1]}
            else:
                try:
                    payload["location_hint"] = json.loads(raw_hint)
                except json.JSONDecodeError:
                    payload["location_hint"] = {"latitude": "invalid", "longitude": "invalid"}
        else:
            payload.pop("location_hint", None)
    return payload


def normalize_base_path(raw: str) -> str:
    """Normalize a URL subpath into '' (root) or '/segment' (leading slash, no trailing slash)."""
    cleaned = (raw or "").strip()
    if not cleaned or cleaned == "/":
        return ""
    if not cleaned.startswith("/"):
        cleaned = "/" + cleaned
    return cleaned.rstrip("/")


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding window rate limiter protecting public deployments."""

    def __init__(self, max_requests: int, window_sec: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> tuple[bool, float]:
        if self.max_requests <= 0:
            return True, 0.0
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry_after = max(0.5, self.window_sec - (now - dq[0]))
                return False, round(retry_after, 1)
            dq.append(now)
            return True, 0.0


@dataclass(frozen=True)
class WebServerConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    base_path: str = "/geofinder"
    public_url: str = "https://geleus.io/geofinder"
    gemini_model: str = "gemini-2.5-flash"
    analysis_mode: str = "deep"
    use_google_maps: bool = True
    thinking_budget: Optional[int] = None
    vision_max_results: int = 5
    timeout_sec: float = 45.0
    max_retries: int = 2
    rate_limit_per_min: int = 20
    trust_proxy: bool = False
    access_token: Optional[str] = None
    demo_mode: bool = False
    log_dir: Optional[Path] = None
    log_level: str = "INFO"


class _WebDemoBackend(GeoBackend):
    """Curated demo backend when web app runs in demo/dry-run mode."""

    def __init__(self, kind: str, *, analysis_mode: str = "deep") -> None:
        self._kind = kind
        self._analysis_mode = analysis_mode
        self.name = "cloud_vision" if kind == "vision" else (
            "gemini_no_search" if kind == "gemini-no-search" else "gemini_search"
        )

    def check_credentials(self) -> tuple[bool, str]:
        return True, "Demo mode enabled (simulated landmark & micro-clue response)"

    def predict(self, frame: CapturedFrame) -> GeoPrediction:
        if self._kind == "vision":
            return GeoPrediction(
                backend=self.name,
                location_name="[Demo] Golden Gate Bridge",
                region="San Francisco",
                country="United States",
                coordinates=Coordinates(37.8199, -122.4783),
                confidence=0.95,
                latency_ms=142.0,
                best_guess_labels=["golden gate bridge san francisco"],
                reasoning=f"Simulated Cloud Vision landmark match on {frame.width}x{frame.height} frame.",
            )
        if self._kind == "gemini-no-search":
            return GeoPrediction(
                backend=self.name,
                location_name="[Demo] Modern North American Apartment Interior (Broad Region)",
                region="Western United States / Canada",
                country="United States / Canada",
                coordinates=None,
                confidence=0.76,
                latency_ms=310.0,
                privacy_scope="broad_region_only",
                visual_cues=["Type B grounded wall outlet", "Drywall + painted MDF baseboard", "Double-hung window sash"],
                clue_breakdown=(
                    {
                        "architecture": ["Modern North American multi-family drywall interior", "Painted MDF baseboard profile"],
                        "fixtures_and_standards": ["NEMA 5-15 (Type B) duplex wall outlet", "Rocker light switch plate", "Double-hung vinyl window sash"],
                        "solar_and_lighting": ["Low-angle warm afternoon light entering window (~22 deg elevation)", "Long interior floor shadow consistent with mid-latitude winter sun"],
                        "environment": ["Broad region estimate only — private interior coordinates withheld"],
                    }
                    if self._analysis_mode == "deep"
                    else {}
                ),
                reasoning="Simulated deep micro-clue apartment style analysis (broad region only; private addresses/coordinates are never pinpointed).",
            )
        return GeoPrediction(
            backend=self.name,
            location_name="[Demo] Golden Gate Bridge",
            region="San Francisco, CA",
            country="United States",
            coordinates=Coordinates(37.8199, -122.4783),
            confidence=0.98,
            latency_ms=420.0,
            privacy_scope="public_place",
            visual_cues=["Art Deco suspension towers", "International Orange steelwork", "Marin Headlands silhouette"],
            clue_breakdown=(
                {
                    "architecture": ["Art Deco stepped steel suspension towers", "International Orange anti-corrosive paint"],
                    "solar_and_lighting": ["Directional westward afternoon sunlight casting crisp east-northeast tower shadows", "Moderate solar elevation (~35 deg) matching northern mid-latitude coast"],
                    "infrastructure": ["Multi-lane suspension bridge deck", "Pedestrian railing and luminaire spacing"],
                    "environment": ["Coastal marine fog layer", "Steep coastal headland terrain (Marin Headlands)"],
                }
                if self._analysis_mode == "deep"
                else {}
            ),
            search_queries=["Golden Gate Bridge Art Deco tower steelwork San Francisco"],
            maps_places=["Golden Gate Bridge", "Marin Headlands"],
            sources=[
                SearchSource(
                    title="Golden Gate Bridge",
                    url="https://www.google.com/maps?q=37.8199,-122.4783",
                    kind="maps",
                    place_id="demo-place-id",
                )
            ],
            reasoning=f"Simulated Gemini Deep Micro-Clue + Search & Maps Grounding result on {frame.width}x{frame.height} frame.",
        )


def _script_json(value: Any) -> str:
    """JSON that is safe to inline inside a <script> element."""
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


def _demo_predictions() -> dict[str, Any]:
    """Canned results for the browser build's demo mode, taken from the server's demo backend."""
    frame = CapturedFrame(
        frame_id="demo",
        image_bytes=b"",
        width=1280,
        height=720,
        mime_type="image/jpeg",
        captured_at="",
        source_label="demo",
        mean_brightness=0.0,
        sha256="",
    )
    out = {
        "vision": _WebDemoBackend("vision").predict(frame),
        "deep": _WebDemoBackend("gemini", analysis_mode="deep").predict(frame),
        "standard": _WebDemoBackend("gemini", analysis_mode="standard").predict(frame),
        "no_search": _WebDemoBackend("gemini-no-search", analysis_mode="deep").predict(frame),
    }
    return {k: v.to_dict(include_raw=False) for k, v in out.items()}


def render_page(
    template: str,
    *,
    mode: str,
    base_path: str,
    public_url: str,
    gemini_model: str,
    demo_mode: bool = False,
    token_required: bool = False,
) -> str:
    from .backends.gemini import GEOLOCATION_PROMPT_DEEP, GEOLOCATION_PROMPT_STANDARD

    browser = mode == "browser"
    prompts = {"deep": GEOLOCATION_PROMPT_DEEP, "standard": GEOLOCATION_PROMPT_STANDARD} if browser else {}
    return (
        template.replace("__APP_VERSION__", __version__)
        .replace("__BASE_PATH__", base_path)
        .replace("__PUBLIC_URL__", public_url)
        .replace("__DEMO_MODE__", "true" if demo_mode else "false")
        .replace("__TOKEN_REQUIRED__", "true" if token_required else "false")
        .replace("__MODE__", "browser" if browser else "server")
        .replace("__GEMINI_MODEL__", gemini_model)
        .replace("__PROMPTS_JSON__", _script_json(prompts))
        .replace("__DEMO_JSON__", _script_json(_demo_predictions() if browser else {}))
    )


def export_static_site(out_dir: Path, *, public_url: str, gemini_model: str) -> Path:
    """Write a self-contained index.html that runs entirely in the browser (for static hosts)."""
    template = (WEB_ASSETS_DIR / "index.html").read_text(encoding="utf-8")
    html = render_page(
        template,
        mode="browser",
        base_path="/",
        public_url=public_url,
        gemini_model=gemini_model,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "index.html"
    target.write_text(html, encoding="utf-8")
    return target


class GeoFinderWebApp:
    """Application state shared across HTTP handler threads."""

    def __init__(self, config: WebServerConfig) -> None:
        self.config = config
        self.base_path = normalize_base_path(config.base_path)
        self.rate_limiter = SlidingWindowRateLimiter(config.rate_limit_per_min, window_sec=60.0)
        self.validator = FrameValidator(
            min_width=64,
            min_height=64,
            min_mean_brightness=4.0,
            strip_exif=True,
        )
        self._frame_counter = 0
        self._counter_lock = threading.Lock()
        self._html_template = (WEB_ASSETS_DIR / "index.html").read_text(encoding="utf-8")

    def next_frame_id(self) -> str:
        with self._counter_lock:
            self._frame_counter += 1
            return f"w{self._frame_counter:06d}"

    def render_index_html(self, *, mode: str = "server") -> bytes:
        return render_page(
            self._html_template,
            mode=mode,
            base_path=self.base_path or "/",
            public_url=self.config.public_url,
            gemini_model=self.config.gemini_model,
            demo_mode=self.config.demo_mode,
            token_required=bool(self.config.access_token),
        ).encode("utf-8")

    def health_payload(self) -> dict[str, Any]:
        backend_cfg = BackendConfig(
            backends=("vision", "gemini"),
            gemini_model=self.config.gemini_model,
            use_google_maps=self.config.use_google_maps,
            thinking_budget=self.config.thinking_budget,
            vision_max_results=self.config.vision_max_results,
            timeout_sec=self.config.timeout_sec,
            max_retries=self.config.max_retries,
            dry_run=self.config.demo_mode,
        )
        backends_status: dict[str, dict[str, Any]] = {}
        for backend in build_backends(backend_cfg):
            ready, detail = backend.check_credentials()
            backends_status[backend.name] = {"ready": ready, "detail": detail}

        return {
            "status": "ok",
            "app": "geofinder",
            "version": __version__,
            "disclaimer": (
                "Testing & experimental prototype for public landmark/location evaluation only. "
                "Do not upload sensitive or personally identifiable content."
            ),
            "base_path": self.base_path or "/",
            "public_url": self.config.public_url,
            "demo_mode": self.config.demo_mode,
            "token_required": bool(self.config.access_token),
            "rate_limit_per_min": self.config.rate_limit_per_min,
            "runtime": {
                "os": platform.system(),
                "python": sys.version.split()[0],
            },
            "backends": backends_status,
            "gemini_model": self.config.gemini_model,
            "google_maps_grounding": self.config.use_google_maps,
        }

    def analyze_image(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        frame_id = self.next_frame_id()
        set_log_context(session_id="web", frame_id=frame_id)

        raw_bytes = payload.get("image_bytes")
        if isinstance(raw_bytes, (bytes, bytearray)):
            image_bytes = bytes(raw_bytes)
        else:
            raw_b64 = payload.get("image_base64")
            if not isinstance(raw_b64, str) or not raw_b64.strip():
                return HTTPStatus.BAD_REQUEST, {
                    "error": "Missing image upload ('file' multipart field, raw image/* body, or 'image_base64' JSON field)."
                }

            # Strip optional data URL prefix: data:image/jpeg;base64,...
            if "," in raw_b64 and raw_b64.strip().startswith("data:"):
                raw_b64 = raw_b64.split(",", 1)[1]

            try:
                image_bytes = base64.b64decode(raw_b64, validate=True)
            except Exception as exc:
                return HTTPStatus.BAD_REQUEST, {"error": f"Invalid base64 image payload: {exc}"}

        try:
            frame = self.validator.validate_and_normalize(
                image_bytes,
                frame_id=frame_id,
                source_label=str(payload.get("source_label") or "web:camera")[:64],
            )
        except FrameValidationError as exc:
            logger.warning("Web frame %s rejected: %s", frame_id, exc)
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "frame_id": frame_id}

        req_backends = payload.get("backends") or ["vision", "gemini"]
        if isinstance(req_backends, str):
            req_backends = [b.strip().lower() for b in req_backends.split(",") if b.strip()]
        valid_set = {"vision", "gemini", "gemini-no-search", "mock"}
        selected = [b for b in req_backends if b in valid_set]
        if not selected:
            return HTTPStatus.BAD_REQUEST, {"error": "No valid backends selected."}

        if payload.get("compare_search") and "gemini" in selected and "gemini-no-search" not in selected:
            selected.append("gemini-no-search")

        use_demo = self.config.demo_mode or bool(payload.get("demo_mode"))
        use_maps = bool(payload.get("use_google_maps", self.config.use_google_maps))
        analysis_mode = str(payload.get("analysis_mode") or self.config.analysis_mode).strip().lower()
        if analysis_mode not in {"standard", "deep"}:
            return HTTPStatus.BAD_REQUEST, {"error": "analysis_mode must be 'standard' or 'deep'."}

        location_hint: Optional[tuple[float, float]] = None
        hint = payload.get("location_hint")
        if isinstance(hint, dict) and hint.get("latitude") is not None and hint.get("longitude") is not None:
            try:
                lat, lon = float(hint["latitude"]), float(hint["longitude"])
                if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                    return HTTPStatus.BAD_REQUEST, {"error": "location_hint coordinates out of range."}
                location_hint = (lat, lon)
            except (TypeError, ValueError):
                return HTTPStatus.BAD_REQUEST, {"error": "location_hint must contain numeric latitude and longitude."}

        backends: list[GeoBackend]
        if use_demo:
            backends = [_WebDemoBackend(k, analysis_mode=analysis_mode) for k in selected]
        else:
            b_cfg = BackendConfig(
                backends=tuple(selected),
                gemini_model=self.config.gemini_model,
                analysis_mode=analysis_mode,  # type: ignore[arg-type]
                use_google_maps=use_maps,
                location_hint=location_hint,
                thinking_budget=self.config.thinking_budget,
                vision_max_results=self.config.vision_max_results,
                timeout_sec=self.config.timeout_sec,
                max_retries=self.config.max_retries,
                parallel=True,
                dry_run=False,
            )
            backends = build_backends(b_cfg)

        t0 = time.perf_counter()
        if len(backends) > 1:
            with ThreadPoolExecutor(max_workers=len(backends)) as pool:
                futures = [pool.submit(b.predict, frame) for b in backends]
                predictions = [f.result() for f in futures]
        else:
            predictions = [backends[0].predict(frame)]
        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        logger.info(
            "Web analyze %s (%dx%d) -> %d backend(s) in %.1fms",
            frame_id,
            frame.width,
            frame.height,
            len(predictions),
            total_ms,
        )

        return HTTPStatus.OK, {
            "frame_id": frame_id,
            "captured_at": frame.captured_at,
            "demo_mode": use_demo,
            "image": {
                "width": frame.width,
                "height": frame.height,
                "mime_type": frame.mime_type,
                "mean_brightness": frame.mean_brightness,
                "exif_stripped": True,
            },
            "total_latency_ms": total_ms,
            "predictions": [p.to_dict(include_raw=False) for p in predictions],
        }

    def _strip_base_path(self, raw_path: str) -> tuple[bool, str]:
        path = urllib.parse.urlsplit(raw_path).path
        base = self.base_path
        if not base:
            return True, path
        if path == base:
            return True, "__REDIRECT_SLASH__"
        if path.startswith(base + "/"):
            return True, path[len(base):]
        if self.config.trust_proxy:
            return True, path
        return False, path

    def _check_access_token(self, headers: dict[str, str]) -> bool:
        expected = self.config.access_token
        if not expected:
            return True
        provided = ""
        for k, v in headers.items():
            if k.lower() == "x-geofinder-token":
                provided = v
                break
        return hmac.compare_digest(provided, expected)

    @staticmethod
    def _security_headers() -> dict[str, str]:
        return {
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "X-Robots-Tag": "noindex, nofollow, noarchive",
            "Cache-Control": "no-store",
        }

    def _json_response(
        self,
        status: int,
        data: dict[str, Any],
        extra_headers: Optional[dict[str, str]] = None,
    ) -> tuple[int, dict[str, str], bytes]:
        body = json.dumps(data, default=str).encode("utf-8")
        headers = self._security_headers()
        headers["Content-Type"] = "application/json; charset=utf-8"
        if extra_headers:
            headers.update(extra_headers)
        return int(status), headers, body

    def dispatch(
        self,
        *,
        method: str,
        raw_path: str,
        headers: Optional[dict[str, str]] = None,
        body: bytes = b"",
        client_ip: str = "127.0.0.1",
    ) -> tuple[int, dict[str, str], bytes]:
        """Pure HTTP request dispatcher decoupled from socket transport for clean testability."""
        hdrs = headers or {}
        upper_method = method.upper()
        clean_path = urllib.parse.urlsplit(raw_path).path

        if upper_method == "GET":
            if clean_path == "/robots.txt":
                out_h = self._security_headers()
                out_h["Content-Type"] = "text/plain; charset=utf-8"
                return int(HTTPStatus.OK), out_h, b"User-agent: *\nDisallow: /\n"

            matched, rel = self._strip_base_path(raw_path)
            if not matched:
                if self.base_path and clean_path == "/":
                    out_h = self._security_headers()
                    out_h["Location"] = self.base_path + "/"
                    return int(HTTPStatus.FOUND), out_h, b""
                return self._json_response(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            if rel == "__REDIRECT_SLASH__":
                out_h = self._security_headers()
                out_h["Location"] = self.base_path + "/"
                return int(HTTPStatus.MOVED_PERMANENTLY), out_h, b""

            if rel in ("/", "/index.html"):
                out_h = self._security_headers()
                out_h["Content-Type"] = "text/html; charset=utf-8"
                return int(HTTPStatus.OK), out_h, self.render_index_html()

            if rel == "/api/health":
                return self._json_response(HTTPStatus.OK, self.health_payload())

            return self._json_response(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {rel}"})

        if upper_method == "POST":
            matched, rel = self._strip_base_path(raw_path)
            if not matched or rel != "/api/analyze":
                return self._json_response(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            if not self._check_access_token(hdrs):
                return self._json_response(
                    HTTPStatus.UNAUTHORIZED,
                    {"error": "Invalid or missing X-GeoFinder-Token header."},
                )

            effective_ip = client_ip
            if self.config.trust_proxy:
                for k, v in hdrs.items():
                    if k.lower() == "x-forwarded-for" and v.strip():
                        effective_ip = v.split(",")[0].strip()
                        break

            allowed, retry_after = self.rate_limiter.allow(effective_ip)
            if not allowed:
                return self._json_response(
                    HTTPStatus.TOO_MANY_REQUESTS,
                    {"error": f"Rate limit exceeded. Retry in {retry_after:.1f}s."},
                    extra_headers={"Retry-After": str(int(retry_after) + 1)},
                )

            if not body:
                return self._json_response(HTTPStatus.BAD_REQUEST, {"error": "Empty request body."})
            if len(body) > MAX_BODY_BYTES:
                return self._json_response(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Payload exceeds max allowed size ({MAX_BODY_BYTES // (1024 * 1024)} MiB)."},
                )

            content_type = ""
            for k, v in hdrs.items():
                if k.lower() == "content-type":
                    content_type = v.strip()
                    break
            ct_lower = content_type.lower()

            try:
                if ct_lower.startswith("multipart/form-data"):
                    payload = _parse_multipart_upload(content_type, body)
                elif ct_lower.startswith("image/"):
                    payload = {
                        "image_bytes": body,
                        "source_label": f"web:raw_upload:{ct_lower.split(';', 1)[0]}",
                    }
                else:
                    payload = json.loads(body.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("JSON root must be an object.")
            except Exception as exc:
                return self._json_response(HTTPStatus.BAD_REQUEST, {"error": f"Invalid upload payload: {exc}"})

            try:
                status, result = self.analyze_image(payload)
                return self._json_response(status, result)
            except Exception as exc:
                logger.exception("Unhandled error in /api/analyze")
                return self._json_response(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": redact_secrets(f"Server error: {exc}")},
                )

        return self._json_response(HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"Method {upper_method} not allowed."})


def _make_handler(app: GeoFinderWebApp) -> type[BaseHTTPRequestHandler]:
    class GeoFinderRequestHandler(BaseHTTPRequestHandler):
        server_version = f"GeoFinder/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:
            logger.debug("HTTP %s - %s", self.address_string(), format % args)

        def _write_response(self, status: int, headers: dict[str, str], body: bytes) -> None:
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self) -> None:
            client_ip = self.client_address[0] if self.client_address else "unknown"
            status, headers, body = app.dispatch(
                method="GET",
                raw_path=self.path,
                headers=dict(self.headers.items()),
                client_ip=client_ip,
            )
            self._write_response(status, headers, body)

        def do_POST(self) -> None:
            try:
                content_len = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                status, headers, body = app._json_response(
                    HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."}
                )
                self._write_response(status, headers, body)
                return

            if content_len > MAX_BODY_BYTES:
                status, headers, body = app._json_response(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Payload exceeds max allowed size ({MAX_BODY_BYTES // (1024 * 1024)} MiB)."},
                )
                self._write_response(status, headers, body)
                return

            raw_body = self.rfile.read(max(0, content_len))
            client_ip = self.client_address[0] if self.client_address else "unknown"
            status, headers, body = app.dispatch(
                method="POST",
                raw_path=self.path,
                headers=dict(self.headers.items()),
                body=raw_body,
                client_ip=client_ip,
            )
            self._write_response(status, headers, body)

    return GeoFinderRequestHandler


def create_web_server(config: WebServerConfig) -> tuple[ThreadingHTTPServer, GeoFinderWebApp]:
    """Create a configured ThreadingHTTPServer ready to serve locally or behind a reverse proxy."""
    configure_logging(
        LoggingConfig(level=config.log_level),  # type: ignore[arg-type]
        log_dir=config.log_dir,
    )
    app = GeoFinderWebApp(config)
    handler_cls = _make_handler(app)
    httpd = ThreadingHTTPServer((config.host, config.port), handler_cls)
    return httpd, app


def serve_forever(config: WebServerConfig) -> None:
    """Start the GeoFinder web server and block until interrupted cleanly."""
    httpd, app = create_web_server(config)
    host, port = httpd.server_address[0], httpd.server_address[1]
    base_suffix = (app.base_path + "/") if app.base_path else "/"
    logger.info(
        "GeoFinder Web UI listening at http://%s:%d%s (public target: %s, demo=%s, rate_limit=%d/min)",
        host,
        port,
        base_suffix,
        config.public_url,
        config.demo_mode,
        config.rate_limit_per_min,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down GeoFinder Web server cleanly...")
    finally:
        httpd.server_close()
