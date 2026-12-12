<div align="center">

```text
  ██████╗ ███████╗ ██████╗ ███████╗██╗███╗   ██╗██████╗ ███████╗██████╗
 ██╔════╝ ██╔════╝██╔═══██╗██╔════╝██║████╗  ██║██╔══██╗██╔════╝██╔══██╗
 ██║  ███╗█████╗  ██║   ██║█████╗  ██║██╔██╗ ██║██║  ██║█████╗  ██████╔╝
 ██║   ██║██╔══╝  ██║   ██║██╔══╝  ██║██║╚██╗██║██║  ██║██╔══╝  ██╔══██╗
 ╚██████╔╝███████╗╚██████╔╝██║     ██║██║ ╚████║██████╔╝███████╗██║  ██║
  ╚═════╝ ╚══════╝ ╚═════╝ ╚═╝     ╚═╝╚═╝  ╚═══╝╚═════╝ ╚══════╝╚═╝  ╚═╝
```

### OS-Agnostic Animated Camera Geolocation CLI & Web Tool

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-4285F4?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/OS-macOS%20%7C%20Linux%20%7C%20Windows-34A853?style=for-the-badge)](#installation)
[![Google Gemini](https://img.shields.io/badge/Gemini-Maps%20%26%20Search%20Grounding-EA4335?style=for-the-badge&logo=google&logoColor=white)](https://cloud.google.com/)
[![Cloud Vision](https://img.shields.io/badge/Google%20Cloud-Vision%20API-FBBC05?style=for-the-badge&logo=googlecloud&logoColor=black)](https://cloud.google.com/vision)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=for-the-badge)](LICENSE)

*Auto-discovers any attached camera, validates every frame, runs **Gemini (Google Search + Google Maps Grounding)** and **Google Cloud Vision** side-by-side, and logs everything with enterprise-grade resilience.*

</div>

> **Testing & Experimental Disclaimer**
>
> **GeoFinder** (including the web deployment at [`https://geleus.io/geofinder`](https://geleus.io/geofinder)) is an **experimental testing and benchmarking utility** built to evaluate Google Cloud Vision and Gemini Search & Maps Grounding on *public landmarks and locations*. If you found this repository or live endpoint accidentally, please treat it as a developer test sandbox—not a production service. Do not upload private, sensitive, or personally identifiable content. EXIF metadata is stripped before API analysis, search engine indexing is disabled (`noindex, nofollow`), and web endpoints are rate-limited.

---

## Live Terminal Preview

```text
╭─ ◐ GEOFINDER LIVE session_20261211_191500_a1b2c3 ─────────────────────────────────────────────╮
│ Status    ● WAITING  │  Source: camera:0(AVFOUNDATION)                                        │
│ Schedule  [█████████░░░░░░░░░░░░░]  41.2%  │  Elapsed 2h3m36s  │  Left 2h56m24s               │
│ Cycle     Next capture in 14.2s  [██████████░░░░░░]                                           │
│ Metrics   Processed 18  │  Skipped 42  │  Errors 0  │  Search Q 24  │  Maps 19                │
├─ Latest Detections ───────────────────────────────────────────────────────────────────────────┤
│ ● cloud_vision     Golden Gate Bridge            37.8199,-122.4783  █████ 96%  178ms          │
│ ● gemini_search    Golden Gate Bridge, SF, USA   37.8199,-122.4783  █████ 98%  540ms          │
│     ↳ Search: 'Golden Gate Bridge Art Deco towers San Francisco' │ Maps: Golden Gate Bridge   │
├─ Live Activity ───────────────────────────────────────────────────────────────────────────────┤
│ 19:15:10 ✔ f000018  Golden Gate Bridge, San Francisco, USA (2 backend(s), 540ms)              │
│ 19:14:40 ○ f000017  Skipped static frame (diff=0.0041)                                        │
╰─ Ctrl+C to stop gracefully  │  Logs: geofinder.log ───────────────────────────────────────────╯
```

Try it immediately in 5 seconds with **zero API keys or camera required**:
```bash
geofinder demo
```

---

## Powered by Google Cloud & Gemini Grounding

| Capability | Google Technology | What GeoFinder Does |
| :--- | :--- | :--- |
| **Deep Micro-Clue + Web Grounding** | **Unified Gemini SDK (`google-genai`)** (`gemini-2.5-flash` / configurable) + **Google Search Grounding** | Inspects architecture, apartment/fixture standards, solar angle & shadows, signage, and terrain, executes real-time Google Search queries, and logs every `webSearchQueries` string + citation URL. |
| **Geospatial Verification** | **Google Maps Grounding** (`types.Tool(google_maps=types.GoogleMaps())`) | Grounds predictions against Google Maps' 250M+ places with optional `--location-hint LAT,LON` retrieval bias, returning verified Maps place titles and links. |
| **Configurable Reasoning** | **Gemini Thinking Budget** (`--thinking-budget`) | Lets you tune reasoning depth on Gemini 2.5+ models for hard scenes vs. low-latency runs. |
| **Landmark & Web Index** | **Google Cloud Vision API** (`LANDMARK_DETECTION` + `WEB_DETECTION`) | Matches known landmarks with GPS coordinates (`latLng`), web entities, and matching pages side-by-side against Gemini. |
| **Zero-Friction Fallback** | Official SDKs + Direct HTTPS REST | Uses `google-genai` and `google-cloud-vision` when installed, or automatically falls back to direct REST with just API keys. |

---

## Installation

### Option 1: Install directly from GitHub (`pip`)
```bash
pip install "geofinder[all] @ git+https://github.com/pidoshva/geofinder.git"
```

### Option 2: Clone + Cross-Platform Installer
**macOS / Linux:**
```bash
git clone https://github.com/pidoshva/geofinder.git
cd geofinder
./scripts/install.sh
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/pidoshva/geofinder.git
cd geofinder
.\scripts\install.ps1
```

### Configure API Keys
```bash
cp .env.example .env
```
Add your keys in `.env`:
- `GEMINI_API_KEY` — Gemini API key from your Google developer console
- `GOOGLE_CLOUD_VISION_API_KEY` — API key with Cloud Vision API enabled (or `GOOGLE_APPLICATION_CREDENTIALS` service account JSON)

Verify everything in one shot:
```bash
geofinder doctor
```

---

## Usage

### Shorthand Timed Runs (`--5h`, `--30m`, `--2h30m`)
```bash
# Run for 5 hours on auto-discovered camera (every 30s)
geofinder --5h

# Run for 2h30m, every 15s, skipping static scenes (<3% pixel diff) and saving snapshots
geofinder --2h30m --interval 15s --min-scene-change 0.03 --save-frames

# Run until a specific ISO-8601 timestamp
geofinder --until 2026-12-12T08:00:00 --interval 1m
```

### Run Until Stopped (`Ctrl+C` / `SIGTERM`)
```bash
# Continuous monitoring with A/B comparison (Cloud Vision vs Gemini Search+Maps vs Gemini no-grounding)
geofinder --interval 30s --compare-search
```

### All Subcommands
| Command | Description |
| :--- | :--- |
| `geofinder demo` | Animated live showcase with sample landmarks (no camera or keys required) |
| `geofinder web` | Launch the browser camera web UI (subpath-ready for `https://geleus.io/geofinder`) |
| `geofinder doctor` | Preflight validation of OS, Python, OpenCV, cameras, Google keys, disk space |
| `geofinder cameras` | Auto-discover and probe connected camera units across OS backends |
| `geofinder run [flags]` | Timed or indefinite camera capture session (also the default command) |
| `geofinder inspect <path>` | One-shot geolocation of a single image or folder of images |

---

## Web Interface (`geleus.io/geofinder`)

GeoFinder includes a built-in, zero-framework threaded web app with browser camera capture (`getUserMedia`, front/rear switching), timed auto-capture loops, drag-and-drop photo upload, side-by-side Cloud Vision + Gemini Search/Maps results, EXIF stripping, `noindex` headers, optional passcode gating (`GEOFINDER_WEB_TOKEN`), and per-IP rate limiting.

### Run Locally
```bash
# Serve at http://127.0.0.1:8080/geofinder/ (add --demo-mode to test without API keys)
geofinder web --host 127.0.0.1 --port 8080 --base-path /geofinder
```

### Deploy Behind Reverse Proxy at `https://geleus.io/geofinder`
Ready-to-use deployment files are included under `deploy/`:
- `deploy/nginx-geleus.conf` — Nginx `location /geofinder/` reverse-proxy snippet
- `deploy/Caddyfile.geleus` — Caddy subpath proxy config
- `deploy/Dockerfile` — Containerized production run command (`--base-path /geofinder --trust-proxy`)

Recommended flags for public hosting:
```bash
geofinder web \
  --host 127.0.0.1 \
  --port 8080 \
  --base-path /geofinder \
  --public-url https://geleus.io/geofinder \
  --trust-proxy \
  --rate-limit 20 \
  --log-dir ./geofinder_sessions/web_logs
```
*(Set `GEOFINDER_WEB_TOKEN` in `.env` or pass `--access-token` to require a passcode for `/api/analyze`.)*

### Helpful Flags
- `--camera auto | 0 | rtsp://... | ./images | mock` — Pick any webcam, stream, folder, or mock source
- `--gemini-model gemini-2.5-flash` — Switch Gemini model versions freely
- `--location-hint 37.7749,-122.4194` — Bias Google Maps grounding retrieval near an area
- `--thinking-budget 1024` — Set Gemini thinking token budget
- `--no-maps-grounding` — Disable Google Maps grounding (Search grounding only)
- `--plain` / `--no-banner` — Plain log output for CI, Docker, or headless servers
- `--config config.example.json` — Load full configuration from JSON

---

## Architecture

```mermaid
flowchart LR
    CAM["Camera / Stream / Folder\n(OS-Aware Discovery + Auto-Reconnect)"] --> VAL["FrameValidator\n(Integrity, Brightness, EXIF Strip)"]
    VAL --> SCENE["SceneChangeDetector\n(32x32 MAD Static Filter)"]
    SCENE --> RUNNER["SessionRunner State Machine\n(Graceful SIGINT/SIGTERM + Heartbeat)"]
    RUNNER --> VIS["CloudVisionBackend\n(Landmark + Web Detection)"]
    RUNNER --> GEM["GeminiGeoBackend\n(Search + Maps Grounding + Thinking)"]
    VIS --> CB["ResilientBackend\n(Exponential Retry + Circuit Breaker)"]
    GEM --> CB
    CB --> STORE["SessionStore\n(Atomic JSON, Append JSONL, CSV, Retention)"]
    RUNNER --> UI["Animated LiveDashboard\n(10 FPS HUD + Rotating Redacted Logs)"]
```

### Session Artifacts
Every run writes a self-contained audit folder under `geofinder_sessions/<session_id>/`:
- `session_meta.json` — OS, Python version, config snapshot, start/end timestamps, stop reason (atomic write)
- `events.jsonl` — Crash-safe append-only per-frame log of predictions, search queries, and Maps places
- `results.csv` — Flat spreadsheet-ready table with coordinates and Google Maps links
- `summary.json` — Aggregated per-backend hit rate, latency, error count, search queries, and Maps hits
- `frames/` — Optional snapshots auto-pruned at `--max-saved-frames`
- `logs/geofinder.log` & `logs/geofinder.jsonl` — Rotating logs with correlation IDs and automatic API key redaction

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
