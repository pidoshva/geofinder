<div align="center">

<h1>GeoFinder</h1>

**Point a camera at the world and find out where it is.**

GeoFinder watches a webcam, a stream, or a folder of photos and geolocates each frame with
Gemini (grounded in Google Search and Google Maps) and Google Cloud Vision, side by side.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-4285F4?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![macOS · Linux · Windows](https://img.shields.io/badge/OS-macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-34A853?style=flat-square)](#install)
[![CI](https://img.shields.io/github/actions/workflow/status/pidoshva/geofinder/ci.yml?branch=main&style=flat-square&label=tests)](https://github.com/pidoshva/geofinder/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-slategray?style=flat-square)](LICENSE)

<img src="docs/dashboard.png" alt="GeoFinder live dashboard during a 5-hour camera session" width="820">

</div>

> [!NOTE]
> GeoFinder is an experimental tool for benchmarking Cloud Vision and Gemini grounding on public
> landmarks. The page at [geleus.io/geofinder](https://geleus.io/geofinder) is a test sandbox that
> runs in your browser on your own API key: don't use private or personal photos.

## Quick start

```bash
pip install "geofinder[all] @ git+https://github.com/pidoshva/geofinder.git"
geofinder demo
```

`demo` plays a short session with sample landmarks. It needs no camera and no API keys.

To use the real backends, put your keys in a `.env` file (see [`.env.example`](.env.example)) and
check the setup:

```bash
GEMINI_API_KEY=...
GOOGLE_CLOUD_VISION_API_KEY=...   # or GOOGLE_APPLICATION_CREDENTIALS
```

```bash
geofinder doctor
```

Run `geofinder` with no arguments for a one-screen overview, or `geofinder <command> -h` for
the options of any command.

<p align="center"><img src="docs/overview.png" alt="Output of running geofinder with no arguments" width="680"></p>

## Commands

| Command | What it does |
| :--- | :--- |
| `geofinder demo` | Sample session with the live dashboard. No camera or keys. |
| `geofinder doctor` | Checks Python, OpenCV, cameras, API keys, and disk space. Exits 1 on failure. |
| `geofinder cameras` | Lists the cameras this machine can open. |
| `geofinder run` | Watches a camera on a timer. The default command, so `geofinder --5h` works. |
| `geofinder inspect <path>` | Geolocates one image or every image in a folder, once. |
| `geofinder web` | Serves the browser UI: live camera, uploads, side-by-side results. |

## Watching a camera

```bash
geofinder --5h                               # 5 hours, default camera, every 30s
geofinder --2h30m --interval 15s --save-frames
geofinder --until 2026-12-12T08:00 --interval 1m
geofinder --interval 30s                     # until Ctrl+C
```

Durations accept `ms`, `s`, `m`, `h`, `d` and combinations like `2h30m`.

Options worth knowing:

| Option | Use it to |
| :--- | :--- |
| `--camera 0 \| rtsp://… \| ./photos \| mock` | Pick a device, a stream, a folder, or the synthetic source. |
| `--min-scene-change 0.03` | Skip frames that barely changed, which saves API calls. |
| `--backends gemini` | Run only one backend (`vision`, `gemini`, `gemini-no-search`). |
| `--compare-search` | Also run Gemini without grounding, to see what grounding adds. |
| `--location-hint 37.77,-122.42` | Bias Maps grounding toward an area. |
| `--gemini-model`, `--thinking-budget` | Trade reasoning depth for speed. |
| `--dry-run` | Exercise the whole pipeline without calling any API. |
| `--plain` | No animation or color, for CI, Docker, and log files. |
| `--config config.json` | Load everything from a file ([example](config.example.json)). |

## What you get

Each run writes a folder under `geofinder_sessions/<session_id>/`:

| File | Contents |
| :--- | :--- |
| `results.csv` | One row per frame and backend: place, coordinates, confidence, Maps link. |
| `events.jsonl` | Full per-frame record, including Gemini's search queries and Maps places. Append-only. |
| `summary.json` | Per-backend hit rate, latency, errors, and grounding counts. |
| `session_meta.json` | Config, OS, start and end times, why the run stopped. |
| `frames/` | Snapshots, with `--save-frames` (capped by `--max-saved-frames`). |
| `logs/` | Rotating text and JSON logs, with API keys redacted. |

## How it works

```mermaid
flowchart LR
    CAM["Camera, stream, or folder"] --> VAL["Frame checks<br/>size, brightness, EXIF strip"]
    VAL --> SCENE["Scene-change filter"]
    SCENE --> RUN["Session runner"]
    RUN --> VIS["Cloud Vision<br/>landmark + web detection"]
    RUN --> GEM["Gemini<br/>Search + Maps grounding"]
    VIS --> STORE["Session folder<br/>CSV, JSONL, summary"]
    GEM --> STORE
    RUN --> UI["Live dashboard"]
```

- **Gemini** looks for small clues (architecture, signage, fixtures, shadows, terrain), runs Google
  Search queries, and checks candidates against Google Maps. Every query and source URL is logged.
- **Cloud Vision** matches known landmarks and returns their coordinates, plus web entities.
- Both run in parallel by default. Transient failures retry with backoff, and a circuit breaker stops
  hammering a backend that keeps failing.
- The official `google-genai` and `google-cloud-vision` SDKs are used when installed; otherwise
  GeoFinder calls the REST APIs directly with just your API keys.
- The camera reconnects after drops, and `Ctrl+C` or `SIGTERM` finishes the current frame and
  writes the summary before exiting.

## Web UI

The same interface runs two ways.

**In the browser, on your own keys.** Live at [geleus.io/geofinder](https://geleus.io/geofinder).
Paste a Gemini and/or Cloud Vision API key and the page calls Google directly from your browser;
the site never sees your key or your photos. Demo Mode works with no key at all. Build that static
page yourself for any static host (GitHub Pages, Netlify, S3):

```bash
geofinder web --export ./site/geofinder
```

**With the Python server**, when you want your own keys on a machine you control:

```bash
geofinder web --demo-mode   # http://127.0.0.1:8080/geofinder/, no API calls
geofinder web               # real backends, keys from .env
```

Both versions capture from the browser camera (front or rear), run timed auto-capture, and accept
drag-and-drop, pasted, or uploaded photos. Images are re-encoded before analysis, which drops EXIF
and GPS data.

To expose the server publicly, `deploy/` has an Nginx snippet, a Caddyfile, and a Dockerfile.
Recommended flags:

```bash
geofinder web --base-path /geofinder --public-url https://example.com/geofinder \
  --trust-proxy --rate-limit 20 --log-dir ./geofinder_sessions/web_logs
```

Set `GEOFINDER_WEB_TOKEN` (or `--access-token`) to require a passcode for analysis requests.

## Install

```bash
# From GitHub, with camera support and the Google SDKs
pip install "geofinder[all] @ git+https://github.com/pidoshva/geofinder.git"

# Minimal: folders and the web UI only, REST calls with API keys
pip install "geofinder @ git+https://github.com/pidoshva/geofinder.git"
```

Or clone and run the installer, which sets up a virtualenv:

```bash
git clone https://github.com/pidoshva/geofinder.git && cd geofinder
./scripts/install.sh          # macOS / Linux
.\scripts\install.ps1         # Windows PowerShell
```

## Development

```bash
pip install -e ".[all]"
python -m unittest discover -s tests -v
```

CI runs the tests on macOS, Linux, and Windows with Python 3.10, 3.12, and 3.13.

## License

MIT. See [LICENSE](LICENSE).
