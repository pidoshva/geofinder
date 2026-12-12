"""Gemini multimodal geolocation backend with Google Search + Google Maps grounding."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any, Optional

from ..exceptions import BackendError
from ..logging_setup import redact_secrets
from ..scene import CapturedFrame
from .base import (
    Coordinates,
    GeoBackend,
    GeoPrediction,
    SearchSource,
    extract_json_object,
    safe_float,
)

logger = logging.getLogger("geofinder.backends.gemini")

GEMINI_REST_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}

GEOLOCATION_PROMPT_STANDARD = """Analyze this camera frame (captured UTC: {captured_at}) and identify the public location, landmark, city, or geographic area shown.
Focus strictly on public places, landmarks, architecture, street signage, terrain, lighting, and geography (never attempt to identify private individuals or pinpoint private residential addresses).

Inspect all visual clues carefully{tool_instruction}.

Return your final answer as a JSON object inside a ```json``` block:
{{
  "privacy_scope": "public_place or broad_region_only",
  "location_name": "Most specific public place/landmark or architectural style label, or null if unknown",
  "region": "City / state / province, or null",
  "country": "Country name, or null",
  "latitude": null,
  "longitude": null,
  "confidence": 0.0,
  "visual_cues": ["clue 1", "clue 2"],
  "clue_breakdown": {{
    "architecture": [],
    "text_and_signage": [],
    "infrastructure": [],
    "fixtures_and_standards": [],
    "solar_and_lighting": [],
    "environment": []
  }},
  "reasoning": "Brief 1-2 sentence explanation"
}}

Rules:
- For private residences or indoor apartments: set "privacy_scope" to "broad_region_only", set "latitude" and "longitude" to null, never output a specific street address or unit number, and report only the broad country/region and architectural style.
- For public landmarks/venues/districts: set "privacy_scope" to "public_place" and include approximate coordinates only if reasonably confident.
- Confidence must be a float from 0.0 to 1.0.
"""

GEOLOCATION_PROMPT_DEEP = """Perform a meticulous, fine-grained visual geolocation, solar-geometry, and architectural clue analysis of this frame (captured UTC: {captured_at}){tool_instruction}.

Systematically examine even subtle, tedious micro-clues across ALL of these dimensions:
1. architecture: Building typology & era (e.g., prewar masonry, mid-century walk-up, panel-block apartment, modern condo), facade materials, roofline, balcony railings, window hardware (tilt-and-turn PVC, double-hung sash, casement, louvers), ceiling height, baseboards/trim.
2. fixtures_and_standards: Electrical outlet/switch types (Type A/B North America, Type C/F Schuko Europe, Type G UK, Type I AU/NZ), radiator/baseboard/mini-split HVAC styles, door locks/handles, plumbing/lighting fixtures, appliance brands or voltage/metric cues.
3. solar_and_lighting: Where the sun shines—sun elevation angle (high overhead tropical light vs. low oblique high-latitude sunlight), shadow direction and length ratio, indoor sunlight penetration angle through windows, golden-hour vs. midday color temperature, and solar-time/hemisphere/timezone hints relative to the UTC capture timestamp.
4. text_and_signage: Visible scripts, languages, typography, font conventions, signage colors/shapes, unit systems (metric vs imperial), public storefront or municipal signs.
5. infrastructure: Utility poles, wires, streetlamps, bollards, pavement/curb styles, road markings, transit/parking furniture, vehicle/plate aspect ratios (do NOT transcribe private license plates).
6. environment: Climate indicators, vegetation/trees, soil/geology, skyline silhouettes, weather/sky scatter cues.

Strict privacy guardrail:
- If the image shows a PUBLIC landmark, venue, commercial district, or public streetscape: set "privacy_scope" to "public_place", identify the specific public location, and provide coordinates if reasonably confident.
- If the image shows an INDOOR APARTMENT or PRIVATE RESIDENCE: set "privacy_scope" to "broad_region_only", set "latitude" and "longitude" to null, and DO NOT attempt to pinpoint or guess a specific street address, building name/number, or apartment unit. Instead, provide the detailed architectural/apartment style analysis, regional standards, solar/lighting observations, and broad country/metro region estimate.
- Never identify private individuals.

Return your final answer as a JSON object inside a ```json``` block:
{{
  "privacy_scope": "public_place or broad_region_only",
  "location_name": "Public landmark/place name, OR architectural/apartment style summary for private interiors",
  "region": "Broad city/metro/state/province if inferable, or null",
  "country": "Country or geographic region, or null",
  "latitude": null,
  "longitude": null,
  "confidence": 0.0,
  "visual_cues": ["top concise cue 1", "top concise cue 2", "top concise cue 3"],
  "clue_breakdown": {{
    "architecture": ["specific architectural/apartment observations"],
    "fixtures_and_standards": ["outlets, switches, windows, HVAC, interior standards"],
    "solar_and_lighting": ["sun elevation, shadow angle/length, window light direction, UTC solar-time cues"],
    "text_and_signage": ["language, typography, public sign clues"],
    "infrastructure": ["poles, curbs, lamps, markings"],
    "environment": ["climate, flora, skyline, weather"]
  }},
  "reasoning": "Concise 2-3 sentence synthesis explaining how the fine-grained clues narrow down the region or public location."
}}
"""


def build_prompt(
    *,
    use_search: bool,
    use_maps: bool,
    analysis_mode: str = "deep",
    captured_at: str = "unknown",
) -> str:
    tools: list[str] = []
    if use_search:
        tools.append("Google Search")
    if use_maps:
        tools.append("Google Maps")
    if tools:
        joined = " and ".join(tools)
        extra = f" and verify candidate public landmarks, regional standards, or place names via {joined}"
    else:
        extra = ""
    template = GEOLOCATION_PROMPT_DEEP if analysis_mode == "deep" else GEOLOCATION_PROMPT_STANDARD
    return template.format(tool_instruction=extra, captured_at=captured_at)


def _prediction_from_text(
    *,
    backend_name: str,
    text: str,
    search_queries: list[str],
    maps_places: list[str],
    sources: list[SearchSource],
    latency_ms: float,
    raw_response: Optional[dict[str, Any]] = None,
) -> GeoPrediction:
    parsed = extract_json_object(text)
    if not parsed:
        return GeoPrediction(
            backend=backend_name,
            latency_ms=round(latency_ms, 1),
            search_queries=search_queries,
            maps_places=maps_places,
            sources=sources,
            reasoning=text.strip()[:500] if text else None,
            error="Gemini response did not contain a valid JSON block" if not text else None,
            raw_response=raw_response,
        )

    privacy_scope = str(parsed.get("privacy_scope") or "public_place").strip().lower()
    if privacy_scope not in {"public_place", "broad_region_only"}:
        privacy_scope = "public_place"

    lat = safe_float(parsed.get("latitude"))
    lon = safe_float(parsed.get("longitude"))
    # Enforce server-side guardrail: never emit pinpoint coordinates for broad_region_only private scenes
    coords = (
        Coordinates(latitude=lat, longitude=lon)
        if privacy_scope == "public_place"
        and lat is not None
        and lon is not None
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
        else None
    )

    cues_raw = parsed.get("visual_cues")
    visual_cues = [str(c) for c in cues_raw] if isinstance(cues_raw, list) else []

    breakdown_raw = parsed.get("clue_breakdown")
    clue_breakdown: dict[str, list[str]] = {}
    if isinstance(breakdown_raw, dict):
        for cat, items in breakdown_raw.items():
            if isinstance(items, list):
                cleaned = [str(i).strip() for i in items if str(i).strip()]
                if cleaned:
                    clue_breakdown[str(cat)] = cleaned

    confidence = safe_float(parsed.get("confidence"))
    if confidence is not None:
        confidence = round(max(0.0, min(1.0, confidence)), 3)

    return GeoPrediction(
        backend=backend_name,
        location_name=parsed.get("location_name") or None,
        region=parsed.get("region") or None,
        country=parsed.get("country") or None,
        coordinates=coords,
        confidence=confidence,
        latency_ms=round(latency_ms, 1),
        privacy_scope=privacy_scope,
        visual_cues=visual_cues,
        clue_breakdown=clue_breakdown,
        search_queries=search_queries,
        maps_places=maps_places,
        sources=sources,
        reasoning=parsed.get("reasoning") or None,
        raw_response=raw_response,
    )


def parse_gemini_rest_response(
    response_payload: dict[str, Any],
    *,
    latency_ms: float = 0.0,
    backend_name: str = "gemini_search",
) -> GeoPrediction:
    """Parse Gemini v1beta generateContent REST output including Search & Maps grounding."""
    if response_payload.get("error"):
        err = response_payload["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        return GeoPrediction(
            backend=backend_name,
            latency_ms=round(latency_ms, 1),
            error=redact_secrets(msg or "Unknown Gemini API error"),
            raw_response=response_payload,
        )

    candidates = response_payload.get("candidates") or []
    if not candidates:
        return GeoPrediction(
            backend=backend_name,
            latency_ms=round(latency_ms, 1),
            error="No candidates returned by Gemini API",
            raw_response=response_payload,
        )

    cand = candidates[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))

    grounding = cand.get("groundingMetadata") or {}
    search_queries = [str(q) for q in (grounding.get("webSearchQueries") or []) if q]

    sources: list[SearchSource] = []
    maps_places: list[str] = []
    seen: set[str] = set()

    for chunk in grounding.get("groundingChunks") or []:
        web = chunk.get("web") or {}
        if web:
            url = web.get("uri") or web.get("url")
            if url and url not in seen:
                seen.add(url)
                sources.append(SearchSource(title=web.get("title") or url, url=url, kind="web"))

        maps = chunk.get("maps") or {}
        if maps:
            url = maps.get("uri") or maps.get("url") or ""
            title = maps.get("title") or url
            place_id = maps.get("placeId") or maps.get("place_id")
            if title and title not in maps_places:
                maps_places.append(str(title))
            key = url or str(place_id or title)
            if key and key not in seen:
                seen.add(key)
                sources.append(
                    SearchSource(
                        title=str(title),
                        url=str(url),
                        kind="maps",
                        place_id=str(place_id) if place_id else None,
                    )
                )

    return _prediction_from_text(
        backend_name=backend_name,
        text=text,
        search_queries=search_queries,
        maps_places=maps_places,
        sources=sources,
        latency_ms=latency_ms,
        raw_response=response_payload,
    )


class GeminiGeoBackend(GeoBackend):
    """Gemini multimodal backend supporting Google Search + Google Maps grounding & thinking."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash",
        analysis_mode: str = "deep",
        use_search: bool = True,
        use_maps: bool = True,
        location_hint: Optional[tuple[float, float]] = None,
        thinking_budget: Optional[int] = None,
        timeout_sec: float = 45.0,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model
        self.analysis_mode = analysis_mode
        self.use_search = use_search
        self.use_maps = use_maps and use_search
        self.location_hint = location_hint
        self.thinking_budget = thinking_budget
        self.timeout_sec = timeout_sec
        self._maps_fallback_active = False
        self.name = "gemini_search" if use_search else "gemini_no_search"

    @property
    def effective_use_maps(self) -> bool:
        return self.use_maps and not self._maps_fallback_active

    def check_credentials(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "Missing GEMINI_API_KEY"
        try:
            import google.genai  # noqa: F401
            transport = "google-genai SDK"
        except ImportError:
            transport = "REST fallback"

        grounding_parts: list[str] = []
        if self.use_search:
            grounding_parts.append("Google Search")
        if self.effective_use_maps:
            grounding_parts.append("Google Maps")
        mode = f"{' + '.join(grounding_parts)} grounding" if grounding_parts else "No grounding"
        return True, f"Configured ({self.model}, {transport}, {mode})"

    def _call_sdk(self, frame: CapturedFrame, prompt: str, *, allow_maps: bool) -> GeoPrediction:
        from google import genai
        from google.genai import types

        start = time.perf_counter()
        client = genai.Client(api_key=self.api_key)

        tools_list: list[Any] = []
        if self.use_search:
            tools_list.append(types.Tool(google_search=types.GoogleSearch()))
        if allow_maps and hasattr(types, "GoogleMaps"):
            tools_list.append(types.Tool(google_maps=types.GoogleMaps()))

        config_kwargs: dict[str, Any] = {
            "temperature": 0.1,
            "tools": tools_list or None,
        }
        if allow_maps and self.location_hint is not None and hasattr(types, "ToolConfig"):
            lat, lon = self.location_hint
            config_kwargs["tool_config"] = types.ToolConfig(
                retrieval_config=types.RetrievalConfig(
                    lat_lng=types.LatLng(latitude=lat, longitude=lon)
                )
            )
        if self.thinking_budget is not None and hasattr(types, "ThinkingConfig"):
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.thinking_budget
            )

        config = types.GenerateContentConfig(**config_kwargs)
        response = client.models.generate_content(
            model=self.model,
            contents=[
                prompt,
                types.Part.from_bytes(data=frame.image_bytes, mime_type=frame.mime_type),
            ],
            config=config,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        text = getattr(response, "text", "") or ""
        search_queries: list[str] = []
        maps_places: list[str] = []
        sources: list[SearchSource] = []
        seen: set[str] = set()

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            gm = getattr(candidates[0], "grounding_metadata", None)
            if gm is not None:
                search_queries = [
                    str(q) for q in (getattr(gm, "web_search_queries", None) or []) if q
                ]
                for chunk in getattr(gm, "grounding_chunks", None) or []:
                    web = getattr(chunk, "web", None)
                    if web is not None:
                        url = getattr(web, "uri", None)
                        title = getattr(web, "title", None) or url
                        if url and url not in seen:
                            seen.add(url)
                            sources.append(SearchSource(title=str(title), url=str(url), kind="web"))

                    maps = getattr(chunk, "maps", None)
                    if maps is not None:
                        url = getattr(maps, "uri", None) or ""
                        title = getattr(maps, "title", None) or url
                        place_id = getattr(maps, "place_id", None)
                        if title and str(title) not in maps_places:
                            maps_places.append(str(title))
                        key = str(url or place_id or title)
                        if key and key not in seen:
                            seen.add(key)
                            sources.append(
                                SearchSource(
                                    title=str(title),
                                    url=str(url),
                                    kind="maps",
                                    place_id=str(place_id) if place_id else None,
                                )
                            )

        raw_dict = response.model_dump() if hasattr(response, "model_dump") else None
        return _prediction_from_text(
            backend_name=self.name,
            text=text,
            search_queries=search_queries,
            maps_places=maps_places,
            sources=sources,
            latency_ms=latency_ms,
            raw_response=raw_dict,
        )

    def _call_rest(self, frame: CapturedFrame, prompt: str, *, allow_maps: bool) -> GeoPrediction:
        assert self.api_key is not None
        start = time.perf_counter()

        gen_config: dict[str, Any] = {"temperature": 0.1}
        if self.thinking_budget is not None:
            gen_config["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}

        payload: dict[str, Any] = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": frame.mime_type,
                                "data": base64.b64encode(frame.image_bytes).decode("ascii"),
                            }
                        },
                    ]
                }
            ],
            "generationConfig": gen_config,
        }

        tools_list: list[dict[str, Any]] = []
        if self.use_search:
            tools_list.append({"google_search": {}})
        if allow_maps:
            tools_list.append({"google_maps": {}})
        if tools_list:
            payload["tools"] = tools_list

        if allow_maps and self.location_hint is not None:
            lat, lon = self.location_hint
            payload["toolConfig"] = {
                "retrievalConfig": {
                    "latLng": {"latitude": lat, "longitude": lon}
                }
            }

        req = urllib.request.Request(
            f"{GEMINI_REST_BASE}/{self.model}:generateContent?key={self.api_key}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = redact_secrets(exc.read().decode("utf-8", errors="replace"))
            raise BackendError(
                f"Gemini HTTP {exc.code}: {body[:300]}",
                retryable=exc.code in RETRYABLE_HTTP_CODES,
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise BackendError(
                f"Gemini network/timeout error: {exc}",
                retryable=True,
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        return parse_gemini_rest_response(data, latency_ms=latency_ms, backend_name=self.name)

    def predict(self, frame: CapturedFrame) -> GeoPrediction:
        if not self.api_key:
            raise BackendError(
                "Gemini API key not configured. Set GEMINI_API_KEY in your environment or .env.",
                retryable=False,
            )

        try:
            import google.genai  # noqa: F401
            use_sdk = True
        except ImportError:
            use_sdk = False

        allow_maps = self.effective_use_maps
        prompt = build_prompt(
            use_search=self.use_search,
            use_maps=allow_maps,
            analysis_mode=self.analysis_mode,
            captured_at=frame.captured_at,
        )

        try:
            if use_sdk:
                return self._call_sdk(frame, prompt, allow_maps=allow_maps)
            return self._call_rest(frame, prompt, allow_maps=allow_maps)
        except BackendError as exc:
            # Graceful fallback if a model variant does not support google_maps tool yet
            if allow_maps and not exc.retryable and "maps" in str(exc).lower():
                logger.warning(
                    "Model '%s' rejected google_maps tool; falling back to Google Search grounding only.",
                    self.model,
                )
                self._maps_fallback_active = True
                fallback_prompt = build_prompt(
                    use_search=self.use_search,
                    use_maps=False,
                    analysis_mode=self.analysis_mode,
                    captured_at=frame.captured_at,
                )
                if use_sdk:
                    return self._call_sdk(frame, fallback_prompt, allow_maps=False)
                return self._call_rest(frame, fallback_prompt, allow_maps=False)
            raise
        except Exception as exc:
            msg = redact_secrets(str(exc))
            if allow_maps and "maps" in msg.lower() and ("400" in msg or "not supported" in msg.lower()):
                logger.warning(
                    "Model '%s' rejected google_maps tool; falling back to Google Search grounding only.",
                    self.model,
                )
                self._maps_fallback_active = True
                fallback_prompt = build_prompt(
                    use_search=self.use_search,
                    use_maps=False,
                    analysis_mode=self.analysis_mode,
                    captured_at=frame.captured_at,
                )
                return self._call_sdk(frame, fallback_prompt, allow_maps=False)
            retryable = any(
                code in msg for code in ("429", "500", "502", "503", "504", "timeout", "RESOURCE_EXHAUSTED")
            )
            raise BackendError(f"Gemini SDK error: {msg}", retryable=retryable) from exc
