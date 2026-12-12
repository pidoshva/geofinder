"""Google Cloud Vision API backend (LANDMARK_DETECTION + WEB_DETECTION)."""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Optional

from ..exceptions import BackendError
from ..logging_setup import redact_secrets
from ..scene import CapturedFrame
from .base import Coordinates, GeoBackend, GeoPrediction, SearchSource, safe_float

VISION_REST_URL = "https://vision.googleapis.com/v1/images:annotate"
RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


def parse_vision_response(
    response_payload: dict[str, Any],
    *,
    latency_ms: float = 0.0,
    backend_name: str = "cloud_vision",
) -> GeoPrediction:
    responses = response_payload.get("responses") or []
    if not responses:
        return GeoPrediction(
            backend=backend_name,
            latency_ms=latency_ms,
            error="Empty response from Cloud Vision API",
            raw_response=response_payload,
        )

    item = responses[0]
    if item.get("error"):
        err = item["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        return GeoPrediction(
            backend=backend_name,
            latency_ms=latency_ms,
            error=redact_secrets(msg or "Unknown Cloud Vision error"),
            raw_response=response_payload,
        )

    landmarks = item.get("landmarkAnnotations") or []
    web_detection = item.get("webDetection") or {}

    location_name: Optional[str] = None
    coordinates: Optional[Coordinates] = None
    confidence: Optional[float] = None
    visual_cues: list[str] = []

    if landmarks:
        top = landmarks[0]
        location_name = top.get("description")
        confidence = safe_float(top.get("score"))
        locations = top.get("locations") or []
        if locations:
            lat_lng = locations[0].get("latLng") or {}
            lat = safe_float(lat_lng.get("latitude"))
            lon = safe_float(lat_lng.get("longitude"))
            if lat is not None and lon is not None:
                coordinates = Coordinates(latitude=lat, longitude=lon)
        for lm in landmarks[1:4]:
            desc = lm.get("description")
            score = safe_float(lm.get("score"))
            if desc:
                visual_cues.append(
                    f"Alt landmark: {desc} ({score:.2f})" if score is not None else f"Alt landmark: {desc}"
                )

    best_guess_labels = [
        entry.get("label", "").strip()
        for entry in (web_detection.get("bestGuessLabels") or [])
        if entry.get("label")
    ]
    web_entities = [
        {"description": e["description"], "score": safe_float(e.get("score"))}
        for e in (web_detection.get("webEntities") or [])[:8]
        if e.get("description")
    ]
    sources = [
        SearchSource(title=p.get("pageTitle") or p["url"], url=p["url"])
        for p in (web_detection.get("pagesWithMatchingImages") or [])[:5]
        if p.get("url")
    ]

    if not location_name and best_guess_labels:
        location_name = best_guess_labels[0]
        if web_entities and confidence is None:
            confidence = web_entities[0].get("score")

    reasoning = (
        f"Matched {len(landmarks)} Cloud Vision landmark annotation(s)."
        if landmarks
        else (
            "No formal landmark match; inferred from Cloud Vision Web Detection."
            if (best_guess_labels or web_entities)
            else None
        )
    )

    return GeoPrediction(
        backend=backend_name,
        location_name=location_name,
        coordinates=coordinates,
        confidence=confidence,
        latency_ms=round(latency_ms, 1),
        visual_cues=visual_cues,
        sources=sources,
        web_entities=web_entities,
        best_guess_labels=best_guess_labels,
        reasoning=reasoning,
        raw_response=response_payload,
    )


class CloudVisionBackend(GeoBackend):
    """Google Cloud Vision backend supporting REST API key or SDK + ADC."""

    name = "cloud_vision"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        max_results: int = 5,
        timeout_sec: float = 45.0,
    ) -> None:
        self.api_key = (
            api_key
            or os.getenv("GOOGLE_CLOUD_VISION_API_KEY")
            or os.getenv("GOOGLE_CLOUD_API_KEY")
        )
        self.max_results = max_results
        self.timeout_sec = timeout_sec

    def check_credentials(self) -> tuple[bool, str]:
        if self.api_key:
            return True, "Configured via GOOGLE_CLOUD_VISION_API_KEY (REST)"
        adc = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        try:
            import google.cloud.vision  # noqa: F401
        except ImportError:
            return (
                False,
                "Missing GOOGLE_CLOUD_VISION_API_KEY (and google-cloud-vision SDK not installed)",
            )
        if adc:
            return True, f"Configured via google-cloud-vision SDK ({adc})"
        return True, "google-cloud-vision SDK installed (will use Application Default Credentials)"

    def _call_rest(self, image_bytes: bytes) -> dict[str, Any]:
        assert self.api_key is not None
        payload = {
            "requests": [
                {
                    "image": {"content": base64.b64encode(image_bytes).decode("ascii")},
                    "features": [
                        {"type": "LANDMARK_DETECTION", "maxResults": self.max_results},
                        {"type": "WEB_DETECTION", "maxResults": max(8, self.max_results)},
                    ],
                }
            ]
        }
        req = urllib.request.Request(
            f"{VISION_REST_URL}?key={self.api_key}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = redact_secrets(exc.read().decode("utf-8", errors="replace"))
            raise BackendError(
                f"Cloud Vision HTTP {exc.code}: {body[:300]}",
                retryable=exc.code in RETRYABLE_HTTP_CODES,
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise BackendError(
                f"Cloud Vision network/timeout error: {exc}",
                retryable=True,
            ) from exc

    def _call_sdk(self, image_bytes: bytes) -> dict[str, Any]:
        from google.cloud import vision
        from google.protobuf.json_format import MessageToDict

        client = vision.ImageAnnotatorClient()
        request = vision.AnnotateImageRequest(
            image=vision.Image(content=image_bytes),
            features=[
                vision.Feature(type_=vision.Feature.Type.LANDMARK_DETECTION, max_results=self.max_results),
                vision.Feature(type_=vision.Feature.Type.WEB_DETECTION, max_results=max(8, self.max_results)),
            ],
        )
        response = client.annotate_image(request=request, timeout=self.timeout_sec)
        return {"responses": [MessageToDict(response._pb)]}

    def predict(self, frame: CapturedFrame) -> GeoPrediction:
        start = time.perf_counter()
        if self.api_key:
            payload = self._call_rest(frame.image_bytes)
        else:
            try:
                import google.cloud.vision  # noqa: F401
            except ImportError as exc:
                raise BackendError(
                    "Cloud Vision credentials not configured. Set GOOGLE_CLOUD_VISION_API_KEY "
                    "or install google-cloud-vision with GOOGLE_APPLICATION_CREDENTIALS.",
                    retryable=False,
                ) from exc
            try:
                payload = self._call_sdk(frame.image_bytes)
            except Exception as exc:
                raise BackendError(f"Cloud Vision SDK error: {exc}", retryable=True) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        return parse_vision_response(payload, latency_ms=latency_ms, backend_name=self.name)
