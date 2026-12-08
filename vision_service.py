from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from inference_sdk import InferenceConfiguration, InferenceHTTPClient

from logging_config import log_event
from settings import settings

_client: Optional[InferenceHTTPClient] = None


def get_roboflow_client() -> InferenceHTTPClient:
    """Create and reuse a single Roboflow InferenceHTTPClient."""
    global _client
    if not settings.roboflow_api_key:
        raise RuntimeError("ROBOFLOW_API_KEY is not configured in .env.")
    if _client is None:
        _client = InferenceHTTPClient(
            api_url=settings.roboflow_api_url,
            api_key=settings.roboflow_api_key,
        ).configure(
            InferenceConfiguration(api_key_transport="header")
        )
    return _client


def get_model_config(canonical_domain: str) -> Optional[Dict[str, str]]:
    """Map a canonical domain to its Roboflow workflow or model configuration."""
    if canonical_domain == "home_ro":
        if settings.roboflow_ro_workspace and settings.roboflow_ro_workflow_id:
            return {
                "mode": "workflow",
                "workspace_name": settings.roboflow_ro_workspace,
                "workflow_id": settings.roboflow_ro_workflow_id,
            }
        return None

    if canonical_domain == "pc_parts":

        if settings.roboflow_pc_model_id:
            return {
                "mode": "model",
                "model_id": settings.roboflow_pc_model_id,
            }
        return None

    if canonical_domain == "automotive":
    
            if settings.roboflow_automotive_model_id:
                return {
                    "mode": "model",
                    "model_id": settings.roboflow_automotive_model_id,
                }
            return None

    return None


def _collect_predictions(node: Any, found: List[Dict[str, Any]]) -> None:
    """Pull YOLO prediction dicts out of Roboflow workflow or infer responses."""
    if isinstance(node, list):
        for item in node:
            _collect_predictions(item, found)
        return

    if isinstance(node, dict):
        if "class" in node and "x" in node and "y" in node:
            found.append({
                "class": str(node["class"]),
                "confidence": round(float(node.get("confidence", 0.0)), 4),
                "x": float(node["x"]),
                "y": float(node["y"]),
                "width": float(node.get("width", 0.0)),
                "height": float(node.get("height", 0.0)),
            })
            return
        for value in node.values():
            _collect_predictions(value, found)


def extract_predictions(raw_result: Any) -> List[Dict[str, Any]]:
    """Extract and sort Roboflow predictions by descending confidence."""
    predictions: List[Dict[str, Any]] = []
    _collect_predictions(raw_result, predictions)
    predictions.sort(key=lambda item: item["confidence"], reverse=True)
    return predictions


def detect_components(canonical_domain: str, image_path: str) -> List[Dict[str, Any]]:
    """Select the domain's Roboflow CNN/workflow and run detection on the image."""
    if not image_path or not Path(image_path).is_file():
        log_event("vision_skipped", domain=canonical_domain, reason="image_not_found")
        return []

    model_config = get_model_config(canonical_domain)
    if not model_config:
        log_event("vision_unconfigured", domain=canonical_domain)
        return []

    try:
        client = get_roboflow_client()
        if model_config["mode"] == "workflow":
            raw_result = client.run_workflow(
                workspace_name=model_config["workspace_name"],
                workflow_id=model_config["workflow_id"],
                images={"image": image_path},
                use_cache=True,
            )
        else:
            raw_result = client.infer(image_path, model_id=model_config["model_id"])

        detections = extract_predictions(raw_result)
        log_event(
            "vision_detection",
            domain=canonical_domain,
            mode=model_config["mode"],
            detection_count=len(detections),
            classes=[d["class"] for d in detections],
        )
        return detections
    except Exception as exc:
        log_event(
            "error",
            source="vision_service",
            domain=canonical_domain,
            error=str(exc),
        )
        return []
