from __future__ import annotations

from typing import Any, Dict, List, Optional

from qdrant_service import query_qdrant
from vision_service import detect_components
from vlm_service import ImageAnalysisOutput, analyze_image

DOMAIN_ALIASES: Dict[str, str] = {
    "ro": "home_ro",
    "ro_triage": "home_ro",
    "home_ro": "home_ro",
    "home ro": "home_ro",
    "home_ro_triage": "home_ro",
    "reverse_osmosis": "home_ro",
    "reverse osmosis": "home_ro",
    "pc": "pc_parts",
    "pc_parts": "pc_parts",
    "pc_hardware": "pc_parts",
    "desktop_pc": "pc_parts",
    "computer_hardware": "pc_parts",
    "automotive" : "automotive"
}


def canonicalize_domain(domain: str) -> str:
    """Normalize incoming domain aliases to the canonical collection/domain key."""
    normalized = (domain or "").strip().lower()
    return DOMAIN_ALIASES.get(normalized, normalized)


def yolo_search(domain: str, img_link: str) -> List[Dict[str, Any]]:
    """Run the domain's selected vision model via Roboflow."""
    return detect_components(canonicalize_domain(domain), img_link)


def analyze_image_with_vlm(
    image_path: str,
    query: str,
    components: List[Dict[str, Any]],
    spatial: str,
    mime_type: Optional[str] = None,
    visual_analysis_reason: str = "",
) -> ImageAnalysisOutput:
    """Run optional image-grounded visual analysis."""
    return analyze_image(
        image_path,
        query,
        components,
        spatial,
        mime_type,
        visual_analysis_reason,
    )


def query_db(
    domain: str,
    sparse_query: str,
    dense_query: Optional[str] = None,
    top_k: int = 4,
) -> str:
    """Run domain-filtered hybrid search via the Qdrant service."""
    return query_qdrant(
        canonical_domain=canonicalize_domain(domain),
        sparse_query=sparse_query,
        dense_query=dense_query,
        top_k=top_k,
    )


def _center_coords(item: Dict[str, Any]) -> tuple[float, float]:
    if "x" in item and "y" in item:
        return float(item["y"]), float(item["x"])
    box = item.get("box") or {}
    mean_y = (float(box.get("y_max", 0.0)) + float(box.get("y_min", 0.0))) / 2
    mean_x = (float(box.get("x_max", 0.0)) + float(box.get("x_min", 0.0))) / 2
    return mean_y, mean_x


def spatial_description(detected: List[Dict[str, Any]]) -> str:
    if not detected:
        return "NO IMAGE PROVIDED"

    sorted_flow = sorted(detected, key=_center_coords)
    flow_sequence = " -> ".join(str(item.get("class") or item.get("name") or "unknown") for item in sorted_flow)
    return f"Spatial Layout Sequence (Top-Down, Left-Right): [{flow_sequence}]."
