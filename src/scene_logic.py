"""Pure-Python parsing, prompt formatting, and counting/alert decision helpers."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any


def compute_scene_decisions(
    pixel_results: list[dict[str, Any]],
    image_w: int,
    image_h: int,
    alert_class: str = "person",
    alert_threshold: int = 4,
) -> dict[str, Any]:
    """Aggregate per-class counts, frame coverage ratio, and crowding alert status."""
    counts = Counter(item["label"] for item in pixel_results)
    img_area = max(1.0, float(image_w * image_h))
    covered_area = 0.0
    for item in pixel_results:
        if item.get("type") == "box":
            x1, y1, x2, y2 = item["px_xyxy"]
            covered_area += max(0.0, x2 - x1) * max(0.0, y2 - y1)

    target_count = counts.get(alert_class.strip().lower(), 0)
    alert_triggered = target_count >= int(alert_threshold)
    return {
        "total_detections": len(pixel_results),
        "counts_by_class": dict(counts),
        "coverage_pct": round(min(100.0, covered_area / img_area * 100.0), 2),
        "alert_rule": f"{alert_class} >= {alert_threshold}",
        "alert_triggered": alert_triggered,
        "status": "ALERT: Threshold reached" if alert_triggered else "NORMAL",
    }


def generate_raw_prompt(task_type: str, query: str) -> str:
    """Format prompt templates expected by LocateAnything-3B."""
    query = (query or "").strip() or "objects"
    cats = "</c>".join(c.strip() for c in query.split(",") if c.strip()) or "objects"
    if task_type == "Detection":
        return f"Locate all the instances that matches the following description: {cats}."
    if task_type == "Grounding":
        return f"Locate all the instances that match the following description: {query}."
    if task_type == "OCR":
        return "Detect all the text in box format."
    if task_type == "GUI":
        return f"Locate the region that matches the following description: {query}."
    if task_type == "Pointing":
        return f"Point to: {query}."
    return query


def parse_mixed_results(text: str, category_str: str = "") -> list[dict[str, Any]]:
    """Parse <ref>...</ref><box><x1><y1><x2><y2></box> and point outputs."""
    results: list[dict[str, Any]] = []
    expected_cats = [c.strip().lower() for c in category_str.split("</c>") if c.strip()]
    ref_box_pattern = r"(<ref>.*?</ref>)|(<box>.*?</box>)"
    current_label: str | None = None
    found_structured = False

    for m in re.finditer(ref_box_pattern, text, flags=re.IGNORECASE | re.DOTALL):
        token = m.group(0)
        if token.lower().startswith("<ref>"):
            label_raw = re.sub(r"</?ref>", "", token, flags=re.IGNORECASE).strip().lower()
            if label_raw:
                current_label = label_raw
        else:
            content = re.sub(r"</?box>", "", token, flags=re.IGNORECASE)
            coords = [float(n) for n in re.findall(r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>", content)]
            if not coords:
                continue
            label = current_label or (expected_cats[0] if expected_cats else "object")
            if len(coords) == 4:
                results.append({"type": "box", "coords": coords, "label": label})
            elif len(coords) == 2:
                results.append({"type": "point", "coords": coords, "label": label})
            found_structured = True

    if found_structured:
        return results

    parts = re.split(r"<box>(.*?)</box>", text)
    for i in range(1, len(parts), 2):
        preceding = parts[i - 1].lower()
        label = expected_cats[0] if expected_cats else "object"
        for cat in expected_cats:
            if cat in preceding:
                label = cat
                break
        coords = [float(n) for n in re.findall(r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>", parts[i])]
        if len(coords) == 4:
            results.append({"type": "box", "coords": coords, "label": label})
        elif len(coords) == 2:
            results.append({"type": "point", "coords": coords, "label": label})
    return results
