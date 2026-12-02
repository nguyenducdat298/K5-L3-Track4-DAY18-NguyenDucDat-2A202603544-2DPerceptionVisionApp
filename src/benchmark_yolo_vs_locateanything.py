#!/usr/bin/env python3
"""Benchmark LocateAnything-3B vs Ultralytics YOLOv8 and YOLO26 on RTX 3090."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

BASE_DIR = Path("/SATA/BTVN/day18")
MODEL_PATH = str(BASE_DIR / "models" / "LocateAnything-3B")


def patch_moonvit_sdpa(model) -> None:
    vit_mod = sys.modules.get(model.vision_model.__module__)
    attn_map = getattr(vit_mod, "VL_VISION_ATTENTION_FUNCTIONS", None)
    if not isinstance(attn_map, dict):
        return

    def _fast_sdpa(q, k, v, q_cu_seqlens=None, k_cu_seqlens=None):
        if q_cu_seqlens is None or len(q_cu_seqlens) <= 2:
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
            )
            return out.squeeze(0).transpose(0, 1).reshape(q.shape[0], -1)
        outs = []
        for i in range(1, len(q_cu_seqlens)):
            qs, qe = int(q_cu_seqlens[i - 1]), int(q_cu_seqlens[i])
            ks, ke = int(k_cu_seqlens[i - 1]), int(k_cu_seqlens[i])
            out = F.scaled_dot_product_attention(
                q[qs:qe].transpose(0, 1).unsqueeze(0),
                k[ks:ke].transpose(0, 1).unsqueeze(0),
                v[ks:ke].transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
            )
            outs.append(out.squeeze(0).transpose(0, 1).reshape(qe - qs, -1))
        return torch.cat(outs, dim=0)

    attn_map["sdpa"] = _fast_sdpa


def get_test_images() -> list[tuple[str, str, list[str]]]:
    import ultralytics

    ul_assets = Path(ultralytics.__file__).resolve().parent / "assets"
    items: list[tuple[str, str, list[str]]] = []
    bus = ul_assets / "bus.jpg"
    zidane = ul_assets / "zidane.jpg"
    teaser = BASE_DIR / "models" / "LocateAnything-3B" / "assets" / "teaser.jpg"
    if bus.is_file():
        items.append(("bus.jpg", str(bus), ["person", "bus"]))
    if zidane.is_file():
        items.append(("zidane.jpg", str(zidane), ["person", "tie"]))
    if teaser.is_file():
        items.append(("teaser.jpg", str(teaser), ["person", "car", "bicycle"]))
    return items


def bench_yolo(model_name: str, images: list[tuple[str, str, list[str]]], runs: int = 30) -> dict[str, Any]:
    from ultralytics import YOLO

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    model = YOLO(model_name)
    model.to("cuda")
    load_s = time.perf_counter() - t_load0

    # Warmup
    first_img = images[0][1]
    for _ in range(5):
        model.predict(first_img, imgsz=640, half=True, device=0, verbose=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    per_image: dict[str, Any] = {}
    all_ms: list[float] = []
    for name, path, _ in images:
        latencies = []
        det_counts = []
        labels_sample: list[str] = []
        for idx in range(runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = model.predict(path, imgsz=640, half=True, device=0, verbose=False)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt_ms)
            all_ms.append(dt_ms)
            if idx == 0:
                boxes = res[0].boxes
                det_counts.append(len(boxes))
                names_map = res[0].names
                labels_sample = [names_map[int(c)] for c in boxes.cls.tolist()]
        per_image[name] = {
            "mean_ms": round(statistics.mean(latencies), 2),
            "p50_ms": round(statistics.median(latencies), 2),
            "detections": det_counts[0] if det_counts else 0,
            "labels": labels_sample[:12],
        }

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    mean_ms = statistics.mean(all_ms)
    del model
    torch.cuda.empty_cache()
    return {
        "model": model_name,
        "load_s": round(load_s, 2),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(statistics.median(all_ms), 2),
        "fps": round(1000.0 / mean_ms, 1),
        "peak_vram_mb": peak_mb,
        "per_image": per_image,
    }


def bench_locateanything(mode: str, images: list[tuple[str, str, list[str]]], runs: int = 3) -> dict[str, Any]:
    import re
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = (
        AutoModel.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            _attn_implementation="sdpa",
            trust_remote_code=True,
        )
        .to("cuda")
        .eval()
    )
    patch_moonvit_sdpa(model)
    load_s = time.perf_counter() - t_load0

    def infer_once(img_path: str, cats: list[str]) -> tuple[float, int, str]:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        if min(w, h) > 1024:
            if w <= h:
                img = img.resize((1024, int(h * 1024 / w)), Image.BILINEAR)
            else:
                img = img.resize((int(w * 1024 / h), 1024), Image.BILINEAR)
        cat_str = "</c>".join(cats)
        prompt = f"Locate all the instances that matches the following description: {cat_str}."
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        text = processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        imgs, vids = processor.process_vision_info(messages)
        inputs = processor(text=[text], images=imgs, videos=vids, return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            res = model.generate(
                pixel_values=inputs["pixel_values"].to(torch.bfloat16),
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                image_grid_hws=inputs.get("image_grid_hws"),
                tokenizer=tokenizer,
                max_new_tokens=1024,
                use_cache=True,
                generation_mode=mode,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                verbose=False,
            )
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        raw = str(res[0]) if isinstance(res, tuple) else str(res)
        box_cnt = len(re.findall(r"<box><\d+><\d+><\d+><\d+></box>", raw))
        return dt_ms, box_cnt, raw

    # Warmup
    infer_once(images[0][1], images[0][2])
    torch.cuda.reset_peak_memory_stats()

    per_image: dict[str, Any] = {}
    all_ms: list[float] = []
    for name, path, cats in images:
        latencies = []
        box_cnt = 0
        raw_sample = ""
        for idx in range(runs):
            dt_ms, cnt, raw = infer_once(path, cats)
            latencies.append(dt_ms)
            all_ms.append(dt_ms)
            if idx == 0:
                box_cnt = cnt
                raw_sample = raw[:160]
        per_image[name] = {
            "mean_ms": round(statistics.mean(latencies), 2),
            "p50_ms": round(statistics.median(latencies), 2),
            "detections": box_cnt,
            "sample": raw_sample,
        }

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    mean_ms = statistics.mean(all_ms)
    del model, processor, tokenizer
    torch.cuda.empty_cache()
    return {
        "model": f"LocateAnything-3B ({mode})",
        "load_s": round(load_s, 2),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(statistics.median(all_ms), 2),
        "fps": round(1000.0 / mean_ms, 2),
        "peak_vram_mb": peak_mb,
        "per_image": per_image,
    }


if __name__ == "__main__":
    role = sys.argv[1]
    imgs = get_test_images()
    if role == "yolo":
        out = [
            bench_yolo("yolov8n.pt", imgs),
            bench_yolo("yolov8s.pt", imgs),
            bench_yolo("yolo26n.pt", imgs),
            bench_yolo("yolo26s.pt", imgs),
        ]
    elif role == "la-hybrid":
        out = [bench_locateanything("hybrid", imgs)]
    elif role == "la-fast":
        out = [bench_locateanything("fast", imgs)]
    else:
        raise SystemExit(f"Unknown mode: {role}")
    print(json.dumps(out, indent=2))
