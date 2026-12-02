#!/usr/bin/env python3
"""Try design.md (LocateAnything-Vision) and benchmark against LocateAnything-3B / YOLO."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from locateanything_vision import (
    LocateAnythingVision,
    box_cxcywh_to_xyxy,
    compute_detection_loss,
    generalized_box_iou,
    load_pretrained_moonvit,
    preprocess_pil_fixed,
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models" / "LocateAnything-3B"


def get_images() -> list[tuple[str, Image.Image]]:
    import ultralytics

    ul_assets = Path(ultralytics.__file__).resolve().parent / "assets"
    items = []
    for name, path in (
        ("bus.jpg", ul_assets / "bus.jpg"),
        ("zidane.jpg", ul_assets / "zidane.jpg"),
        ("teaser.jpg", MODEL_DIR / "assets" / "teaser.jpg"),
    ):
        if path.is_file():
            items.append((name, Image.open(path).convert("RGB")))
    return items


def build_teacher_targets_and_exemplars(
    images: dict[str, Image.Image], device: torch.device
) -> tuple[list[dict[str, torch.Tensor]], list[Image.Image]]:
    """Use ground-truth/teacher boxes from LocateAnything-3B run on bus.jpg & zidane.jpg."""
    # From our earlier LocateAnything-3B hybrid run (normalized 0..1000 xyxy):
    # bus.jpg: person [0,510,98,809], [62,368,305,836], [276,376,427,796], [824,364,1000,814]; bus [1,226,803,760]
    # zidane.jpg: person [95,279,900,998], [584,58,888,998]; tie [339,606,412,998], [770,435,889,979]
    # Note: let's read actual bus box from bus.jpg via simple proportion or exact coords:
    bus_xyxy_1000 = [
        (0, [0, 510, 98, 809]),
        (0, [62, 368, 305, 836]),
        (0, [276, 376, 427, 796]),
        (0, [824, 364, 1000, 814]),
        (1, [10, 230, 805, 760]),
    ]
    zid_xyxy_1000 = [
        (0, [95, 279, 900, 998]),
        (0, [584, 58, 888, 998]),
        (2, [339, 606, 412, 998]),
        (2, [770, 435, 889, 979]),
    ]

    def to_cxcywh(items):
        labels = torch.tensor([c for c, _ in items], dtype=torch.long, device=device)
        boxes = []
        for _, (x1, y1, x2, y2) in items:
            boxes.append([
                (x1 + x2) / 2000.0,
                (y1 + y2) / 2000.0,
                (x2 - x1) / 1000.0,
                (y2 - y1) / 1000.0,
            ])
        return {"labels": labels, "boxes": torch.tensor(boxes, dtype=torch.float32, device=device)}

    targets = [to_cxcywh(bus_xyxy_1000), to_cxcywh(zid_xyxy_1000)]

    # Crop visual exemplars (Mode A) for class 0=person, 1=bus, 2=tie
    bus_im = images["bus.jpg"]
    bw, bh = bus_im.size
    person_crop = bus_im.crop((int(0.062 * bw), int(0.368 * bh), int(0.305 * bw), int(0.836 * bh)))
    bus_crop = bus_im.crop((int(0.01 * bw), int(0.23 * bh), int(0.805 * bw), int(0.76 * bh)))
    zid_im = images["zidane.jpg"]
    zw, zh = zid_im.size
    tie_crop = zid_im.crop((int(0.339 * zw), int(0.606 * zh), int(0.412 * zw), int(0.998 * zh)))

    return targets, [person_crop, bus_crop, tie_crop]


def run_stage1_poc(model: LocateAnythingVision, images: dict[str, Image.Image]) -> dict[str, Any]:
    """Verify Stage-1 training (frozen MoonViT + trainable Detection Head) per design.md Sec 4."""
    device = torch.device("cuda")
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    head_params = [p for p in model.parameters() if p.requires_grad]

    targets, exemplars = build_teacher_targets_and_exemplars(images, device)
    pv_imgs, g_imgs = preprocess_pil_fixed([images["bus.jpg"], images["zidane.jpg"]], target_size=644, device=device, dtype=torch.bfloat16)
    pv_ex, g_ex = preprocess_pil_fixed(exemplars, target_size=140, device=device, dtype=torch.bfloat16)

    optimizer = torch.optim.AdamW(head_params, lr=5e-4, weight_decay=1e-4)
    model.train()
    losses = []
    t0 = time.perf_counter()
    for step in range(80):
        optimizer.zero_grad(set_to_none=True)
        # Alternate Mode B (Class IDs) and Mode A (Visual Exemplar)
        if step % 2 == 0:
            c_ids = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long, device=device)
            pred_boxes, pred_logits = model(pv_imgs, g_imgs, class_ids=c_ids)
        else:
            # Replicate 3 exemplars across batch=2
            pv_ex_b = pv_ex.repeat(2, 1, 1, 1)
            g_ex_b = g_ex.repeat(2, 1)
            pred_boxes, pred_logits = model(
                pv_imgs, g_imgs, class_pixel_values=pv_ex_b, class_grid_hws=g_ex_b, num_active_classes=3
            )
        loss_dict = compute_detection_loss(pred_boxes.float(), pred_logits.float(), targets)
        loss_dict["total"].backward()
        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        optimizer.step()
        if step in (0, 19, 39, 59, 79):
            losses.append({
                "step": step + 1,
                "total": round(float(loss_dict["total"].item()), 4),
                "cls": round(float(loss_dict["cls"].item()), 4),
                "l1": round(float(loss_dict["l1"].item()), 4),
                "giou": round(float(loss_dict["giou"].item()), 4),
            })
    train_s = round(time.perf_counter() - t0, 2)

    # Evaluate post-Stage-1 predictions in Mode A (cached exemplar prototypes) & Mode B
    model.eval()
    with torch.inference_mode():
        cached_proto = model.encode_class_input(
            class_pixel_values=pv_ex, class_grid_hws=g_ex, batch_size=1, num_active_classes=3
        )
        pv_bus, g_bus = preprocess_pil_fixed([images["bus.jpg"]], target_size=644, device=device, dtype=torch.bfloat16)
        pb_a, pl_a = model(pv_bus, g_bus, cached_prototypes=cached_proto)
        scores_a = pl_a[0].sigmoid()
        max_scores, max_cls = scores_a.max(dim=-1)
        keep = max_scores > 0.35
        # Compare predicted boxes vs bus.jpg teacher boxes
        gt_b = targets[0]["boxes"]
        if keep.any():
            ious = generalized_box_iou(
                box_cxcywh_to_xyxy(pb_a[0, keep].float()),
                box_cxcywh_to_xyxy(gt_b.float()),
            )
            mean_best_iou = round(float(ious.max(dim=0).values.mean().item()), 3)
        else:
            mean_best_iou = 0.0

    return {
        "train_seconds_80steps": train_s,
        "loss_curve": losses,
        "post_train_bus_preds_gt0.35": int(keep.sum().item()),
        "post_train_bus_mean_best_giou": mean_best_iou,
    }


def benchmark_vision_variant(
    model: LocateAnythingVision,
    images: list[tuple[str, Image.Image]],
    target_size: int,
    mode: str,
    runs: int = 30,
) -> dict[str, Any]:
    device = torch.device("cuda")
    model.eval()

    # Prepare exemplars for Mode A
    ex_crops = [images[0][1].crop((50, 50, 250, 250)), images[0][1].crop((10, 120, 400, 400))]
    pv_ex, g_ex = preprocess_pil_fixed(ex_crops, target_size=140, device=device, dtype=torch.bfloat16)
    c_ids = torch.tensor([[0, 1]], dtype=torch.long, device=device)

    with torch.inference_mode():
        cached_proto = model.encode_class_input(
            class_pixel_values=pv_ex, class_grid_hws=g_ex, batch_size=1, num_active_classes=2
        )

    # Warmup
    first_im = images[0][1]
    pv_warm, g_warm = preprocess_pil_fixed([first_im], target_size=target_size, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        for _ in range(5):
            if mode == "mode_b_class_id":
                model(pv_warm, g_warm, class_ids=c_ids)
            elif mode == "mode_a_cached":
                model(pv_warm, g_warm, cached_prototypes=cached_proto)
            else:
                model(pv_warm, g_warm, class_pixel_values=pv_ex, class_grid_hws=g_ex, num_active_classes=2)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    gpu_ms_all: list[float] = []
    e2e_ms_all: list[float] = []
    per_image: dict[str, Any] = {}

    with torch.inference_mode():
        for name, pil_im in images:
            pv, ghw = preprocess_pil_fixed([pil_im], target_size=target_size, device=device, dtype=torch.bfloat16)
            gpu_lats = []
            e2e_lats = []

            for _ in range(runs):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if mode == "mode_b_class_id":
                    model(pv, ghw, class_ids=c_ids)
                elif mode == "mode_a_cached":
                    model(pv, ghw, cached_prototypes=cached_proto)
                else:
                    model(pv, ghw, class_pixel_values=pv_ex, class_grid_hws=g_ex, num_active_classes=2)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                gpu_lats.append(dt)
                gpu_ms_all.append(dt)

            for _ in range(runs):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                pv_e2e, ghw_e2e = preprocess_pil_fixed([pil_im], target_size=target_size, device=device, dtype=torch.bfloat16)
                if mode == "mode_b_class_id":
                    model(pv_e2e, ghw_e2e, class_ids=c_ids)
                elif mode == "mode_a_cached":
                    model(pv_e2e, ghw_e2e, cached_prototypes=cached_proto)
                else:
                    pv_ex_e2e, g_ex_e2e = preprocess_pil_fixed(ex_crops, target_size=140, device=device, dtype=torch.bfloat16)
                    model(pv_e2e, ghw_e2e, class_pixel_values=pv_ex_e2e, class_grid_hws=g_ex_e2e, num_active_classes=2)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                e2e_lats.append(dt)
                e2e_ms_all.append(dt)

            per_image[name] = {
                "gpu_mean_ms": round(statistics.mean(gpu_lats), 2),
                "gpu_p50_ms": round(statistics.median(gpu_lats), 2),
                "e2e_mean_ms": round(statistics.mean(e2e_lats), 2),
                "e2e_p50_ms": round(statistics.median(e2e_lats), 2),
            }

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    gpu_mean = statistics.mean(gpu_ms_all)
    e2e_mean = statistics.mean(e2e_ms_all)
    return {
        "variant": f"LocateAnything-Vision ({target_size}x{target_size}, {mode})",
        "gpu_mean_ms": round(gpu_mean, 2),
        "gpu_p50_ms": round(statistics.median(gpu_ms_all), 2),
        "gpu_fps": round(1000.0 / gpu_mean, 2),
        "e2e_mean_ms": round(e2e_mean, 2),
        "e2e_p50_ms": round(statistics.median(e2e_ms_all), 2),
        "e2e_fps": round(1000.0 / e2e_mean, 2),
        "peak_vram_mb": peak_vram_mb,
        "per_image": per_image,
    }


def main() -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    vit, _, vit_dim, vis_cfg = load_pretrained_moonvit(MODEL_DIR, dtype=torch.bfloat16)
    model = LocateAnythingVision(
        moon_vit=vit,
        vit_dim=vit_dim,
        num_queries=100,
        hidden_dim=256,
        num_decoder_layers=3,
        num_known_classes=80,
        merge_kernel_size=tuple(vis_cfg.merge_kernel_size),
    ).to(device="cuda", dtype=torch.bfloat16)
    load_s = round(time.perf_counter() - t_load0, 2)

    backbone_m = round(sum(p.numel() for p in model.backbone.parameters()) / 1e6, 2)
    total_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    head_m = round(total_m - backbone_m, 2)

    images_list = get_images()
    images_dict = dict(images_list)

    stage1_res = run_stage1_poc(model, images_dict)

    benchmarks = [
        benchmark_vision_variant(model, images_list, target_size=644, mode="mode_b_class_id", runs=30),
        benchmark_vision_variant(model, images_list, target_size=644, mode="mode_a_cached", runs=30),
        benchmark_vision_variant(model, images_list, target_size=644, mode="mode_a_uncached", runs=30),
        benchmark_vision_variant(model, images_list, target_size=532, mode="mode_b_class_id", runs=30),
    ]

    report = {
        "load_s": load_s,
        "params_m": {"backbone_moonvit": backbone_m, "vision_head": head_m, "total": total_m},
        "stage1_distillation_poc": stage1_res,
        "benchmarks": benchmarks,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
