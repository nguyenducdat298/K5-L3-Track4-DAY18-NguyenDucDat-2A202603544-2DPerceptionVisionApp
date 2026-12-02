#!/usr/bin/env python3
"""2D Scene Counting & Crowding-Alert App powered by LocateAnything-3B / LocateAnything-Vision."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any

import gradio as gr
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoProcessor, AutoTokenizer

from scene_logic import compute_scene_decisions, generate_raw_prompt, parse_mixed_results

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_PATH = os.environ.get("MODEL_PATH", "nvidia/LocateAnything-3B")
ATTN_IMPL = os.environ.get("ATTN_IMPL", "sdpa")


def _load_font(size: int = 18) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def get_color_for_label(label: str) -> tuple[int, int, int]:
    colors = [
        (8, 145, 178),
        (220, 38, 38),
        (22, 163, 74),
        (37, 99, 235),
        (217, 119, 6),
        (147, 51, 234),
    ]
    return colors[sum(ord(c) for c in label) % len(colors)]


def resize_image_short_side(image: Image.Image, short_side_size: int) -> Image.Image:
    w, h = image.size
    if min(w, h) <= short_side_size:
        return image
    if w <= h:
        new_w = short_side_size
        new_h = max(1, int(h * (new_w / w)))
    else:
        new_h = short_side_size
        new_w = max(1, int(w * (new_h / h)))
    return image.resize((new_w, new_h), Image.BILINEAR)


def draw_annotations(
    image: Image.Image,
    results: list[dict[str, Any]],
    decision: dict[str, Any] | None = None,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    img_rgba = image.convert("RGBA")
    overlay = Image.new("RGBA", img_rgba.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(18)
    w_img, h_img = image.size

    pixel_results: list[dict[str, Any]] = []
    parsed: list[tuple[Any, ...]] = []

    for res in results:
        label = str(res.get("label", "object"))
        color = get_color_for_label(label)
        c = res.get("coords", [])
        if res.get("type") == "point" and len(c) >= 2:
            cx = max(0.0, min(float(w_img), c[0] * w_img / 1000.0))
            cy = max(0.0, min(float(h_img), c[1] * h_img / 1000.0))
            parsed.append(("point", label, color, cx, cy))
            pixel_results.append({"label": label, "type": "point", "norm": [round(c[0], 1), round(c[1], 1)], "px": [round(cx, 1), round(cy, 1)]})
        elif len(c) >= 4:
            x1 = max(0.0, min(float(w_img), c[0] * w_img / 1000.0))
            y1 = max(0.0, min(float(h_img), c[1] * h_img / 1000.0))
            x2 = max(0.0, min(float(w_img), c[2] * w_img / 1000.0))
            y2 = max(0.0, min(float(h_img), c[3] * h_img / 1000.0))
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            parsed.append(("box", label, color, x1, y1, x2, y2))
            pixel_results.append({
                "label": label,
                "type": "box",
                "norm_1000": [round(v, 1) for v in c[:4]],
                "px_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            })

    for item in parsed:
        if item[0] == "box":
            _, _, color, x1, y1, x2, y2 = item
            draw.rectangle([x1, y1, x2, y2], fill=color + (55,), outline=color, width=3)
        else:
            _, _, color, cx, cy = item
            r = 9
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline="white", width=2)

    for item in parsed:
        if item[0] == "box":
            _, label, color, x1, y1, x2, y2 = item
            tb = draw.textbbox((0, 0), label, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            tag_y = y1 - th - 10 if y1 - th - 10 >= 0 else min(float(h_img - th - 8), y2 + 2)
            draw.rectangle([x1, tag_y, x1 + tw + 12, tag_y + th + 8], fill=color)
            draw.text((x1 + 6, tag_y + 4), label, fill="white", font=font)

    combined = Image.alpha_composite(img_rgba, overlay).convert("RGB")
    return combined, pixel_results


class LocateAnythingService:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self._lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = (
            AutoModel.from_pretrained(
                model_path,
                torch_dtype=self.dtype,
                _attn_implementation=ATTN_IMPL,
                trust_remote_code=True,
            )
            .to(self.device)
            .eval()
        )
        self._patch_moonvit_sdpa()

    def _patch_moonvit_sdpa(self) -> None:
        vit_mod = sys.modules.get(self.model.vision_model.__module__)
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

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        prompt: str,
        generation_mode: str = "hybrid",
        max_new_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> tuple[str, str]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos, return_tensors="pt").to(self.device)

        pixel_values = inputs["pixel_values"].to(self.dtype)
        with self._lock:
            result = self.model.generate(
                pixel_values=pixel_values,
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                image_grid_hws=inputs.get("image_grid_hws"),
                tokenizer=self.tokenizer,
                max_new_tokens=int(max_new_tokens),
                use_cache=True,
                generation_mode=generation_mode,
                temperature=float(temperature),
                do_sample=float(temperature) > 0,
                top_p=float(top_p),
                repetition_penalty=1.1,
                verbose=False,
            )

        if isinstance(result, tuple) and len(result) >= 3:
            return str(result[0]), str(result[2])
        if isinstance(result, tuple):
            return str(result[0]), ""
        return str(result), ""


_SERVICE: LocateAnythingService | None = None


def get_service() -> LocateAnythingService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = LocateAnythingService(MODEL_PATH)
    return _SERVICE


def run_inference(
    image: Image.Image | None,
    task_type: str,
    query: str,
    generation_mode: str,
    alert_class: str,
    alert_threshold: int,
    short_side: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
):
    if image is None:
        raise gr.Error("Please upload an image first.")
    orig_img = image.convert("RGB")
    proc_img = resize_image_short_side(orig_img, int(short_side)) if short_side > 0 else orig_img
    prompt = generate_raw_prompt(task_type, query)

    t0 = time.perf_counter()
    raw_text, _ = get_service().predict(
        proc_img,
        prompt,
        generation_mode=generation_mode,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    elapsed = time.perf_counter() - t0

    category_str = "</c>".join(c.strip() for c in (query or "").split(",") if c.strip())
    parsed = parse_mixed_results(raw_text, category_str=category_str)
    annotated_img, pixel_results = draw_annotations(orig_img, parsed)
    decision = compute_scene_decisions(
        pixel_results,
        orig_img.width,
        orig_img.height,
        alert_class=alert_class,
        alert_threshold=int(alert_threshold),
    )
    decision["latency_s"] = round(elapsed, 3)

    badge_color = "#dc2626" if decision["alert_triggered"] else "#15803d"
    summary_html = (
        f"<div style='padding:10px 14px;border-radius:8px;background:{badge_color};color:#fff;font-weight:700;'>"
        f"{decision['status']} ({decision['alert_rule']}) | Counts: {decision['counts_by_class']} | "
        f"Box Coverage: {decision['coverage_pct']}% | Latency: {decision['latency_s']}s"
        f"</div>"
    )
    return annotated_img, summary_html, json.dumps({"decision": decision, "detections": pixel_results}, indent=2, ensure_ascii=False), raw_text


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="2D Scene Counter & Crowding Alert") as demo:
        gr.Markdown(
            "# 2D Perception App: Counting & Crowding Alert\n"
            "Detects target classes, counts instances per category, computes frame area coverage, and triggers threshold alerts."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp_image = gr.Image(type="pil", label="Input Image")
                task_type = gr.Dropdown(
                    choices=["Detection", "Grounding", "OCR", "GUI", "Pointing", "Custom Prompt"],
                    value="Detection",
                    label="Task",
                )
                query = gr.Textbox(value="person, bus, car", label="Target Classes / Query")
                alert_class = gr.Textbox(value="person", label="Alert Target Class")
                alert_threshold = gr.Slider(1, 20, value=4, step=1, label="Crowding Alert Threshold (>=)")
                generation_mode = gr.Radio(choices=["hybrid", "fast", "slow"], value="hybrid", label="Decoding Mode")
                with gr.Accordion("Advanced", open=False):
                    short_side = gr.Slider(256, 1536, value=1024, step=64, label="Max Short-Side Resize (px)")
                    max_new_tokens = gr.Slider(256, 8192, value=4096, step=256, label="Max New Tokens")
                    temperature = gr.Slider(0.0, 1.2, value=0.7, step=0.05, label="Temperature")
                    top_p = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p")
                run_btn = gr.Button("Analyze Scene", variant="primary")
            with gr.Column(scale=1):
                out_image = gr.Image(type="pil", label="Annotated Output")
                summary_html = gr.HTML(label="Count & Alert Decision")
                out_json = gr.Code(language="json", label="Decision & Coordinates JSON")
                raw_output = gr.Textbox(label="Raw Model Output", lines=4, interactive=False)

        run_btn.click(
            fn=run_inference,
            inputs=[inp_image, task_type, query, generation_mode, alert_class, alert_threshold, short_side, max_new_tokens, temperature, top_p],
            outputs=[out_image, summary_html, out_json, raw_output],
        )
    return demo


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    build_demo().queue(default_concurrency_limit=1).launch(server_name="0.0.0.0", server_port=port, show_error=True)
