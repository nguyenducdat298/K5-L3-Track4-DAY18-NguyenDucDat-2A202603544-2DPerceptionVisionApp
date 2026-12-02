#!/usr/bin/env python3
"""LocateAnything-Vision: Vision-Only Class-Conditioned Detector from design.md.

Extracts only the pretrained Moon-ViT vision backbone from LocateAnything-3B
(discarding Qwen2.5 LLM, text tokenizer, and MLP projector) and attaches a
single-step O(1) class-conditioned DETR-style detection head supporting:
  - Mode A: Visual Exemplar (with optional prototype caching)
  - Mode B: Learnable Class ID Prototype Bank
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file


def _patch_moonvit_sdpa(vit_model: nn.Module) -> None:
    """Replace dense O(M^2) mask allocation in MoonViT SDPA with maskless SDPA."""
    vit_mod = sys.modules.get(vit_model.__class__.__module__)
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


def load_pretrained_moonvit(
    model_dir: str | Path,
    dtype: torch.dtype = torch.bfloat16,
):
    """Load only Moon-ViT config, image processor, and weights (no Qwen2.5 LLM)."""
    model_path = Path(model_dir)
    if str(model_path) not in sys.path:
        sys.path.insert(0, str(model_path))

    from configuration_locateanything import LocateAnythingConfig
    from image_processing_locateanything import LocateAnythingImageProcessor
    from modeling_vit import MoonVitPretrainedModel

    cfg = LocateAnythingConfig.from_pretrained(str(model_path))
    cfg.vision_config._attn_implementation = "sdpa"
    vit = MoonVitPretrainedModel(cfg.vision_config).to(dtype=dtype)

    index_file = model_path / "model.safetensors.index.json"
    if index_file.is_file():
        idx = json.loads(index_file.read_text(encoding="utf-8"))
        shards = sorted(
            set(v for k, v in idx["weight_map"].items() if k.startswith("vision_model."))
        )
    else:
        shards = ["model.safetensors"]

    state_dict: dict[str, torch.Tensor] = {}
    for shard in shards:
        for k, v in load_file(str(model_path / shard)).items():
            if k.startswith("vision_model."):
                state_dict[k[len("vision_model.") :]] = v
    vit.load_state_dict(state_dict, strict=True)
    _patch_moonvit_sdpa(vit)

    processor = LocateAnythingImageProcessor(
        patch_size=cfg.vision_config.patch_size,
        merge_kernel_size=cfg.vision_config.merge_kernel_size,
        in_token_limit=4096,
    )
    merged_dim = (
        cfg.vision_config.hidden_size
        * cfg.vision_config.merge_kernel_size[0]
        * cfg.vision_config.merge_kernel_size[1]
    )
    return vit, processor, merged_dim, cfg.vision_config


class Sinusoidal2DPosEmb(nn.Module):
    """2D sinusoidal positional encoding matching MoonViT merged spatial grids."""

    def __init__(self, hidden_dim: int = 256, temperature: float = 10000.0):
        super().__init__()
        if hidden_dim % 4 != 0:
            raise ValueError("hidden_dim must be divisible by 4 for 2D pos emb.")
        self.hidden_dim = hidden_dim
        self.temperature = temperature

    def forward(
        self, h: int, w: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        dim_t = torch.arange(
            self.hidden_dim // 4, device=device, dtype=torch.float32
        )
        dim_t = self.temperature ** (2 * dim_t / (self.hidden_dim // 2))
        y_pos = torch.linspace(0, 1, steps=h, device=device, dtype=torch.float32) * 2 * math.pi
        x_pos = torch.linspace(0, 1, steps=w, device=device, dtype=torch.float32) * 2 * math.pi
        grid_y, grid_x = torch.meshgrid(y_pos, x_pos, indexing="ij")
        pos_y = grid_y.reshape(-1, 1) / dim_t.view(1, -1)
        pos_x = grid_x.reshape(-1, 1) / dim_t.view(1, -1)
        emb = torch.cat(
            [pos_y.sin(), pos_y.cos(), pos_x.sin(), pos_x.cos()], dim=-1
        )
        return emb.to(dtype=dtype)


class LocateAnythingVision(nn.Module):
    """Vision-only class-conditioned parallel detector built on Moon-ViT."""

    def __init__(
        self,
        moon_vit: nn.Module,
        vit_dim: int = 4608,
        num_queries: int = 100,
        hidden_dim: int = 256,
        num_decoder_layers: int = 3,
        num_known_classes: int = 80,
        merge_kernel_size: tuple[int, int] = (2, 2),
    ):
        super().__init__()
        self.backbone = moon_vit
        self.vit_dim = vit_dim
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.merge_kernel_size = merge_kernel_size

        self.visual_proj = nn.Sequential(
            nn.Linear(vit_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb_2d = Sinusoidal2DPosEmb(hidden_dim)

        # Input 2A: Visual Exemplar Attention Pooling
        self.exemplar_pool_q = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.exemplar_attn = nn.MultiheadAttention(
            hidden_dim, num_heads=8, batch_first=True
        )

        # Input 2B: Learnable Class Prototype Bank
        self.class_bank = nn.Embedding(num_known_classes, hidden_dim)

        # Query conditioning + lightweight Transformer Decoder
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.query_class_cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads=8, batch_first=True
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # Parallel prediction heads
        self.box_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )
        self.class_proj_q = nn.Linear(hidden_dim, hidden_dim)
        self.class_proj_k = nn.Linear(hidden_dim, hidden_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-2.0))

    def _encode_vit_tokens(
        self, pixel_values: torch.Tensor, grid_hws: torch.Tensor
    ) -> torch.Tensor:
        """Run MoonViT and project list of [M_i, vit_dim] outputs to [B, M, D]."""
        feats_list = self.backbone(pixel_values=pixel_values, grid_hws=grid_hws)
        proj_list = []
        for idx, feats in enumerate(feats_list):
            proj = self.visual_proj(feats)
            gh = int(grid_hws[idx, 0].item()) // self.merge_kernel_size[0]
            gw = int(grid_hws[idx, 1].item()) // self.merge_kernel_size[1]
            if gh * gw == proj.shape[0]:
                proj = proj + self.pos_emb_2d(gh, gw, proj.device, proj.dtype)
            proj_list.append(proj)
        return torch.stack(proj_list, dim=0)

    def encode_class_input(
        self,
        class_pixel_values: Optional[torch.Tensor] = None,
        class_grid_hws: Optional[torch.Tensor] = None,
        batch_size: int = 1,
        num_active_classes: int = 1,
        class_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build normalized prototype vectors P: [B, K_active, D] without text."""
        if class_pixel_values is not None and class_grid_hws is not None:
            feats = self._encode_vit_tokens(class_pixel_values, class_grid_hws)
            pool_q = self.exemplar_pool_q.expand(feats.shape[0], -1, -1)
            proto, _ = self.exemplar_attn(pool_q, feats, feats)
            proto = proto.view(batch_size, num_active_classes, self.hidden_dim)
            return F.normalize(proto, dim=-1)

        if class_ids is not None:
            return F.normalize(self.class_bank(class_ids), dim=-1)

        raise ValueError("Provide either exemplar inputs or class_ids.")

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_hws: torch.Tensor,
        class_ids: Optional[torch.Tensor] = None,
        class_pixel_values: Optional[torch.Tensor] = None,
        class_grid_hws: Optional[torch.Tensor] = None,
        num_active_classes: Optional[int] = None,
        cached_prototypes: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vis_feats = self._encode_vit_tokens(pixel_values, grid_hws)
        bsz = vis_feats.shape[0]

        if cached_prototypes is not None:
            prototypes = cached_prototypes
        else:
            k_active = (
                num_active_classes
                if num_active_classes is not None
                else (class_ids.shape[1] if class_ids is not None else 1)
            )
            prototypes = self.encode_class_input(
                class_pixel_values=class_pixel_values,
                class_grid_hws=class_grid_hws,
                batch_size=bsz,
                num_active_classes=k_active,
                class_ids=class_ids,
            )

        queries = self.query_embed.weight.unsqueeze(0).expand(bsz, -1, -1)
        cond_q, _ = self.query_class_cross_attn(queries, prototypes, prototypes)
        queries = queries + cond_q

        hs = self.decoder(tgt=queries, memory=vis_feats)
        pred_boxes = self.box_head(hs).sigmoid()

        q_emb = F.normalize(self.class_proj_q(hs), dim=-1)
        k_emb = F.normalize(self.class_proj_k(prototypes), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        pred_logits = scale * torch.bmm(q_emb, k_emb.transpose(1, 2)) + self.logit_bias
        return pred_boxes, pred_logits


def patchify_fixed_tensor(
    img_tensor: torch.Tensor,
    patch_size: int = 14,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU patchify for a normalized [B, 3, H, W] tensor (H, W divisible by 2*patch_size)."""
    bsz, ch, h, w = img_tensor.shape
    gh, gw = h // patch_size, w // patch_size
    patches = img_tensor.reshape(bsz, ch, gh, patch_size, gw, patch_size)
    patches = patches.permute(0, 2, 4, 1, 3, 5).contiguous()
    patches = patches.view(bsz * gh * gw, ch, patch_size, patch_size)
    grid_hws = torch.tensor([[gh, gw]] * bsz, device=img_tensor.device, dtype=torch.long)
    return patches, grid_hws


def preprocess_pil_fixed(
    images: list[Image.Image],
    target_size: int = 644,
    patch_size: int = 14,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize PIL image(s) to fixed (target_size, target_size) and patchify on GPU."""
    import torchvision.transforms.functional as TF

    if target_size % (2 * patch_size) != 0:
        raise ValueError(f"target_size ({target_size}) must be a multiple of {2 * patch_size}.")

    tensors = []
    for im in images:
        resized = im.convert("RGB").resize((target_size, target_size), Image.Resampling.BICUBIC)
        t = TF.to_tensor(resized)
        t = TF.normalize(t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        tensors.append(t)
    batch = torch.stack(tensors, dim=0).to(device=device, dtype=dtype)
    return patchify_fixed_tensor(batch, patch_size=patch_size)


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Compute GIoU matrix [N, M] for xyxy boxes."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter + 1e-6
    iou = inter / union

    c_lt = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    c_rb = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    c_wh = (c_rb - c_lt).clamp(min=0)
    c_area = c_wh[:, :, 0] * c_wh[:, :, 1] + 1e-6
    return iou - (c_area - union) / c_area


def hungarian_match_single(
    pred_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_boxes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bipartite matching for a single image (uses scipy if available, else greedy)."""
    if gt_boxes.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=pred_boxes.device)
        return empty, empty

    probs = pred_logits.sigmoid()
    cost_cls = -probs[:, gt_labels]
    cost_l1 = torch.cdist(pred_boxes, gt_boxes, p=1)
    cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(gt_boxes))
    cost = (2.0 * cost_cls + 5.0 * cost_l1 + 2.0 * cost_giou).detach().float().cpu()

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(cost.numpy())
        return (
            torch.as_tensor(row_ind, dtype=torch.long, device=pred_boxes.device),
            torch.as_tensor(col_ind, dtype=torch.long, device=pred_boxes.device),
        )
    except Exception:
        used_rows = set()
        used_cols = set()
        pairs = []
        flat_order = torch.argsort(cost.reshape(-1))
        n_cols = cost.shape[1]
        for idx in flat_order.tolist():
            r, c = divmod(idx, n_cols)
            if r not in used_rows and c not in used_cols:
                used_rows.add(r)
                used_cols.add(c)
                pairs.append((r, c))
                if len(pairs) == min(cost.shape):
                    break
        rows = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=pred_boxes.device)
        cols = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=pred_boxes.device)
        return rows, cols


def compute_detection_loss(
    pred_boxes: torch.Tensor,
    pred_logits: torch.Tensor,
    targets: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Focal BCE + L1 + GIoU loss as specified in design.md Section 4.2."""
    bsz, num_q, num_cls = pred_logits.shape
    target_cls = torch.zeros_like(pred_logits)
    matched_preds = []
    matched_gts = []

    for b in range(bsz):
        gt_b = targets[b]["boxes"]
        gt_l = targets[b]["labels"]
        r_idx, c_idx = hungarian_match_single(pred_logits[b], pred_boxes[b], gt_l, gt_b)
        if r_idx.numel() > 0:
            target_cls[b, r_idx, gt_l[c_idx]] = 1.0
            matched_preds.append(pred_boxes[b, r_idx])
            matched_gts.append(gt_b[c_idx])

    # Sigmoid focal loss
    p = pred_logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(pred_logits, target_cls, reduction="none")
    p_t = p * target_cls + (1 - p) * (1 - target_cls)
    alpha_t = 0.25 * target_cls + 0.75 * (1 - target_cls)
    loss_cls = (alpha_t * ((1 - p_t) ** 2.0) * ce).sum() / max(1, sum(len(t["boxes"]) for t in targets))

    if matched_preds:
        mp = torch.cat(matched_preds, dim=0)
        mg = torch.cat(matched_gts, dim=0)
        loss_l1 = F.l1_loss(mp, mg, reduction="mean")
        giou = torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(mp), box_cxcywh_to_xyxy(mg)))
        loss_giou = (1.0 - giou).mean()
    else:
        loss_l1 = pred_boxes.sum() * 0.0
        loss_giou = pred_boxes.sum() * 0.0

    total = 2.0 * loss_cls + 5.0 * loss_l1 + 2.0 * loss_giou
    return {"total": total, "cls": loss_cls, "l1": loss_l1, "giou": loss_giou}
