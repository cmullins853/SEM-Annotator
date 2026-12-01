"""
Unified Image Inference for Texture-SHF Segmentation & Classification Models (`ml/infer_images.py`).

Supports all `shf_exp` model backbones (`sam`, `vit`, `swin`, `swinv2`, `dinov3`, `rfdetr`)
and all SHF patchification protocols (`base`, `canny`, `bth`, `wavelet`, `localvar`, `psd`,
`intensity`, `uniform`) for both:
  - **Segmentation** (`--task segmentation` or auto-detected): produces full-resolution
    binary masks, optional probability maps, blended overlays (with optional QuadTree leaf
    grid visualization), seamless tiled stitching (`--tile-size`, `--tile-overlap`), and
    `segmentation_summary.csv`.
  - **Classification** (`--task classification` or auto-detected): produces class
    predictions, confidence scores, top-k rankings, `predictions.csv`, `predictions.json`,
    annotated preview images, and automatic accuracy reporting when input subfolders match
    the trained class names.

Examples:
  python -m ml.infer_images --input path/to/images --weights path/to/best_model_sam.pth --output-dir seg_preds
  python -m ml.infer_images --input path/to/images --weights path/to/best_model_vit.pth --output-dir cls_preds
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure project root is in sys.path when run directly (`python ml/infer_images.py ...`)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ml.sam_infer_diameters import (
    HAS_DEPTH_ANYTHING,
    IMAGE_EXTS,
    SUPPORTED_MODELS,
    apply_depth_mask,
    derive_fixed_length,
    enforce_len,
    infer_params_from_weights,
    load_image_rgb,
    load_model as _load_segmentation_model,
    resolve_device,
)
from ml.shf.shf import (
    ALL_SHF_METHODS,
    ImagePatchify,
    extract_shf_patches_from_image,
)
from ml.train.train_classification import (
    build_classifier_exp,
    prepare_cls_batch_on_device,
)
from ml.train.train_comparison import (
    extract_uniform_patches,
    reconstruct_batch_preds,
)

if HAS_DEPTH_ANYTHING:
    from scripts.depth_anything_remover import DepthAnythingPredictor


@dataclass
class LoadedSHFModel:
    model: nn.Module
    task: str  # "segmentation" or "classification"
    model_name: str
    method: str
    target_size: int
    patch_size: int
    fixed_length: int
    coverage: float
    classes: List[str]
    is_pixel_model: bool
    device: torch.device
    extract_on: str = "gpu"
    score_mode: str = "density"
    continuous_saliency: bool = True
    invert: Optional[bool] = None
    texture_threshold: Optional[int] = None
    blur_ksize: int = 3
    canny_t1: int = 100
    mixed_precision: str = "auto"


def _autocast_ctx(device: torch.device, mixed_precision: str):
    if device.type != "cuda" or mixed_precision == "no":
        return nullcontext()
    if mixed_precision == "auto":
        dt = (
            torch.bfloat16
            if (hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
            else torch.float16
        )
    elif mixed_precision == "bf16":
        dt = torch.bfloat16
    else:
        dt = torch.float16
    return torch.amp.autocast("cuda", dtype=dt)


def _normalize_state_dict(raw_sd: dict) -> dict:
    out = {}
    for k, v in raw_sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        out[k] = v
    return out


def _detect_task(bundle, state_dict: dict, requested_task: str = "auto") -> str:
    if requested_task in ("segmentation", "classification"):
        return requested_task
    if isinstance(bundle, dict):
        if bundle.get("task") in ("segmentation", "classification"):
            return str(bundle["task"])
        if "classes" in bundle or "best_val_acc" in bundle:
            return "classification"
        if "best_val_iou" in bundle or "best_val_dice" in bundle:
            return "segmentation"

    seg_prefixes = (
        "mask_decoder.",
        "token_head.",
        "decoder.",
        "model.decoder.",
        "model.head.fusion.",
        "head.fusion.",
        "model.laterals.",
    )
    if any(k.startswith(seg_prefixes) for k in state_dict):
        return "segmentation"

    if ("head.weight" in state_dict and state_dict["head.weight"].ndim == 2) or (
        "backbone.head.weight" in state_dict and state_dict["backbone.head.weight"].ndim == 2
    ):
        return "classification"

    return "segmentation"


def _detect_model_name_from_state_dict(state_dict: dict, task: str) -> Optional[str]:
    keys = list(state_dict.keys())
    if any("cpb_mlp" in k or "logit_scale" in k for k in keys):
        return "swinv2"
    if any(k.startswith("shf_patch_embed.") or "relative_position_bias_table" in k for k in keys):
        return "swin"
    if any(k.startswith(("model.backbone.neck.", "backbone.neck.", "model.head.fusion.")) for k in keys):
        return "rfdetr"
    if any(k.startswith("encoder.patch_proj.") for k in keys):
        # DinoSHFEncoderExp (rfdetr cls) uses `.n1.` whereas DinoSHFBackboneExp (dinov3) uses `.norm1.`
        if any(".n1.weight" in k for k in keys):
            return "rfdetr"
        return "dinov3"
    return None


def _infer_cls_dims_from_state_dict(state_dict: dict) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    num_classes = None
    if "head.weight" in state_dict and state_dict["head.weight"].ndim == 2:
        num_classes = int(state_dict["head.weight"].shape[0])
    elif "backbone.head.weight" in state_dict and state_dict["backbone.head.weight"].ndim == 2:
        num_classes = int(state_dict["backbone.head.weight"].shape[0])

    embed_dim = None
    for k in ("encoder.cls_token", "shf_patch_embed.weight"):
        if k in state_dict:
            embed_dim = int(state_dict[k].shape[-1] if k.endswith("cls_token") else state_dict[k].shape[0])
            break

    block_idxs = []
    for k in state_dict:
        m = re.search(r"encoder\.blocks\.(\d+)\.", k)
        if m:
            block_idxs.append(int(m.group(1)))
    depth = (max(block_idxs) + 1) if block_idxs else None
    return num_classes, embed_dim, depth


def _parse_classes_arg(classes_arg: Optional[str], default_classes: Optional[Sequence[str]], num_classes: int) -> List[str]:
    if classes_arg:
        p = Path(classes_arg)
        if p.is_file():
            if p.suffix.lower() == ".json":
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    return [str(x) for x in loaded]
                if isinstance(loaded, dict):
                    return [str(loaded[k]) for k in sorted(loaded.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))]
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return lines
        parts = [c.strip() for c in classes_arg.split(",") if c.strip()]
        if parts:
            return parts
    if default_classes and len(default_classes) == num_classes:
        return [str(c) for c in default_classes]
    return [f"class_{i}" for i in range(num_classes)]


def load_shf_checkpoint(
    weights_path: str | Path,
    device: str | torch.device = "auto",
    task: str = "auto",
    model_name: Optional[str] = None,
    method: Optional[str] = None,
    coverage: Optional[float] = None,
    target_size: Optional[int] = None,
    patch_size: Optional[int] = None,
    backbone_scale: Optional[str] = None,
    embed_dim: Optional[int] = None,
    depth: Optional[int] = None,
    num_heads: Optional[int] = None,
    sam_window_tokens: Optional[int] = None,
    spatial_decoder: Optional[bool] = None,
    classes_override: Optional[str] = None,
    extract_on: str = "gpu",
    score_mode: Optional[str] = None,
    continuous_saliency: Optional[bool] = None,
    invert: Optional[bool] = None,
    texture_threshold: Optional[int] = None,
    blur_ksize: int = 3,
    canny_t1: int = 100,
    mixed_precision: str = "auto",
) -> LoadedSHFModel:
    """Load any `shf_exp` segmentation or classification checkpoint for image inference."""
    w_path = Path(weights_path)
    if not w_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {w_path}")

    dev = resolve_device(device) if isinstance(device, str) else device
    bundle = torch.load(str(w_path), map_location="cpu", weights_only=False)
    if isinstance(bundle, dict) and "model_state" in bundle:
        state_dict = _normalize_state_dict(bundle["model_state"])
        ckpt_args = bundle.get("args", {}) or {}
    elif isinstance(bundle, dict):
        state_dict = _normalize_state_dict(bundle)
        ckpt_args = {}
    else:
        raise TypeError(f"Unsupported checkpoint payload in {w_path}")

    resolved_task = _detect_task(bundle, state_dict, requested_task=task)
    path_model, path_method, path_cov = infer_params_from_weights(w_path)
    sd_model = _detect_model_name_from_state_dict(state_dict, resolved_task)

    default_arch = "vit" if resolved_task == "classification" else "sam"
    resolved_model = (
        model_name
        or ckpt_args.get("model")
        or sd_model
        or path_model
        or default_arch
    ).lower()

    ckpt_meth = ckpt_args.get("method")
    if ckpt_meth and str(ckpt_meth).startswith("AP-texture-"):
        ckpt_meth = str(ckpt_meth).replace("AP-texture-", "")
    resolved_method = (method or ckpt_meth or path_method or "bth").lower()

    resolved_target_size = int(target_size or ckpt_args.get("target_size", 1024))
    resolved_patch_size = int(patch_size or ckpt_args.get("patch_size", 16))
    resolved_cov = float(coverage if coverage is not None else (ckpt_args.get("coverage") or path_cov or 0.30))

    fl_match = re.search(r"_fl(\d+)(?:_|$)", w_path.parent.name.lower())
    if "fixed_length" in ckpt_args and coverage is None:
        resolved_fl = int(ckpt_args["fixed_length"])
    elif fl_match and coverage is None:
        resolved_fl = int(fl_match.group(1))
    else:
        resolved_fl = derive_fixed_length(resolved_target_size, resolved_patch_size, resolved_cov, resolved_method)

    resolved_score_mode = score_mode or ckpt_args.get("score_mode", "density")
    resolved_cont_sal = bool(
        continuous_saliency if continuous_saliency is not None else ckpt_args.get("continuous_saliency", True)
    )
    resolved_inv = invert if invert is not None else ckpt_args.get("inv", None)
    resolved_tex_thresh = texture_threshold if texture_threshold is not None else ckpt_args.get("texture_threshold", None)

    if resolved_task == "classification":
        sd_num_cls, sd_dim, sd_depth = _infer_cls_dims_from_state_dict(state_dict)
        bundle_classes = bundle.get("classes") if isinstance(bundle, dict) else None
        num_classes = int(
            (bundle.get("num_classes") if isinstance(bundle, dict) and bundle.get("num_classes") else None)
            or (len(bundle_classes) if bundle_classes else None)
            or sd_num_cls
            or 2
        )
        classes = _parse_classes_arg(classes_override, bundle_classes, num_classes)
        scale = backbone_scale or ckpt_args.get("backbone_scale", "base")
        dim_cfg = embed_dim or ckpt_args.get("embed_dim") or sd_dim
        dep_cfg = depth or ckpt_args.get("depth") or sd_depth
        heads_cfg = num_heads or ckpt_args.get("num_heads")
        if heads_cfg is None and dim_cfg in (256, 384, 768):
            heads_cfg = {256: 4, 384: 6, 768: 12}[dim_cfg]

        cls_args = argparse.Namespace(
            backbone_scale=scale,
            embed_dim=dim_cfg,
            depth=dep_cfg,
            num_heads=heads_cfg,
            sam_window_tokens=int(sam_window_tokens or ckpt_args.get("sam_window_tokens", 196)),
            pretrained=None,
        )
        model, is_pixel_model = build_classifier_exp(
            model_name=resolved_model,
            method=resolved_method,
            num_outputs=num_classes,
            target_size=resolved_target_size,
            patch_size=resolved_patch_size,
            fixed_length=resolved_fl,
            device=dev,
            args=cls_args,
        )
        msg = model.load_state_dict(state_dict, strict=False)
        if msg.missing_keys or msg.unexpected_keys:
            raise RuntimeError(
                "Classification checkpoint mismatch.\n"
                f"Missing keys: {msg.missing_keys[:8]}\n"
                f"Unexpected keys: {msg.unexpected_keys[:8]}"
            )
        model.eval()
        return LoadedSHFModel(
            model=model,
            task="classification",
            model_name=resolved_model,
            method=resolved_method,
            target_size=resolved_target_size,
            patch_size=resolved_patch_size,
            fixed_length=resolved_fl,
            coverage=resolved_cov,
            classes=classes,
            is_pixel_model=is_pixel_model,
            device=dev,
            extract_on=extract_on,
            score_mode=resolved_score_mode,
            continuous_saliency=resolved_cont_sal,
            invert=resolved_inv,
            texture_threshold=resolved_tex_thresh,
            blur_ksize=blur_ksize,
            canny_t1=canny_t1,
            mixed_precision=mixed_precision,
        )

    # Segmentation task
    seg_args = argparse.Namespace(
        model=resolved_model,
        method=resolved_method,
        target_size=resolved_target_size,
        patch_size=resolved_patch_size,
        fixed_length=resolved_fl,
        coverage=resolved_cov,
        backbone_scale=backbone_scale,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        sam_window_tokens=sam_window_tokens,
        spatial_decoder=spatial_decoder,
        inv=resolved_inv,
        texture_threshold=resolved_tex_thresh,
        score_mode=resolved_score_mode,
        continuous_saliency=resolved_cont_sal,
    )
    model = _load_segmentation_model(state_dict, ckpt_args, seg_args, dev)
    is_base_pixel = (resolved_method == "base" and resolved_model in ("sam", "vit", "swin", "swinv2", "rfdetr"))
    return LoadedSHFModel(
        model=model,
        task="segmentation",
        model_name=resolved_model,
        method=resolved_method,
        target_size=resolved_target_size,
        patch_size=resolved_patch_size,
        fixed_length=resolved_fl,
        coverage=resolved_cov,
        classes=["background", "foreground"],
        is_pixel_model=is_base_pixel,
        device=dev,
        extract_on=extract_on,
        score_mode=resolved_score_mode,
        continuous_saliency=resolved_cont_sal,
        invert=resolved_inv,
        texture_threshold=resolved_tex_thresh,
        blur_ksize=blur_ksize,
        canny_t1=canny_t1,
        mixed_precision=mixed_precision,
    )


# ---------------------------------------------------------------------------
# Single-Image & Tiled Inference Primitives
# ---------------------------------------------------------------------------

def _build_shf_batch_from_resized(
    resized_rgb: np.ndarray,
    loaded: LoadedSHFModel,
) -> Tuple[dict, Optional[np.ndarray]]:
    """Build GPU/CPU batch dict for a `[target_size, target_size, 3]` uint8 RGB array."""
    device = loaded.device
    method = loaded.method
    P = loaded.patch_size
    fl = loaded.fixed_length

    if loaded.task == "classification":
        full_u8 = torch.from_numpy(np.ascontiguousarray(resized_rgb.transpose(2, 0, 1))).unsqueeze(0)
        if method == "base":
            raw = {"full_image_u8": full_u8}
            return prepare_cls_batch_on_device(raw, device, P, method, loaded.is_pixel_model), None

        fixed_t = loaded.canny_t1 if (method == "canny" and loaded.texture_threshold is None) else loaded.texture_threshold
        patchifier = ImagePatchify(
            fixed_length=fl,
            patch_size=P,
            num_channels=3,
            is_train=False,
            method=method,
            invert=loaded.invert,
            fixed_threshold=fixed_t,
            score_mode=loaded.score_mode,
            continuous_saliency=loaded.continuous_saliency,
            blur_ksize=loaded.blur_ksize,
        )
        if loaded.extract_on == "gpu":
            coords_np, sizes_np, pos_np, _, _ = patchifier(resized_rgb, return_patches=False)
            raw = {
                "full_image_u8": full_u8,
                "positions": torch.from_numpy(pos_np).unsqueeze(0),
                "sizes": torch.from_numpy(sizes_np).unsqueeze(0),
                "coords": torch.from_numpy(coords_np).unsqueeze(0),
            }
            return prepare_cls_batch_on_device(raw, device, P, method, loaded.is_pixel_model), coords_np

        seq_patches, _, _, qdt, _ = patchifier(resized_rgb, return_patches=True)
        coords_np, sizes_np, pos_np = qdt.get_geometry()
        patches_np = enforce_len(np.stack(seq_patches, axis=0).astype(np.float32), fl)
        patches_t = torch.from_numpy(patches_np).permute(0, 3, 1, 2).float().to(device)
        mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_DEFAULT_STD, device=device).view(1, 3, 1, 1)
        patches_t = (patches_t / 255.0 - mean) / std
        return {
            "patches": patches_t.unsqueeze(0),
            "positions": torch.from_numpy(pos_np).unsqueeze(0).float().to(device),
            "sizes": torch.from_numpy(sizes_np).unsqueeze(0).float().to(device),
            "coords": torch.from_numpy(coords_np).unsqueeze(0).float().to(device),
        }, coords_np

    # Segmentation batch construction
    full_img_t = (
        torch.from_numpy(np.ascontiguousarray(resized_rgb.transpose(2, 0, 1)))
        .to(device=device, non_blocking=True)
        .float()
        .div_(255.0)
        .unsqueeze(0)
    )
    if loaded.is_pixel_model:
        return {"full_image": full_img_t}, None

    if method == "base":
        dummy_mask = np.zeros(resized_rgb.shape[:2], dtype=np.uint8)
        img_patches, _, seq_sizes, seq_pos, coords_np = extract_uniform_patches(resized_rgb, dummy_mask, patch_size=P)
        img_patches = enforce_len(img_patches, fl)
        coords_np = enforce_len(coords_np, fl)
        seq_sizes = enforce_len(seq_sizes, fl)
        seq_pos = enforce_len(seq_pos, fl)
        patches_t = torch.from_numpy(img_patches).permute(0, 3, 1, 2).float().to(device)
        mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_DEFAULT_STD, device=device).view(1, 3, 1, 1)
        patches_t = (patches_t / 255.0 - mean) / std
        return {
            "patches": patches_t.unsqueeze(0),
            "positions": torch.from_numpy(seq_pos).unsqueeze(0).float().to(device),
            "sizes": torch.from_numpy(seq_sizes).unsqueeze(0).float().to(device),
            "coords": torch.from_numpy(coords_np).unsqueeze(0).float().to(device),
            "full_image": full_img_t,
        }, coords_np

    fixed_t = loaded.canny_t1 if (method == "canny" and loaded.texture_threshold is None) else loaded.texture_threshold
    patchifier = ImagePatchify(
        fixed_length=fl,
        patch_size=P,
        num_channels=3,
        is_train=False,
        method=method,
        invert=loaded.invert,
        fixed_threshold=fixed_t,
        score_mode=loaded.score_mode,
        continuous_saliency=loaded.continuous_saliency,
        blur_ksize=loaded.blur_ksize,
    )
    if loaded.extract_on == "gpu":
        coords_np, seq_sizes, seq_pos, _, _ = patchifier(resized_rgb, return_patches=False)
        coords_t = torch.from_numpy(coords_np).unsqueeze(0).float().to(device)
        sizes_t = torch.from_numpy(seq_sizes).unsqueeze(0).float().to(device)
        pos_t = torch.from_numpy(seq_pos).unsqueeze(0).float().to(device)
        patches_t, _ = extract_shf_patches_from_image(
            images=full_img_t, coords=coords_t, patch_size=P, imagenet_norm=True, masks=None
        )
        return {
            "patches": patches_t,
            "positions": pos_t,
            "sizes": sizes_t,
            "coords": coords_t,
            "full_image": full_img_t,
        }, coords_np

    seq_patches, _, _, qdt, _ = patchifier(resized_rgb, return_patches=True)
    coords_np, seq_sizes, seq_pos = qdt.get_geometry()
    patches_np = enforce_len(np.stack(seq_patches, axis=0).astype(np.float32), fl)
    patches_t = torch.from_numpy(patches_np).permute(0, 3, 1, 2).float().to(device)
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_DEFAULT_STD, device=device).view(1, 3, 1, 1)
    patches_t = (patches_t / 255.0 - mean) / std
    return {
        "patches": patches_t.unsqueeze(0),
        "positions": torch.from_numpy(seq_pos).unsqueeze(0).float().to(device),
        "sizes": torch.from_numpy(seq_sizes).unsqueeze(0).float().to(device),
        "coords": torch.from_numpy(coords_np).unsqueeze(0).float().to(device),
        "full_image": full_img_t,
    }, coords_np


def _seg_forward_single(resized_rgb: np.ndarray, loaded: LoadedSHFModel) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    batch, coords_np = _build_shf_batch_from_resized(resized_rgb, loaded)
    S = loaded.target_size
    with torch.no_grad():
        with _autocast_ctx(loaded.device, loaded.mixed_precision):
            out = loaded.model(batch)
            probs = torch.sigmoid(out["logits"].float())
        if out.get("pixel_space"):
            pred_full = probs.squeeze(1)
            if pred_full.shape[1:] != (S, S):
                pred_full = F.interpolate(
                    pred_full.unsqueeze(1), size=(S, S), mode="bilinear", align_corners=False
                ).squeeze(1)
            return pred_full[0].cpu().numpy(), coords_np
        coords_t = out.get("coords", batch["coords"])
        return reconstruct_batch_preds(probs, coords_t, S)[0].cpu().numpy(), coords_np


def _sliding_tile_positions(total_len: int, tile_size: int, overlap: int) -> List[int]:
    if total_len <= tile_size:
        return [0]
    stride = max(1, tile_size - max(0, overlap))
    starts = list(range(0, total_len - tile_size + 1, stride))
    if starts[-1] + tile_size < total_len:
        starts.append(total_len - tile_size)
    return starts


def predict_segmentation(
    image_rgb: np.ndarray,
    loaded: LoadedSHFModel,
    threshold: float = 0.5,
    min_area: float = 0.0,
    tile_size: Optional[int] = None,
    tile_overlap: int = 128,
) -> dict:
    """Run SHF segmentation on a uint8 RGB array and return full-resolution mask & metadata."""
    t0 = time.perf_counter()
    orig_h, orig_w = image_rgb.shape[:2]
    S = loaded.target_size
    coords_np = None

    if tile_size is not None and (orig_h > tile_size or orig_w > tile_size):
        prob_accum = np.zeros((orig_h, orig_w), dtype=np.float32)
        weight_accum = np.zeros((orig_h, orig_w), dtype=np.float32)
        ys = _sliding_tile_positions(orig_h, tile_size, tile_overlap)
        xs = _sliding_tile_positions(orig_w, tile_size, tile_overlap)

        for top in ys:
            bottom = min(top + tile_size, orig_h)
            for left in xs:
                right = min(left + tile_size, orig_w)
                tile = image_rgb[top:bottom, left:right]
                th, tw = tile.shape[:2]
                resized = cv2.resize(tile, (S, S), interpolation=cv2.INTER_CUBIC) if (th, tw) != (S, S) else tile
                tile_pred_s, _ = _seg_forward_single(resized, loaded)
                tile_prob = cv2.resize(tile_pred_s, (tw, th), interpolation=cv2.INTER_LINEAR) if (th, tw) != (S, S) else tile_pred_s
                prob_accum[top:bottom, left:right] += tile_prob
                weight_accum[top:bottom, left:right] += 1.0

        prob_orig = prob_accum / np.maximum(weight_accum, 1.0)
    else:
        resized = cv2.resize(image_rgb, (S, S), interpolation=cv2.INTER_CUBIC) if (orig_h, orig_w) != (S, S) else image_rgb
        pred_s, coords_np = _seg_forward_single(resized, loaded)
        prob_orig = cv2.resize(pred_s, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) if (orig_h, orig_w) != (S, S) else pred_s

    binary = (prob_orig >= threshold).astype(np.uint8)
    region_count = 0
    if min_area > 0:
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean = np.zeros_like(binary)
        kept = [c for c in contours if cv2.contourArea(c) >= min_area]
        if kept:
            cv2.drawContours(clean, kept, -1, 1, thickness=-1)
        binary = clean
        region_count = len(kept)
    else:
        num_labels, _ = cv2.connectedComponents(binary)
        region_count = max(0, int(num_labels) - 1)

    if loaded.device.type == "cuda":
        torch.cuda.synchronize(loaded.device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    fg_pixels = int(binary.sum())
    fg_fraction = float(fg_pixels / max(1, orig_h * orig_w))
    return {
        "prob_map": prob_orig,
        "binary_mask": binary,
        "foreground_pixels": fg_pixels,
        "foreground_fraction": fg_fraction,
        "region_count": region_count,
        "coords": coords_np,
        "latency_ms": latency_ms,
    }


def predict_classification(
    image_rgb: np.ndarray,
    loaded: LoadedSHFModel,
    top_k: int = 5,
    multilabel: bool = False,
) -> dict:
    """Run SHF classification on a uint8 RGB array and return predicted class, probs & metadata."""
    t0 = time.perf_counter()
    orig_h, orig_w = image_rgb.shape[:2]
    S = loaded.target_size
    resized = cv2.resize(image_rgb, (S, S), interpolation=cv2.INTER_CUBIC) if (orig_h, orig_w) != (S, S) else image_rgb

    batch, coords_np = _build_shf_batch_from_resized(resized, loaded)
    with torch.no_grad():
        with _autocast_ctx(loaded.device, loaded.mixed_precision):
            logits = loaded.model(batch)
            if isinstance(logits, dict):
                logits = logits["logits"]
            logits_1d = logits.float().squeeze(0)
            probs_t = torch.sigmoid(logits_1d) if multilabel else torch.softmax(logits_1d, dim=-1)

    if loaded.device.type == "cuda":
        torch.cuda.synchronize(loaded.device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    probs = probs_t.cpu().numpy().tolist()
    classes = loaded.classes
    k = min(max(1, int(top_k)), len(probs))
    ranked_idxs = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    top_items = [
        {"class_idx": idx, "class_name": classes[idx] if idx < len(classes) else f"class_{idx}", "probability": float(probs[idx])}
        for idx in ranked_idxs[:k]
    ]
    pred_idx = top_items[0]["class_idx"]
    return {
        "pred_idx": pred_idx,
        "pred_class": top_items[0]["class_name"],
        "confidence": top_items[0]["probability"],
        "probabilities": [float(p) for p in probs],
        "top_k": top_items,
        "coords": coords_np,
        "latency_ms": latency_ms,
    }


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------

def draw_quadtree_boxes(
    canvas_rgb: np.ndarray,
    coords: Optional[np.ndarray],
    target_size: int,
    color: Tuple[int, int, int] = (0, 210, 255),
) -> np.ndarray:
    if coords is None:
        return canvas_rgb
    out = canvas_rgb.copy()
    h, w = out.shape[:2]
    sx = w / max(float(target_size), 1.0)
    sy = h / max(float(target_size), 1.0)
    for x1, x2, y1, y2 in coords:
        if x2 <= x1 or y2 <= y1:
            continue
        p1 = (int(round(x1 * sx)), int(round(y1 * sy)))
        p2 = (int(round(x2 * sx)), int(round(y2 * sy)))
        cv2.rectangle(out, p1, p2, color, 1)
    return out


def render_segmentation_overlay(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    coords: Optional[np.ndarray] = None,
    target_size: int = 1024,
    draw_quadtree: bool = False,
) -> np.ndarray:
    canvas = draw_quadtree_boxes(image_rgb, coords, target_size) if draw_quadtree else image_rgb.copy()
    if np.any(binary_mask > 0):
        tint = canvas.copy()
        tint[binary_mask > 0] = (0, 200, 80)
        canvas = cv2.addWeighted(tint, 0.35, canvas, 0.65, 0.0)
        contours, _ = cv2.findContours(binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (40, 255, 120), 1)
    return canvas


def render_classification_overlay(
    image_rgb: np.ndarray,
    cls_result: dict,
    coords: Optional[np.ndarray] = None,
    target_size: int = 1024,
    draw_quadtree: bool = False,
) -> np.ndarray:
    canvas = draw_quadtree_boxes(image_rgb, coords, target_size) if draw_quadtree else image_rgb.copy()
    h, w = canvas.shape[:2]
    banner_h = max(36, int(min(h, w) * 0.06))
    banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
    banner[:] = (22, 26, 34)
    label_txt = f"{cls_result['pred_class']}  ({cls_result['confidence'] * 100:.1f}%)"
    font_scale = max(0.5, banner_h / 52.0)
    thickness = max(1, int(round(font_scale * 1.8)))
    cv2.putText(
        banner,
        label_txt,
        (12, int(banner_h * 0.70)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (90, 230, 140),
        thickness,
        cv2.LINE_AA,
    )
    return np.vstack([banner, canvas])


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _collect_images(input_path: str, recursive: bool = False) -> List[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    it = p.rglob("*") if recursive else p.iterdir()
    return sorted(f for f in it if f.is_file() and f.suffix.lower() in IMAGE_EXTS)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Texture-SHF (shf_exp) image inference for segmentation or classification models."
    )
    parser.add_argument("--input", required=True, help="Input image file or directory of images.")
    parser.add_argument("--weights", required=True, help="Path to trained segmentation or classification .pth checkpoint.")
    parser.add_argument("--output-dir", default="shf_inference_output", help="Directory to write predictions.")
    parser.add_argument("--task", choices=["auto", "segmentation", "classification"], default="auto", help="Task type (auto-detected from checkpoint by default).")
    parser.add_argument("--recursive", action="store_true", help="Recursively scan subdirectories when --input is a folder.")
    parser.add_argument("--bgr", action="store_true", help="Swap R/B channels after loading.")

    # Model / SHF overrides (auto-inferred from checkpoint when omitted)
    parser.add_argument("--model", choices=list(SUPPORTED_MODELS), default=None)
    parser.add_argument("--method", choices=list(ALL_SHF_METHODS), default=None)
    parser.add_argument("--coverage", type=float, default=None)
    parser.add_argument("--target-size", type=int, default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--backbone-scale", choices=["light", "small", "base"], default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--sam-window-tokens", type=int, default=None)
    parser.add_argument("--spatial-decoder", dest="spatial_decoder", action="store_true", default=None)
    parser.add_argument("--no-spatial-decoder", dest="spatial_decoder", action="store_false")
    parser.add_argument("--extract-on", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--score-mode", choices=["density", "count"], default=None)
    parser.add_argument("--no-continuous-saliency", dest="continuous_saliency", action="store_false", default=None)
    parser.add_argument("--inv", dest="inv", action="store_true", default=None)
    parser.add_argument("--no-inv", dest="inv", action="store_false")
    parser.add_argument("--texture-threshold", type=int, default=None)
    parser.add_argument("--blur-ksize", type=int, default=3)
    parser.add_argument("--canny-t1", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mixed-precision", choices=["auto", "no", "fp16", "bf16"], default="auto")

    # Segmentation-specific options
    parser.add_argument("--threshold", type=float, default=0.5, help="Foreground probability threshold for segmentation.")
    parser.add_argument("--min-area", type=float, default=16.0, help="Minimum connected-component area in pixels (0 disables filtering).")
    parser.add_argument("--tile-size", type=int, default=None, help="Optional sliding-window tile size for large segmentation images.")
    parser.add_argument("--tile-overlap", type=int, default=128, help="Pixel overlap between adjacent tiles when --tile-size is set.")
    parser.add_argument("--save-probability", action="store_true", help="Save grayscale probability maps for segmentation.")

    # Classification-specific options
    parser.add_argument("--classes", type=str, default=None, help="Optional comma-separated class names or path to .txt/.json class list.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top classes to record per image.")
    parser.add_argument("--multilabel", action="store_true", help="Use independent sigmoid probabilities instead of softmax.")

    # Visualization & Depth Anything options
    parser.add_argument("--no-overlays", action="store_true", help="Skip rendering visual overlay PNGs.")
    parser.add_argument("--draw-quadtree", action="store_true", help="Draw adaptive SHF QuadTree leaf boundaries on overlay images.")
    parser.add_argument("--depth-preprocess", action="store_true", help="Apply Depth Anything V2 background removal before inference.")
    parser.add_argument("--depth-threshold", type=int, default=80)
    parser.add_argument("--depth-invert", action="store_true", default=True)
    parser.add_argument("--no-depth-invert", dest="depth_invert", action="store_false")
    parser.add_argument("--depth-label-pct", type=float, default=12.0)
    parser.add_argument("--depth-model", type=str, default="depth-anything/Depth-Anything-V2-Small-hf")
    return parser


def main():
    args = build_arg_parser().parse_args()
    image_paths = _collect_images(args.input, recursive=args.recursive)
    if not image_paths:
        raise ValueError(f"No supported images found in {args.input}")

    loaded = load_shf_checkpoint(
        weights_path=args.weights,
        device=args.device,
        task=args.task,
        model_name=args.model,
        method=args.method,
        coverage=args.coverage,
        target_size=args.target_size,
        patch_size=args.patch_size,
        backbone_scale=args.backbone_scale,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        sam_window_tokens=args.sam_window_tokens,
        spatial_decoder=args.spatial_decoder,
        classes_override=args.classes,
        extract_on=args.extract_on,
        score_mode=args.score_mode,
        continuous_saliency=args.continuous_saliency,
        invert=args.inv,
        texture_threshold=args.texture_threshold,
        blur_ksize=args.blur_ksize,
        canny_t1=args.canny_t1,
        mixed_precision=args.mixed_precision,
    )

    print(
        f"[SHF Inference] task={loaded.task} | model={loaded.model_name} | "
        f"method={loaded.method} | fixed_length={loaded.fixed_length} | "
        f"target_size={loaded.target_size} | device={loaded.device}"
    )

    depth_predictor = None
    if args.depth_preprocess:
        if not HAS_DEPTH_ANYTHING:
            raise ImportError("depth_anything_remover.py not found or 'transformers' not installed.")
        depth_predictor = DepthAnythingPredictor(args.depth_model)

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    overlays_dir = out_root / "overlays"
    if not args.no_overlays:
        overlays_dir.mkdir(parents=True, exist_ok=True)

    if loaded.task == "segmentation":
        masks_dir = out_root / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        probs_dir = out_root / "probabilities"
        if args.save_probability:
            probs_dir.mkdir(parents=True, exist_ok=True)

        summary_rows = []
        for idx, img_path in enumerate(image_paths):
            orig_rgb = load_image_rgb(img_path)
            if args.bgr:
                orig_rgb = orig_rgb[..., ::-1].copy()
            work_rgb = (
                apply_depth_mask(orig_rgb, depth_predictor, args.depth_threshold, args.depth_invert, args.depth_label_pct)
                if depth_predictor is not None
                else orig_rgb
            )

            res = predict_segmentation(
                work_rgb,
                loaded,
                threshold=args.threshold,
                min_area=args.min_area,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap,
            )
            stem = img_path.stem if len(image_paths) == 1 or not args.recursive else f"{idx:05d}_{img_path.stem}"
            Image.fromarray((res["binary_mask"] * 255).astype(np.uint8)).save(masks_dir / f"{stem}_mask.png")

            if args.save_probability:
                Image.fromarray(np.clip(res["prob_map"] * 255.0, 0, 255).astype(np.uint8)).save(
                    probs_dir / f"{stem}_prob.png"
                )
            if not args.no_overlays:
                ov = render_segmentation_overlay(
                    orig_rgb,
                    res["binary_mask"],
                    coords=res["coords"],
                    target_size=loaded.target_size,
                    draw_quadtree=args.draw_quadtree,
                )
                Image.fromarray(ov).save(overlays_dir / f"{stem}_overlay.png")

            summary_rows.append({
                "source_file": str(img_path),
                "mask_file": str(masks_dir / f"{stem}_mask.png"),
                "region_count": res["region_count"],
                "foreground_pixels": res["foreground_pixels"],
                "foreground_fraction": round(res["foreground_fraction"], 6),
                "latency_ms": round(res["latency_ms"], 3),
            })
            print(
                f"  [{idx + 1}/{len(image_paths)}] {img_path.name}: "
                f"regions={res['region_count']}, fg={res['foreground_fraction'] * 100:.2f}%, {res['latency_ms']:.1f} ms"
            )

        csv_path = out_root / "segmentation_summary.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["source_file", "mask_file", "region_count", "foreground_pixels", "foreground_fraction", "latency_ms"],
            )
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Saved {len(summary_rows)} segmentation predictions to {out_root} ({csv_path.name})")
        return

    # Classification execution
    print(f"Classes ({len(loaded.classes)}): {loaded.classes}")
    class_set = set(loaded.classes)
    records = []
    matched_gt, matched_correct = 0, 0

    for idx, img_path in enumerate(image_paths):
        orig_rgb = load_image_rgb(img_path)
        if args.bgr:
            orig_rgb = orig_rgb[..., ::-1].copy()
        work_rgb = (
            apply_depth_mask(orig_rgb, depth_predictor, args.depth_threshold, args.depth_invert, args.depth_label_pct)
            if depth_predictor is not None
            else orig_rgb
        )

        res = predict_classification(work_rgb, loaded, top_k=args.top_k, multilabel=args.multilabel)
        stem = img_path.stem if len(image_paths) == 1 or not args.recursive else f"{idx:05d}_{img_path.stem}"
        if not args.no_overlays:
            ov = render_classification_overlay(
                orig_rgb,
                res,
                coords=res["coords"],
                target_size=loaded.target_size,
                draw_quadtree=args.draw_quadtree,
            )
            Image.fromarray(ov).save(overlays_dir / f"{stem}_cls.png")

        parent_name = img_path.parent.name
        true_cls = parent_name if parent_name in class_set else ""
        is_correct = ""
        if true_cls:
            matched_gt += 1
            hit = (true_cls == res["pred_class"])
            matched_correct += int(hit)
            is_correct = str(hit)

        top_k_str = "; ".join(f"{it['class_name']}:{it['probability']:.4f}" for it in res["top_k"])
        row = {
            "source_file": str(img_path),
            "pred_idx": res["pred_idx"],
            "pred_class": res["pred_class"],
            "confidence": round(res["confidence"], 6),
            "true_class": true_cls,
            "correct": is_correct,
            "top_k": top_k_str,
            "latency_ms": round(res["latency_ms"], 3),
        }
        for c_i, c_name in enumerate(loaded.classes):
            if c_i < len(res["probabilities"]):
                row[f"prob_{c_name}"] = round(res["probabilities"][c_i], 6)
        records.append({
            **row,
            "probabilities": res["probabilities"],
            "top_k_items": res["top_k"],
        })
        print(
            f"  [{idx + 1}/{len(image_paths)}] {img_path.name} -> {res['pred_class']} "
            f"({res['confidence'] * 100:.2f}%, {res['latency_ms']:.1f} ms)"
        )

    csv_fields = ["source_file", "pred_idx", "pred_class", "confidence", "true_class", "correct", "top_k", "latency_ms"] + [
        f"prob_{c_name}" for c_name in loaded.classes
    ]
    csv_path = out_root / "predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    json_path = out_root / "predictions.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "weights": str(args.weights),
                "model": loaded.model_name,
                "method": loaded.method,
                "fixed_length": loaded.fixed_length,
                "classes": loaded.classes,
                "matched_folder_accuracy": round(100.0 * matched_correct / matched_gt, 4) if matched_gt > 0 else None,
                "predictions": records,
            },
            f,
            indent=2,
        )

    if matched_gt > 0:
        print(f"Folder-label accuracy: {matched_correct}/{matched_gt} ({100.0 * matched_correct / matched_gt:.2f}%)")
    print(f"Saved {len(records)} classification predictions to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()

