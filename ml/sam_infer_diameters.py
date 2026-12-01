import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.layers import DropPath, Mlp
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.model.dino import build_dino_model_exp
from ml.model.rfdetr import build_rfdetr_model_exp
from ml.model.sam import SHFSAMEncoderExp, create_sam_b_variant
from ml.model.swin import build_swin_shf_model_exp
from ml.model.vit import (
    GDTModelWrapperExp,
    SHFVisionTransformerExp,
    resolve_backbone_dims,
)
from ml.sam_polygon_diameters import (
    compute_metrics,
    draw_measurements,
    extract_contours,
    load_mask,
    resolve_methods,
    serialize_instance_summaries,
    serialize_measurement_instances,
    serialize_measurement_rows,
    serialize_rows,
    threshold_mask,
)
from ml.shf.shf import (
    ALL_SHF_METHODS,
    ImagePatchify,
    extract_shf_patches_from_image,
    snap_fixed_length,
)
from ml.train.train_comparison import (
    BaseModelWrapper,
    BaseSwinWrapper,
    _build_base_swin_segnet,
    _resolve_swin_root,
    extract_uniform_patches,
    reconstruct_batch_preds,
)

try:
    from scripts.depth_anything_remover import DepthAnythingPredictor
    HAS_DEPTH_ANYTHING = True
except ImportError:
    HAS_DEPTH_ANYTHING = False


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SUPPORTED_MODELS = ("sam", "vit", "swin", "swinv2", "dinov3", "rfdetr")


class _LegacyPosEmbed(nn.Module):
    """Compatibility positional embedding for pre-shf_exp 3D checkpoints."""

    def __init__(self, embed_dim: int, img_size: float = 1024.0):
        super().__init__()
        self.img_size = float(img_size)
        self.proj = nn.Sequential(
            nn.Linear(3, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim),
        )

    def forward(self, positions: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
        pos_norm = positions / self.img_size
        sizes_norm = sizes.unsqueeze(-1) / self.img_size
        return self.proj(torch.cat([pos_norm, sizes_norm], dim=-1))


class _LegacySAMBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop_path: float = 0.0):
        super().__init__()
        from ml.model.sam import Attention

        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=True, use_rel_pos=False)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=nn.GELU)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class _LegacySHFSAMEncoder(nn.Module):
    """Backward-compatibility loader for pre-shf_exp SAM checkpoints."""

    def __init__(self, img_size: int = 1024, patch_size: int = 16, embed_dim: int = 768, depth: int = 12, num_heads: int = 12):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.img_size = img_size
        self.patch_embed = nn.Linear(3 * patch_size * patch_size, embed_dim)
        self.dynamic_pos_embed = _LegacyPosEmbed(embed_dim, img_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_pos_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_drop = nn.Dropout(0.0)
        dpr = [x.item() for x in torch.linspace(0, 0.1, depth)]
        self.blocks = nn.Sequential(*[_LegacySAMBlock(embed_dim, num_heads, drop_path=dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward_features(self, batch_dict: dict) -> torch.Tensor:
        x = self.patch_embed(batch_dict["patches"].flatten(2))
        x = x + self.dynamic_pos_embed(batch_dict["positions"], batch_dict["sizes"])
        cls = (self.cls_token + self.cls_pos_embed).expand(x.shape[0], -1, -1)
        x = self.pos_drop(torch.cat([cls, x], dim=1))
        B, L, C = x.shape
        x = x.view(B, 1, L, C)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x.view(B, L, C))


def get_scaling_params(arr):
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.nan_to_num(arr, nan=0.0)
    valid = arr > 0
    if np.any(valid):
        return np.percentile(arr[valid], (2, 98))
    return float(np.min(arr)), float(np.max(arr))


def scale_to_u8(arr, p2, p98):
    if p98 <= p2:
        return np.clip(arr, 0, 255).astype(np.uint8)
    scaled = np.clip((arr.astype(np.float32) - p2) / (p98 - p2) * 255.0, 0, 255)
    return scaled.astype(np.uint8)


def load_image_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        img = np.array(Image.open(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    if img.ndim == 2:
        p2, p98 = get_scaling_params(img)
        mono = scale_to_u8(img, p2, p98) if img.dtype != np.uint8 else img.astype(np.uint8)
        return np.stack([mono, mono, mono], axis=-1)

    if img.ndim != 3:
        raise ValueError(f"Unsupported image shape: {img.shape}")

    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        rgb = img[..., :3]
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if rgb.dtype == np.uint8:
        return rgb

    bands = []
    for i in range(3):
        p2, p98 = get_scaling_params(rgb[..., i])
        bands.append(scale_to_u8(rgb[..., i], p2, p98))
    return np.stack(bands, axis=-1)


def enforce_len(arr, target_len):
    curr = arr.shape[0]
    if curr > target_len:
        return arr[:target_len]
    if curr < target_len:
        pad_shape = list(arr.shape)
        pad_shape[0] = target_len - curr
        return np.concatenate([arr, np.zeros(pad_shape, dtype=arr.dtype)], axis=0)
    return arr


def build_inference_batch(
    image_rgb: np.ndarray,
    device: torch.device,
    args,
) -> dict:
    """
    Build a single-image inference batch following the Texture-SHF `shf_exp` protocol.
    Supports dense pixel-space `base`, uniform patch `base` (DINOv3), GPU `roi_align`
    extraction, and CPU `INTER_AREA` fallback.
    """
    model_choice = args.model.lower()
    method = args.method.lower()
    P = args.patch_size
    fixed_length = args.fixed_length

    is_base_pixel = (method == "base" and model_choice in ("sam", "vit", "swin", "swinv2", "rfdetr"))
    full_img_t = (
        torch.from_numpy(np.ascontiguousarray(image_rgb.transpose(2, 0, 1)))
        .to(device=device, non_blocking=True)
        .float()
        .div_(255.0)
        .unsqueeze(0)
    )

    if is_base_pixel:
        return {"full_image": full_img_t}

    if method == "base":
        dummy_mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        img_patches, _, seq_sizes, seq_pos, coords = extract_uniform_patches(image_rgb, dummy_mask, patch_size=P)
        img_patches = enforce_len(img_patches, fixed_length)
        coords = enforce_len(coords, fixed_length)
        seq_sizes = enforce_len(seq_sizes, fixed_length)
        seq_pos = enforce_len(seq_pos, fixed_length)

        patches_t = torch.from_numpy(img_patches).permute(0, 3, 1, 2).float().to(device)
        mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_DEFAULT_STD, device=device).view(1, 3, 1, 1)
        patches_t = (patches_t / 255.0 - mean) / std
        return {
            "patches": patches_t.unsqueeze(0),
            "positions": torch.from_numpy(seq_pos).unsqueeze(0).float().to(device),
            "sizes": torch.from_numpy(seq_sizes).unsqueeze(0).float().to(device),
            "coords": torch.from_numpy(coords).unsqueeze(0).float().to(device),
            "full_image": full_img_t,
        }

    fixed_threshold = args.canny_t1 if (method == "canny" and args.texture_threshold is None) else args.texture_threshold
    patchifier = ImagePatchify(
        fixed_length=fixed_length,
        patch_size=P,
        num_channels=3,
        is_train=False,
        method=method,
        invert=args.inv,
        fixed_threshold=fixed_threshold,
        score_mode=args.score_mode,
        continuous_saliency=args.continuous_saliency,
        blur_ksize=args.blur_ksize,
    )

    if args.extract_on == "gpu":
        coords, seq_sizes, seq_pos, _, _ = patchifier(image_rgb, return_patches=False)
        coords_t = torch.from_numpy(coords).unsqueeze(0).float().to(device)
        sizes_t = torch.from_numpy(seq_sizes).unsqueeze(0).float().to(device)
        pos_t = torch.from_numpy(seq_pos).unsqueeze(0).float().to(device)
        patches_t, _ = extract_shf_patches_from_image(
            images=full_img_t,
            coords=coords_t,
            patch_size=P,
            imagenet_norm=True,
            masks=None,
        )
        return {
            "patches": patches_t,
            "positions": pos_t,
            "sizes": sizes_t,
            "coords": coords_t,
            "full_image": full_img_t,
        }

    seq_patches, _, _, qdt, _ = patchifier(image_rgb, return_patches=True)
    coords, seq_sizes, seq_pos = qdt.get_geometry()
    patches = enforce_len(np.stack(seq_patches, axis=0).astype(np.float32), fixed_length)

    patches_t = torch.from_numpy(patches).permute(0, 3, 1, 2).float().to(device)
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_DEFAULT_STD, device=device).view(1, 3, 1, 1)
    patches_t = (patches_t / 255.0 - mean) / std

    return {
        "patches": patches_t.unsqueeze(0),
        "positions": torch.from_numpy(seq_pos).unsqueeze(0).float().to(device),
        "sizes": torch.from_numpy(seq_sizes).unsqueeze(0).float().to(device),
        "coords": torch.from_numpy(coords).unsqueeze(0).float().to(device),
        "full_image": full_img_t,
    }


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _autocast_ctx(device: torch.device, mixed_precision: str):
    if device.type != "cuda" or mixed_precision == "no":
        return nullcontext()
    if mixed_precision == "auto":
        dt = torch.bfloat16 if (hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()) else torch.float16
    elif mixed_precision == "bf16":
        dt = torch.bfloat16
    else:
        dt = torch.float16
    return torch.amp.autocast("cuda", dtype=dt)


def find_default_weights():
    search_roots = [Path("weights/fiber_segmentation"), Path("SEM_comp"), Path("ml/train/SEM-SAM"), Path("output_comparison")]
    patterns = ("**/best_model_*.pth", "**/best_model.pth")
    for root in search_roots:
        if not root.exists():
            continue
        for pat in patterns:
            candidates = sorted(root.glob(pat))
            if candidates:
                return candidates[0]
    return None


def infer_params_from_weights(weights_path: Path):
    model_name = None
    method = None
    coverage = None
    for part in weights_path.parts[::-1]:
        lowered = part.lower()
        if model_name is None:
            for m_cand in ("swinv2", "swin", "dinov3", "rfdetr", "vit", "sam"):
                if re.search(rf"(^|[_\-]){m_cand}([_\-\.]|$)", lowered):
                    model_name = m_cand
                    break
        if method is None:
            for meth_cand in ("localvar", "wavelet", "intensity", "uniform", "canny", "bth", "psd", "base"):
                if re.search(rf"(^|[_\-]){meth_cand}([_\-\.]|$)", lowered) or meth_cand in lowered:
                    method = meth_cand
                    break
        if coverage is None:
            match = re.search(r"cov_?(\d+\.?\d*)", lowered)
            if match:
                coverage = float(match.group(1))
    return model_name, method, coverage


def derive_fixed_length(target_size: int, patch_size: int, coverage: float, method: str) -> int:
    if method == "base":
        return (target_size // patch_size) ** 2
    raw_length = int((target_size * target_size * coverage) // (patch_size ** 2))
    return snap_fixed_length(raw_length, min_length=16)


def load_checkpoint_bundle(weights_path):
    bundle = torch.load(weights_path, map_location="cpu", weights_only=False)
    ckpt_args = {}

    if isinstance(bundle, dict) and "model_state" in bundle:
        state_dict = bundle["model_state"]
        ckpt_args = bundle.get("args", {}) or {}
    else:
        state_dict = bundle

    if not isinstance(state_dict, dict):
        raise TypeError(f"Unsupported checkpoint format in {weights_path}")

    normalized_state = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        normalized_state[key] = value

    return normalized_state, ckpt_args


def _infer_arch_dims_from_state_dict(state_dict: dict):
    embed_dim = None
    depth = None
    for k in ("encoder.cls_token", "backbone.encoder.cls_token"):
        if k in state_dict:
            embed_dim = int(state_dict[k].shape[-1])
            break
    block_idxs = []
    for k in state_dict:
        m = re.search(r"(?:encoder\.blocks|backbone\.encoder\.blocks)\.(\d+)\.", k)
        if m:
            block_idxs.append(int(m.group(1)))
    if block_idxs:
        depth = max(block_idxs) + 1
    has_spatial_decoder = any(k.startswith("mask_decoder.in_proj.") for k in state_dict)
    is_legacy_pos = (
        "encoder.dynamic_pos_embed.proj.0.weight" in state_dict
        and state_dict["encoder.dynamic_pos_embed.proj.0.weight"].shape[1] == 3
    )
    return embed_dim, depth, has_spatial_decoder, is_legacy_pos


def load_model(state_dict: dict, ckpt_args: dict, args, device: torch.device):
    model_choice = args.model.lower()
    method = args.method.lower()
    target_size = args.target_size
    patch_size = args.patch_size
    fixed_length = args.fixed_length
    is_base_pixel = (method == "base" and model_choice in ("sam", "vit", "swin", "swinv2", "rfdetr"))

    sd_dim, sd_depth, sd_has_spatial, is_legacy_pos = _infer_arch_dims_from_state_dict(state_dict)

    if is_legacy_pos and model_choice == "sam":
        print("[Note] Detected legacy pre-shf_exp SAM checkpoint; using legacy compatibility encoder.")
        dim = sd_dim or 768
        dep = sd_depth or 12
        heads = 12 if dim == 768 else (6 if dim == 384 else 4)
        enc = _LegacySHFSAMEncoder(
            img_size=target_size, patch_size=patch_size, embed_dim=dim, depth=dep, num_heads=heads
        )
        model = GDTModelWrapperExp(enc, patch_size=patch_size, img_size=target_size, spatial_decoder=False)
        msg = model.load_state_dict(state_dict, strict=False)
        if msg.missing_keys or msg.unexpected_keys:
            raise RuntimeError(
                f"Legacy checkpoint mismatch.\nMissing: {msg.missing_keys[:8]}\nUnexpected: {msg.unexpected_keys[:8]}"
            )
        return model.to(device).eval()

    scale = args.backbone_scale or ckpt_args.get("backbone_scale", "base")
    embed_dim_cfg = args.embed_dim or ckpt_args.get("embed_dim") or sd_dim
    depth_cfg = args.depth or ckpt_args.get("depth") or sd_depth
    num_heads_cfg = args.num_heads or ckpt_args.get("num_heads")
    if num_heads_cfg is None and embed_dim_cfg in (256, 384, 768):
        num_heads_cfg = {256: 4, 384: 6, 768: 12}[embed_dim_cfg]
    embed_dim, depth, num_heads = resolve_backbone_dims(scale, embed_dim_cfg, depth_cfg, num_heads_cfg)

    if args.spatial_decoder is not None:
        spatial_decoder = args.spatial_decoder
    elif "spatial_decoder" in ckpt_args:
        spatial_decoder = bool(ckpt_args["spatial_decoder"])
    else:
        spatial_decoder = sd_has_spatial

    sam_window_tokens = int(args.sam_window_tokens or ckpt_args.get("sam_window_tokens", 196))

    if model_choice == "rfdetr":
        rf_args = argparse.Namespace(
            method=method,
            coverage=args.coverage,
            backbone_scale=scale,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            neck_type=ckpt_args.get("neck_type", "scatter"),
            grid_size=ckpt_args.get("grid_size", target_size // patch_size),
            inv=args.inv,
            texture_threshold=args.texture_threshold,
            score_mode=args.score_mode,
            continuous_saliency=args.continuous_saliency,
            num_classes=1,
        )
        model = build_rfdetr_model_exp(rf_args, target_size, patch_size, device, accelerator=None)
    elif model_choice in ("dino", "dinov3"):
        dino_args = argparse.Namespace(
            backbone_scale=scale,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            pretrained=None,
            spatial_decoder=spatial_decoder,
            num_classes=1,
        )
        model = build_dino_model_exp(dino_args, target_size, patch_size, device, accelerator=None)
    elif model_choice in ("swin", "swinv2"):
        is_v2 = (model_choice == "swinv2")
        if is_base_pixel:
            model = BaseSwinWrapper(_build_base_swin_segnet(is_v2, target_size, patch_size))
        else:
            swin_root = _resolve_swin_root()
            if swin_root is None:
                raise RuntimeError("Swin-Transformer repo not found.")
            model = build_swin_shf_model_exp(swin_root, is_v2, target_size, patch_size, fixed_length, num_classes=1)
    elif model_choice == "vit":
        if is_base_pixel:
            base_m = create_sam_b_variant(
                img_size=target_size, in_chans=3, target_patch_grid_size=target_size // patch_size, pretrained=False, num_classes=1
            )
            model = BaseModelWrapper(base_m)
        else:
            enc = SHFVisionTransformerExp(
                img_size=target_size, patch_size=patch_size, in_channels=3, embed_dim=embed_dim, depth=depth, num_heads=num_heads
            )
            model = GDTModelWrapperExp(enc, patch_size=patch_size, img_size=target_size, spatial_decoder=spatial_decoder)
    else:  # sam
        if is_base_pixel:
            base_m = create_sam_b_variant(
                img_size=target_size, in_chans=3, target_patch_grid_size=target_size // patch_size, pretrained=False, num_classes=1
            )
            model = BaseModelWrapper(base_m)
        else:
            enc = SHFSAMEncoderExp(
                img_size=target_size,
                patch_size=patch_size,
                in_chans=3,
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
                window_tokens=sam_window_tokens,
            )
            model = GDTModelWrapperExp(enc, patch_size=patch_size, img_size=target_size, spatial_decoder=spatial_decoder)

    msg = model.load_state_dict(state_dict, strict=False)
    if msg.missing_keys or msg.unexpected_keys:
        raise RuntimeError(
            "Checkpoint architecture mismatch.\n"
            f"Missing keys: {msg.missing_keys[:8]}\n"
            f"Unexpected keys: {msg.unexpected_keys[:8]}"
        )
    model.to(device)
    model.eval()
    return model


def iter_image_paths(input_path):
    path = Path(input_path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return [p for p in sorted(path.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def clean_binary_mask(binary_mask, min_area):
    contours = extract_contours(binary_mask.astype(np.uint8), min_area)
    clean = np.zeros_like(binary_mask, dtype=np.uint8)
    for contour in contours:
        cv2.drawContours(clean, [contour.astype(np.int32).reshape(-1, 1, 2)], -1, 1, thickness=-1)
    return clean, contours


def save_polygon_json(output_path, image_path, rows, method, threshold):
    payload = {
        "source_file": str(image_path),
        "method": method,
        "threshold": threshold,
        "polygon_count": len(rows),
        "polygons": [],
    }
    for row in rows:
        item = {k: v for k, v in row.items() if k != "contour"}
        item["points"] = [[float(x), float(y)] for x, y in row["contour"]]
        payload["polygons"].append(item)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def overlay_mask_fill(canvas, contours):
    if not contours:
        return canvas
    fill = canvas.copy()
    cnts = [np.round(c).astype(np.int32).reshape(-1, 1, 2) for c in contours]
    cv2.drawContours(fill, cnts, -1, (0, 180, 0), thickness=-1)
    return cv2.addWeighted(fill, 0.22, canvas, 0.78, 0.0)


def build_rows(contours, source_path, diameter_method, aggregate_rows):
    rows = []
    for idx, contour in enumerate(contours, start=1):
        row = compute_metrics(contour, diameter_method)
        row["source_file"] = str(source_path)
        row["polygon_id"] = idx
        rows.append(row)
        aggregate_rows.append(row)
    return rows


def save_preview(preview, rows, methods, output_path, show_values=True, max_instances_per_method=3, mic_spacing_factor=1.2):
    for row in rows:
        draw_measurements(
            preview,
            row,
            methods,
            show_values=show_values,
            max_instances_per_method=max_instances_per_method,
            mic_spacing_factor=mic_spacing_factor,
        )
    Image.fromarray(preview).save(output_path)


def apply_depth_mask(image_rgb, depth_predictor, threshold, invert, label_pct=0.0):
    """Run Depth Anything on an RGB image and return a masked copy."""
    h, w = image_rgb.shape[:2]
    crop_y = int(h * (1.0 - label_pct / 100.0)) if label_pct > 0 else h

    img_slice = image_rgb[:crop_y, :]
    img_bgr = cv2.cvtColor(img_slice, cv2.COLOR_RGB2BGR)
    d_slice = depth_predictor.predict(img_bgr)

    depth_map = np.zeros((h, w), dtype=np.uint8)
    depth_map[:crop_y, :] = d_slice

    if invert:
        mask = (depth_map > threshold).astype(np.uint8) * 255
    else:
        mask = (depth_map < threshold).astype(np.uint8) * 255

    if crop_y < h:
        mask[crop_y:, :] = 0

    masked = cv2.bitwise_and(image_rgb, image_rgb, mask=mask)
    return masked


def tile_image(image_rgb, tile_size):
    """Yield (row, col, tile_rgb, (top, left, bottom, right)) for each tile."""
    h, w = image_rgb.shape[:2]
    num_rows = (h + tile_size - 1) // tile_size
    num_cols = (w + tile_size - 1) // tile_size
    for r in range(num_rows):
        for c in range(num_cols):
            top = r * tile_size
            left = c * tile_size
            bottom = min(top + tile_size, h)
            right = min(left + tile_size, w)
            yield r, c, image_rgb[top:bottom, left:right], (top, left, bottom, right)


def _forward_prob_map(resized_rgb: np.ndarray, model: nn.Module, device: torch.device, args) -> np.ndarray:
    batch = build_inference_batch(resized_rgb, device=device, args=args)
    with torch.no_grad():
        with _autocast_ctx(device, args.mixed_precision):
            out = model(batch)
            probs = torch.sigmoid(out["logits"].float())
        if out.get("pixel_space"):
            pred_full = probs.squeeze(1)
            if pred_full.shape[1:] != (args.target_size, args.target_size):
                pred_full = F.interpolate(
                    pred_full.unsqueeze(1),
                    size=(args.target_size, args.target_size),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)
            return pred_full[0].cpu().numpy()
        coords = out.get("coords", batch["coords"])
        return reconstruct_batch_preds(probs, coords, args.target_size)[0].cpu().numpy()


def _infer_tile(tile_rgb, model, device, args):
    """Run SHF inference on a single tile; returns prob map in tile coords."""
    th, tw = tile_rgb.shape[:2]
    resized = cv2.resize(tile_rgb, (args.target_size, args.target_size), interpolation=cv2.INTER_CUBIC)
    pred = _forward_prob_map(resized, model, device, args)
    return cv2.resize(pred, (tw, th), interpolation=cv2.INTER_LINEAR)


def process_image(
    image_path,
    model,
    device,
    output_dirs,
    args,
    aggregate_rows,
    depth_predictor=None,
):
    original_rgb = load_image_rgb(image_path)
    orig_h, orig_w = original_rgb.shape[:2]

    if depth_predictor is not None:
        working_rgb = apply_depth_mask(
            original_rgb,
            depth_predictor,
            args.depth_threshold,
            args.depth_invert,
            label_pct=args.depth_label_pct,
        )
    else:
        working_rgb = original_rgb

    if args.tile_size is not None and (orig_h > args.tile_size or orig_w > args.tile_size):
        total_polygons = 0
        for r, c, tile_rgb, _ in tile_image(working_rgb, args.tile_size):
            tile_prob = _infer_tile(tile_rgb, model, device, args)
            tile_binary = (tile_prob >= args.threshold).astype(np.uint8)
            tile_clean, tile_contours = clean_binary_mask(tile_binary, args.min_area)
            tile_stem = f"{image_path.stem}_tile_{r}_{c}"

            tile_rows = build_rows(tile_contours, image_path, args.diameter_method, aggregate_rows)
            total_polygons += len(tile_rows)

            Image.fromarray((tile_clean * 255).astype(np.uint8)).save(
                output_dirs["masks"] / f"{tile_stem}_mask.png"
            )

            if args.save_probability:
                Image.fromarray(np.clip(tile_prob * 255.0, 0, 255).astype(np.uint8)).save(
                    output_dirs["probabilities"] / f"{tile_stem}_prob.png"
                )

            save_polygon_json(
                output_dirs["polygons"] / f"{tile_stem}_polygons.json",
                image_path,
                tile_rows,
                args.diameter_method,
                args.threshold,
            )

            tile_preview = overlay_mask_fill(tile_rgb.copy(), tile_contours)
            save_preview(
                tile_preview,
                tile_rows,
                args.overlay_methods,
                output_dirs["overlays"] / f"{tile_stem}_overlay.png",
                show_values=(args.overlay_labels == "values"),
                max_instances_per_method=args.max_instances_per_method,
                mic_spacing_factor=args.mic_spacing_factor,
            )

        print(f"{image_path.name}: {total_polygons} polygon(s) across tiles")
        return

    resized_rgb = cv2.resize(working_rgb, (args.target_size, args.target_size), interpolation=cv2.INTER_CUBIC)
    pred_resized = _forward_prob_map(resized_rgb, model, device, args)
    prob_orig = cv2.resize(pred_resized, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    binary_orig = (prob_orig >= args.threshold).astype(np.uint8)
    clean_mask, contours = clean_binary_mask(binary_orig, args.min_area)

    rows = build_rows(contours, image_path, args.diameter_method, aggregate_rows)

    Image.fromarray((clean_mask * 255).astype(np.uint8)).save(
        output_dirs["masks"] / f"{image_path.stem}_mask.png"
    )

    if args.save_probability:
        Image.fromarray(np.clip(prob_orig * 255.0, 0, 255).astype(np.uint8)).save(
            output_dirs["probabilities"] / f"{image_path.stem}_prob.png"
        )

    save_polygon_json(
        output_dirs["polygons"] / f"{image_path.stem}_polygons.json",
        image_path,
        rows,
        args.diameter_method,
        args.threshold,
    )

    preview = overlay_mask_fill(original_rgb.copy(), contours)
    save_preview(
        preview,
        rows,
        args.overlay_methods,
        output_dirs["overlays"] / f"{image_path.stem}_overlay.png",
        show_values=(args.overlay_labels == "values"),
        max_instances_per_method=args.max_instances_per_method,
        mic_spacing_factor=args.mic_spacing_factor,
    )

    print(f"{image_path.name}: {len(rows)} polygon(s)")


def process_mask_image(mask_path, output_dirs, args, aggregate_rows):
    mask = load_mask(mask_path)
    binary = threshold_mask(mask, args.mask_threshold)
    clean_mask, contours = clean_binary_mask(binary, args.min_area)
    rows = build_rows(contours, mask_path, args.diameter_method, aggregate_rows)

    Image.fromarray((clean_mask * 255).astype(np.uint8)).save(output_dirs["masks"] / f"{mask_path.stem}_mask.png")
    save_polygon_json(
        output_dirs["polygons"] / f"{mask_path.stem}_polygons.json",
        mask_path,
        rows,
        args.diameter_method,
        args.mask_threshold,
    )

    preview = cv2.cvtColor((clean_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    preview = overlay_mask_fill(preview, contours)
    save_preview(
        preview,
        rows,
        args.overlay_methods,
        output_dirs["overlays"] / f"{mask_path.stem}_overlay.png",
        show_values=(args.overlay_labels == "values"),
        max_instances_per_method=args.max_instances_per_method,
        mic_spacing_factor=args.mic_spacing_factor,
    )
    print(f"{mask_path.name}: {len(rows)} polygon(s)")


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run Texture-SHF (shf_exp) inference or consume preprocessed masks, then extract polygons, measure diameters, and save preview overlays."
    )
    parser.add_argument("--input", required=True, help="Input image or directory of images.")
    parser.add_argument("--input_mode", choices=["image", "mask"], default="image", help="Use raw images with SHF inference or consume preprocessed masks directly.")
    parser.add_argument("--output_dir", default="sam_inference_output", help="Directory for masks, polygons, overlays, and CSV output.")
    parser.add_argument("--weights", help="Path to best_model_sam.pth / best_model.pth. If omitted, searches weights/fiber_segmentation and SEM_comp.")
    parser.add_argument("--model", choices=list(SUPPORTED_MODELS), default=None, help="Backbone architecture (inferred from checkpoint if omitted).")
    parser.add_argument("--method", choices=list(ALL_SHF_METHODS), default=None, help="SHF patchification method (inferred from checkpoint if omitted).")
    parser.add_argument("--backbone_scale", choices=["light", "small", "base"], default=None)
    parser.add_argument("--embed_dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--num_heads", type=int, default=None)
    parser.add_argument("--sam_window_tokens", type=int, default=None)
    parser.add_argument("--extract_on", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--score_mode", choices=["density", "count"], default=None)
    parser.add_argument("--no_continuous_saliency", dest="continuous_saliency", action="store_false", default=None)
    parser.add_argument("--spatial_decoder", dest="spatial_decoder", action="store_true", default=None)
    parser.add_argument("--no_spatial_decoder", dest="spatial_decoder", action="store_false")
    parser.add_argument("--inv", dest="inv", action="store_true", default=None)
    parser.add_argument("--no_inv", dest="inv", action="store_false")
    parser.add_argument("--texture_threshold", type=int, default=None)
    parser.add_argument("--mixed_precision", choices=["auto", "no", "fp16", "bf16"], default="auto")
    parser.add_argument("--device", default="auto", help="Torch device, e.g. auto, cpu, cuda:0.")
    parser.add_argument("--target_size", type=int, help="Inference size expected by the checkpoint.")
    parser.add_argument("--patch_size", type=int, help="Patch size used during training.")
    parser.add_argument("--coverage", type=float, help="Coverage ratio used during training (e.g. 0.3).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for the predicted mask.")
    parser.add_argument("--min_area", type=float, default=16.0, help="Discard polygons smaller than this area in pixels.")
    parser.add_argument("--pixel_size", type=float, default=1.0, help="Physical size of one pixel.")
    parser.add_argument("--unit", default="px", help="Unit label for physical measurement columns.")
    parser.add_argument("--diameter_method", choices=["mic", "min_feret"], default="mic")
    parser.add_argument("--methods", default=None, help="Comma-separated overlay/export measurement methods or 'all'. Example: mic,min_feret")
    parser.add_argument("--overlay_labels", choices=["values", "id"], default="values", help="Overlay labels as values or polygon id only.")
    parser.add_argument("--measurements_csv", default=None, help="Optional long-format CSV with one row per polygon per selected measurement method.")
    parser.add_argument("--instances_csv", default=None, help="Optional instance-level CSV with repeated measurements per polygon and method.")
    parser.add_argument("--per_polygon_stats_csv", default=None, help="Optional summary CSV with mean/std per polygon and method.")
    parser.add_argument("--per_image_stats_csv", default=None, help="Optional summary CSV with mean/std per image and method.")
    parser.add_argument("--max_instances_per_method", type=int, default=3, help="How many measurement geometries to draw and sample per method per polygon.")
    parser.add_argument("--mic_spacing_factor", type=float, default=1.2, help="How aggressively MIC circles suppress nearby candidates. Larger means more spacing.")
    parser.add_argument("--blur_ksize", type=int, default=3, help="Gaussian blur kernel size before edge extraction.")
    parser.add_argument("--canny_t1", type=int, default=100, help="Lower Canny threshold when method=canny.")
    parser.add_argument("--save_probability", action="store_true", help="Save grayscale probability maps alongside binary masks.")
    parser.add_argument("--mask_threshold", type=float, default=127.0, help="Threshold used when input_mode=mask.")
    # Depth Anything preprocessing
    parser.add_argument("--depth_preprocess", action="store_true", help="Apply Depth Anything V2 background removal before inference.")
    parser.add_argument("--depth_threshold", type=int, default=80, help="Depth cutoff value (0-255) for background masking.")
    parser.add_argument("--depth_invert", action="store_true", default=True, help="Invert depth mask: keep pixels ABOVE threshold (default True).")
    parser.add_argument("--no-depth_invert", dest="depth_invert", action="store_false", help="Keep pixels BELOW depth threshold instead.")
    parser.add_argument("--depth_label_pct", type=float, default=12.0, help="Exclude the bottom N%% of the image from depth estimation (e.g. 12 for a 12%% scale-bar strip).")
    parser.add_argument("--depth_model", type=str, default="depth-anything/Depth-Anything-V2-Small-hf", help="HuggingFace model ID for Depth Anything V2.")
    # Tiling
    parser.add_argument("--tile_size", type=int, default=None, help="If set, split each image into tiles of this pixel size before inference.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    args.overlay_methods = resolve_methods(args.methods, default_method=args.diameter_method)

    image_paths = iter_image_paths(args.input)
    if not image_paths:
        raise ValueError(f"No supported images found in {args.input}")

    output_root = Path(args.output_dir)
    output_dirs = {
        "root": output_root,
        "masks": output_root / "masks",
        "polygons": output_root / "polygons",
        "overlays": output_root / "overlays",
        "probabilities": output_root / "probabilities",
    }
    for path in output_dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    model = None
    device = None
    if args.input_mode == "image":
        weights = Path(args.weights) if args.weights else find_default_weights()
        if weights is None or not weights.exists():
            raise FileNotFoundError(
                "Could not find a checkpoint. Pass --weights path/to/best_model_sam.pth or best_model.pth"
            )

        state_dict, ckpt_args = load_checkpoint_bundle(str(weights))
        inferred_model, inferred_method, inferred_coverage = infer_params_from_weights(weights)

        if args.model is None:
            args.model = ckpt_args.get("model") or inferred_model or "sam"

        if args.method is None:
            ckpt_meth = ckpt_args.get("method")
            if ckpt_meth and str(ckpt_meth).startswith("AP-texture-"):
                ckpt_meth = str(ckpt_meth).replace("AP-texture-", "")
            args.method = ckpt_meth or inferred_method or "bth"

        if args.score_mode is None:
            args.score_mode = ckpt_args.get("score_mode", "density")

        if args.continuous_saliency is None:
            args.continuous_saliency = bool(ckpt_args.get("continuous_saliency", True))

        if args.inv is None:
            args.inv = ckpt_args.get("inv", None)

        if args.texture_threshold is None:
            args.texture_threshold = ckpt_args.get("texture_threshold", None)

        if args.target_size is None:
            args.target_size = int(ckpt_args.get("target_size", 1024))

        if args.patch_size is None:
            args.patch_size = int(ckpt_args.get("patch_size", 16))

        if args.coverage is None:
            args.coverage = ckpt_args.get("coverage") or inferred_coverage

        if "fixed_length" in ckpt_args and args.coverage is None:
            args.fixed_length = int(ckpt_args["fixed_length"])
        else:
            coverage_val = args.coverage if args.coverage is not None else 0.3
            args.coverage = float(coverage_val)
            args.fixed_length = derive_fixed_length(
                target_size=args.target_size,
                patch_size=args.patch_size,
                coverage=float(coverage_val),
                method=args.method,
            )

        device = resolve_device(args.device)
        print(f"Using checkpoint: {weights}")
        print(f"Using model={args.model}, method={args.method}, extract_on={args.extract_on}")
        print(f"Using device: {device}")
        print(f"Using target_size={args.target_size}, patch_size={args.patch_size}, fixed_length={args.fixed_length}")
        model = load_model(state_dict, ckpt_args, args, device)
    else:
        print("Using preprocessed mask mode")

    depth_predictor = None
    if args.input_mode == "image" and args.depth_preprocess:
        if not HAS_DEPTH_ANYTHING:
            raise ImportError("depth_anything_remover.py not found or 'transformers' not installed.")
        print(f"Loading Depth Anything model: {args.depth_model}")
        print(f"Depth threshold={args.depth_threshold}, invert={args.depth_invert}, label_pct={args.depth_label_pct}")
        depth_predictor = DepthAnythingPredictor(args.depth_model)

    if args.tile_size is not None:
        print(f"Tiling enabled: tile_size={args.tile_size}")

    all_rows = []
    for image_path in image_paths:
        if args.input_mode == "image":
            process_image(image_path, model, device, output_dirs, args, all_rows, depth_predictor=depth_predictor)
        else:
            process_mask_image(image_path, output_dirs, args, all_rows)

    serialize_rows(
        all_rows,
        output_root / "diameters.csv",
        pixel_size=args.pixel_size,
        unit_name=args.unit,
        method=args.diameter_method,
    )
    long_csv = Path(args.measurements_csv) if args.measurements_csv else (output_root / "diameters_long.csv")
    serialize_measurement_rows(
        all_rows,
        long_csv,
        pixel_size=args.pixel_size,
        unit_name=args.unit,
        methods=args.overlay_methods,
    )
    instances_csv = Path(args.instances_csv) if args.instances_csv else (output_root / "diameter_instances.csv")
    instances = serialize_measurement_instances(
        all_rows,
        instances_csv,
        pixel_size=args.pixel_size,
        unit_name=args.unit,
        methods=args.overlay_methods,
        max_instances_per_method=args.max_instances_per_method,
        mic_spacing_factor=args.mic_spacing_factor,
    )
    serialize_instance_summaries(
        instances,
        Path(args.per_polygon_stats_csv) if args.per_polygon_stats_csv else (output_root / "diameter_stats_per_polygon.csv"),
        Path(args.per_image_stats_csv) if args.per_image_stats_csv else (output_root / "diameter_stats_per_image.csv"),
        pixel_size=args.pixel_size,
        unit_name=args.unit,
    )
    print(f"Wrote {len(all_rows)} measurements to {output_root / 'diameters.csv'}")


if __name__ == "__main__":
    main()
