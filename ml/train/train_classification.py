"""
Optimized Texture-SHF Classification Training Pipeline (shf_exp protocol).

Implements the Texture-SHF `train_classification_exp` protocol in SEM-Annotator:
  1. Uses `ml.shf.shf`: O(N log N) heapq Morton-ordered QuadTree, density-balanced
     scoring (`--score-mode`), continuous saliency (`bth`, `canny`, `wavelet`,
     `localvar`, `psd`, `intensity`, `uniform`), exact `1 + 3k` length snapping,
     and batched GPU `roi_align` extraction (`--extract-on gpu`, default).
  2. Supports `--method base` on GPU (`.unfold()` for ViT/SAM/DINOv3/RF-DETR; direct
     full-image forward for dense Swin/SwinV2) with zero CPU patchification loops.
  3. Supports all 6 SHF backbones:
       - `vit`: `SHFVisionTransformerExp` + CLS head
       - `sam`: Hybrid windowed + global `SHFSAMEncoderExp` + CLS head
       - `swin` / `swinv2`: Non-masking compact Morton-grid `SwinSHFClassifierExp`
         (and `SwinBaseClassifierExp` for `--method base`)
       - `dinov3`: `DinoSHFBackboneExp` + CLS head with layer-wise LR decay
       - `rfdetr`: `DinoSHFEncoderExp` + CLS head
  4. Supports `folder`, `filename`, and `mask_presence` label discovery, separate
     train/val/test dataset instances, `--mixed-precision auto`, `--resume`,
     checkpoint bundles with embedded class names & architecture metadata,
     `train_log.csv`, `loss_acc_curve.png`, and `summary_results.csv`.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
from contextlib import nullcontext
import gc
import importlib
import math
from pathlib import Path
import platform as _platform
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision.transforms.functional as TF
from tqdm import tqdm

# Ensure project root is in sys.path when invoked directly from ml/train/
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ml.model.dino import DinoSHFBackboneExp, build_dino_optimizer
from ml.model.rfdetr import DinoSHFEncoderExp
from ml.model.sam import SHFSAMEncoderExp, checkpoint_filter_fn, default_cfgs
from ml.model.swin import _build_morton_grid_index, compute_compact_swin_grid
from ml.model.vit import (
    SHFVisionTransformerExp,
    SpatioStructuralPosEmbedExp,
    get_attention_backend_summary,
    resolve_backbone_dims,
)
from ml.shf.shf import (
    ALL_SHF_METHODS,
    ImagePatchify,
    extract_shf_patches_from_image,
    snap_fixed_length,
)
from ml.train.train_comparison import (
    _auto_num_workers,
    _resolve_mixed_precision,
    _resolve_swin_root,
    _worker_init_fn,
)

try:
    from ml.train.energy_monitor import EnergyMonitor
except ImportError:
    EnergyMonitor = None

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_classification_samples(
    root_dir: str,
    mask_dir: Optional[str] = None,
    label_mode: str = "folder",
    split_char: str = "-sample-",
) -> Tuple[List[Path], List[int], List[str]]:
    """
    Discover classification images and integer class labels under:
      - `folder`        : subdirectories of `root_dir` define sorted class names.
      - `filename`      : prefix before `split_char` in each filename defines class.
      - `mask_presence` : binary `['negative', 'positive']` from non-zero mask pixels.
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory {root_dir} not found.")

    image_paths: List[Path] = []
    labels: List[int] = []
    classes: List[str] = []

    if label_mode == "folder":
        classes = sorted([d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")])
        class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        for cls_name in classes:
            cls_dir = root / cls_name
            for img_path in sorted(cls_dir.glob("*")):
                if img_path.is_file() and img_path.suffix.lower() in IMG_EXTS:
                    image_paths.append(img_path)
                    labels.append(class_to_idx[cls_name])

    elif label_mode == "filename":
        all_files = sorted(f for f in root.glob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)
        classes = sorted({f.name.split(split_char)[0] for f in all_files})
        class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        for f in all_files:
            image_paths.append(f)
            labels.append(class_to_idx[f.name.split(split_char)[0]])

    elif label_mode == "mask_presence":
        if not mask_dir:
            raise ValueError("label_mode 'mask_presence' requires --mask-dir.")
        mroot = Path(mask_dir)
        classes = ["negative", "positive"]
        all_imgs = sorted(f for f in root.glob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)
        for img_path in tqdm(all_imgs, desc="Labeling by mask presence"):
            mask_path = mroot / img_path.name
            if not mask_path.exists():
                for ext in (".png", ".tif", ".tiff", ".jpg", ".jpeg"):
                    cand = mroot / (img_path.stem + ext)
                    if cand.exists():
                        mask_path = cand
                        break
            label = 0
            if mask_path.exists() and np.any(np.array(Image.open(mask_path)) > 0):
                label = 1
            image_paths.append(img_path)
            labels.append(label)
    else:
        raise ValueError(f"Unknown label_mode: {label_mode}")

    if not image_paths:
        raise FileNotFoundError(f"No supported images found in {root_dir} under label_mode={label_mode}")
    return image_paths, labels, classes


class ClassificationDatasetExp(Dataset):
    """
    Optimized SHF/Base classification dataset extracting patches on GPU (`extract_on='gpu'`)
    or CPU (`INTER_AREA`).
    """

    def __init__(
        self,
        root_dir: str,
        mask_dir: Optional[str] = None,
        target_size: int = 1024,
        fixed_length: int = 1228,
        patch_size: int = 16,
        label_mode: str = "folder",
        split_char: str = "-sample-",
        method: str = "bth",
        invert: Optional[bool] = None,
        fixed_threshold: Optional[int] = None,
        is_train: bool = True,
        bgr: bool = False,
        extract_on: str = "gpu",
        score_mode: str = "density",
        continuous_saliency: bool = True,
        brightness_jitter: float = 0.0,
        samples: Optional[Tuple[List[Path], List[int], List[str]]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.target_size = int(target_size)
        self.fixed_length = int(fixed_length)
        self.patch_size = int(patch_size)
        self.label_mode = label_mode
        self.split_char = split_char
        self.method = method
        self.invert = invert
        self.fixed_threshold = fixed_threshold
        self.is_train = is_train
        self.bgr = bgr
        self.extract_on = extract_on
        self.brightness_jitter = float(brightness_jitter)

        if samples is not None:
            self.image_paths, self.labels, self.classes = samples
        else:
            self.image_paths, self.labels, self.classes = discover_classification_samples(
                root_dir, mask_dir=mask_dir, label_mode=label_mode, split_char=split_char
            )
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        if self.method != "base":
            self.patchify = ImagePatchify(
                fixed_length=self.fixed_length,
                patch_size=self.patch_size,
                num_channels=3,
                is_train=is_train,
                method=method,
                invert=invert,
                fixed_threshold=fixed_threshold,
                score_mode=score_mode,
                continuous_saliency=continuous_saliency,
            )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        img_path = self.image_paths[idx]
        label = int(self.labels[idx])

        pil_img = Image.open(img_path).convert("RGB")
        if self.bgr:
            pil_img = Image.fromarray(np.array(pil_img)[..., ::-1])
        if pil_img.size != (self.target_size, self.target_size):
            pil_img = pil_img.resize((self.target_size, self.target_size), Image.BICUBIC)

        if self.is_train:
            if random.random() > 0.5:
                pil_img = TF.hflip(pil_img)
            if random.random() > 0.5:
                pil_img = TF.vflip(pil_img)
            if self.brightness_jitter > 0.0:
                factor = 1.0 + random.uniform(-self.brightness_jitter, self.brightness_jitter)
                pil_img = TF.adjust_brightness(pil_img, factor)

        img_np = np.array(pil_img)

        if self.method == "base":
            full_u8 = torch.from_numpy(np.ascontiguousarray(img_np.transpose(2, 0, 1)))
            return {
                "full_image_u8": full_u8,
                "label": torch.tensor(label, dtype=torch.long),
            }

        if self.extract_on == "gpu":
            coords, sizes, pos, _, _ = self.patchify(img_np, return_patches=False)
            full_u8 = torch.from_numpy(np.ascontiguousarray(img_np.transpose(2, 0, 1)))
            return {
                "full_image_u8": full_u8,
                "positions": torch.from_numpy(pos),
                "sizes": torch.from_numpy(sizes),
                "coords": torch.from_numpy(coords),
                "label": torch.tensor(label, dtype=torch.long),
            }

        seq_patches, _, _, qdt, _ = self.patchify(img_np, return_patches=True)
        coords_np, sizes_np, pos_np = qdt.get_geometry()
        patches_np = np.stack(seq_patches, axis=0)
        if patches_np.shape[0] > self.fixed_length:
            patches_np = patches_np[:self.fixed_length]
        elif patches_np.shape[0] < self.fixed_length:
            diff = self.fixed_length - patches_np.shape[0]
            patches_np = np.concatenate(
                [patches_np, np.zeros((diff, self.patch_size, self.patch_size, 3), dtype=patches_np.dtype)],
                axis=0,
            )

        patches_t = torch.from_numpy(patches_np).permute(0, 3, 1, 2).float()
        mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1)
        patches_t = (patches_t / 255.0 - mean) / std
        return {
            "patches": patches_t,
            "positions": torch.from_numpy(pos_np),
            "sizes": torch.from_numpy(sizes_np),
            "coords": torch.from_numpy(coords_np),
            "label": torch.tensor(label, dtype=torch.long),
        }


ClassificationDataset = ClassificationDatasetExp


def prepare_cls_batch_on_device(
    batch: dict,
    device: torch.device,
    patch_size: int,
    method: str,
    is_pixel_model: bool = False,
) -> dict:
    """Move batch to device and run batched GPU patch extraction (`roi_align` or `unfold`)."""
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v

    if "full_image_u8" in out:
        full_img = out.pop("full_image_u8").float().div_(255.0)
        out["full_image"] = full_img

        if method == "base" and not is_pixel_model:
            mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=device, dtype=full_img.dtype).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_DEFAULT_STD, device=device, dtype=full_img.dtype).view(1, 3, 1, 1)
            norm_img = (full_img - mean) / std
            B, C, H, W = norm_img.shape
            P = patch_size
            Hp, Wp = H // P, W // P
            N = Hp * Wp
            out["patches"] = (
                norm_img.unfold(2, P, P)
                .unfold(3, P, P)
                .permute(0, 2, 3, 1, 4, 5)
                .reshape(B, N, C, P, P)
                .contiguous()
            )
            gy, gx = torch.meshgrid(
                torch.arange(Hp, device=device, dtype=torch.float32),
                torch.arange(Wp, device=device, dtype=torch.float32),
                indexing="ij",
            )
            out["positions"] = torch.stack([(gx + 0.5) * P, (gy + 0.5) * P], dim=-1).reshape(1, N, 2).expand(B, N, 2)
            out["sizes"] = torch.full((B, N), float(P), device=device, dtype=torch.float32)
        elif "patches" not in out and "coords" in out:
            patches, _ = extract_shf_patches_from_image(
                images=full_img,
                coords=out["coords"],
                patch_size=patch_size,
                imagenet_norm=True,
                masks=None,
            )
            out["patches"] = patches

    return out


# ---------------------------------------------------------------------------
# Classifiers
# ---------------------------------------------------------------------------

class SwinBaseClassifierExp(nn.Module):
    """Dense pixel-space Swin / SwinV2 classifier for `--method base`."""

    def __init__(self, swin_cls, num_classes: int, input_size: int = 1024, patch_size: int = 16, is_v2: bool = False) -> None:
        super().__init__()
        depths = (2, 2, 6, 2)
        feat_grid = input_size // patch_size
        min_grid = feat_grid // (2 ** (len(depths) - 1))
        window_size = max(w for w in range(1, 9) if min_grid % w == 0)
        v2_kw = {"pretrained_window_sizes": [0, 0, 0, 0]} if is_v2 else {}
        self.backbone = swin_cls(
            img_size=input_size,
            patch_size=patch_size,
            in_chans=3,
            num_classes=num_classes,
            embed_dim=96,
            depths=list(depths),
            num_heads=[3, 6, 12, 24],
            window_size=window_size,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_path_rate=0.1,
            ape=False,
            patch_norm=True,
            **v2_kw,
        )

    def forward(self, batch: dict) -> torch.Tensor:
        return self.backbone(batch["full_image"])


class SwinSHFClassifierExp(nn.Module):
    """Non-masking compact Morton-grid Swin / SwinV2 SHF classifier."""

    def __init__(
        self,
        swin_cls,
        num_classes: int,
        img_size: int = 1024,
        patch_size: int = 16,
        fixed_length: int = 1228,
        embed_dim: int = 96,
        depths: Tuple[int, ...] = (2, 2, 6, 2),
        num_heads: Tuple[int, ...] = (3, 6, 12, 24),
        is_v2: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        grid_side, window_size = compute_compact_swin_grid(fixed_length, n_stages=len(depths))
        self.grid_side = grid_side
        self.window_size = window_size

        patch_dim = 3 * patch_size * patch_size
        self.shf_patch_embed = nn.Linear(patch_dim, embed_dim)
        self.shf_patch_norm = nn.LayerNorm(embed_dim)
        self.shf_pos_embed = SpatioStructuralPosEmbedExp(embed_dim, img_size=img_size)

        v2_kw = {"pretrained_window_sizes": [0, 0, 0, 0]} if is_v2 else {}
        self.backbone = swin_cls(
            img_size=grid_side * patch_size,
            patch_size=patch_size,
            in_chans=3,
            num_classes=0,
            embed_dim=embed_dim,
            depths=list(depths),
            num_heads=list(num_heads),
            window_size=window_size,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_path_rate=0.1,
            ape=False,
            patch_norm=True,
            **v2_kw,
        )
        self.backbone.patch_embed = nn.Identity()
        final_dim = embed_dim * (2 ** (len(depths) - 1))
        self.head = nn.Linear(final_dim, num_classes)
        self.register_buffer(
            "morton_grid_idx",
            _build_morton_grid_index(grid_side, fixed_length),
            persistent=False,
        )

    def forward(self, batch: dict) -> torch.Tensor:
        patches = batch["patches"]
        positions = batch["positions"]
        sizes = batch["sizes"]
        B, N = patches.shape[:2]
        M = self.grid_side

        tok = self.shf_patch_norm(self.shf_patch_embed(patches.flatten(2)))
        tok = tok + self.shf_pos_embed(positions, sizes)
        tok = tok * (sizes > 0).unsqueeze(-1).to(tok.dtype)

        grid_idx = self.morton_grid_idx[:N]
        x = tok.new_zeros((B, M * M, self.embed_dim))
        x[:, grid_idx, :] = tok
        x = self.backbone.pos_drop(x)
        for layer in self.backbone.layers:
            x = layer(x)
        x = self.backbone.norm(x)
        x = x.mean(dim=1)
        return self.head(x)


class TokenEncoderClassifierExp(nn.Module):
    """Wraps ViT-Exp / SAM-Exp / DINO-Exp / RF-DETR-Exp encoders via CLS token head."""

    def __init__(self, encoder: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.embed_dim, num_classes)

    def forward(self, batch: dict) -> torch.Tensor:
        if hasattr(self.encoder, "forward_features"):
            out = self.encoder.forward_features(batch)
            cls = out["cls_token"] if isinstance(out, dict) else out[:, 0]
        else:
            out = self.encoder(batch["patches"], batch["positions"], batch["sizes"])
            cls = out["cls_token"]
        return self.head(cls)


SwinBaseClassifier = SwinBaseClassifierExp
SwinSHFClassifier = SwinSHFClassifierExp
TokenEncoderClassifier = TokenEncoderClassifierExp


def _import_swin_cls(is_v2: bool):
    swin_root = _resolve_swin_root()
    if swin_root is None:
        raise RuntimeError(
            "Swin-Transformer repo not found. Place Swin-Transformer inside or adjacent to the project root."
        )
    if swin_root in sys.path:
        sys.path.remove(swin_root)
    sys.path.insert(0, swin_root)
    importlib.invalidate_caches()
    for k in list(sys.modules.keys()):
        if k == "models" or k.startswith("models."):
            sys.modules.pop(k, None)
    mod = importlib.import_module("models.swin_transformer_v2" if is_v2 else "models.swin_transformer")
    return mod.SwinTransformerV2 if is_v2 else mod.SwinTransformer


def build_classifier_exp(
    model_name: str,
    method: str,
    num_outputs: int,
    target_size: int,
    patch_size: int,
    fixed_length: int,
    device: torch.device,
    args,
) -> Tuple[nn.Module, bool]:
    """Build classifier model and return `(model, is_pixel_model)`."""
    m = model_name.lower()
    if m in ("swin", "swinv2"):
        is_v2 = (m == "swinv2")
        swin_cls = _import_swin_cls(is_v2)
        if method == "base":
            return SwinBaseClassifierExp(swin_cls, num_outputs, target_size, patch_size, is_v2=is_v2).to(device), True
        return SwinSHFClassifierExp(swin_cls, num_outputs, target_size, patch_size, fixed_length, is_v2=is_v2).to(device), False

    scale = getattr(args, "backbone_scale", "base")
    pretrained = getattr(args, "pretrained", None)
    if pretrained and m == "sam" and scale != "base":
        scale = "base"
    if pretrained and m in ("dino", "dinov3") and scale not in ("small", "base"):
        scale = "small"

    embed_dim, depth, num_heads = resolve_backbone_dims(
        scale, getattr(args, "embed_dim", None), getattr(args, "depth", None), getattr(args, "num_heads", None)
    )

    if m == "vit":
        enc = SHFVisionTransformerExp(
            img_size=target_size, patch_size=patch_size, embed_dim=embed_dim, depth=depth, num_heads=num_heads
        )
        return TokenEncoderClassifierExp(enc, num_outputs).to(device), False

    if m == "sam":
        enc = SHFSAMEncoderExp(
            img_size=target_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            window_tokens=int(getattr(args, "sam_window_tokens", None) or 196),
        )
        if pretrained == "auto" and embed_dim == 768 and depth == 12:
            sam_cfg = default_cfgs.get("samvit_base_patch16.sa1b")
            if sam_cfg:
                try:
                    sd = checkpoint_filter_fn(load_state_dict_from_url(sam_cfg["url"], map_location=device), enc)
                    enc_sd = {k: v for k, v in sd.items() if k in enc.state_dict() and enc.state_dict()[k].shape == v.shape}
                    enc.load_state_dict(enc_sd, strict=False)
                except Exception as exc:
                    print(f"[Warning][SAM-Cls] Could not download SAM-B weights ({exc}). Continuing from scratch.")
        elif pretrained and pretrained != "auto" and os.path.exists(str(pretrained)):
            ckpt = torch.load(pretrained, map_location=device, weights_only=False)
            sd = ckpt.get("model", ckpt)
            if any(k.startswith("image_encoder.") for k in sd):
                sd = checkpoint_filter_fn(sd, enc)
            enc_sd = {k: v for k, v in sd.items() if k in enc.state_dict() and enc.state_dict()[k].shape == v.shape}
            enc.load_state_dict(enc_sd, strict=False)
        return TokenEncoderClassifierExp(enc, num_outputs).to(device), False

    if m in ("dino", "dinov3"):
        if pretrained and scale == "small" and getattr(args, "depth", None) is None:
            depth = 12
        enc = DinoSHFBackboneExp(
            embed_dim=embed_dim, depth=depth, num_heads=num_heads, patch_size=patch_size, img_size=target_size
        )
        if pretrained:
            src = "auto" if str(pretrained).lower() == "auto" else str(pretrained)
            ltype = "hub" if src == "auto" else ("local" if os.path.exists(src) else "hf")
            enc.load_pretrained(src, source_type=ltype)
        return TokenEncoderClassifierExp(enc, num_outputs).to(device), False

    if m == "rfdetr":
        enc = DinoSHFEncoderExp(
            embed_dim=embed_dim, depth=depth, num_heads=num_heads, patch_size=patch_size, img_size=target_size
        )
        return TokenEncoderClassifierExp(enc, num_outputs).to(device), False

    raise ValueError(f"Unknown classification model: {model_name}")


build_classifier = build_classifier_exp


# ---------------------------------------------------------------------------
# Train / Eval Loops
# ---------------------------------------------------------------------------

def _amp_ctx(device: torch.device, mp_mode: str):
    if device.type == "cuda" and mp_mode in ("bf16", "fp16"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16 if mp_mode == "bf16" else torch.float16)
    return nullcontext()


def train_one_epoch(model, loader, criterion, optimizer, device, patch_size, method, is_pixel_model, mp_mode, scaler, no_print):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc="Training", disable=no_print)
    for raw_batch in pbar:
        batch = prepare_cls_batch_on_device(raw_batch, device, patch_size, method, is_pixel_model)
        optimizer.zero_grad(set_to_none=True)
        with _amp_ctx(device, mp_mode):
            outputs = model(batch)
            loss = criterion(outputs, batch["label"])
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        bs = batch["label"].size(0)
        running_loss += float(loss.detach().item()) * bs
        _, predicted = outputs.max(1)
        total += bs
        correct += int(predicted.eq(batch["label"]).sum().item())
        pbar.set_postfix(loss=f"{loss.detach().item():.4f}", acc=f"{100.0 * correct / max(1, total):.2f}%")
    return running_loss / max(1, total), 100.0 * correct / max(1, total)


def validate_cls(model, loader, criterion, device, patch_size, method, is_pixel_model, mp_mode):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for raw_batch in loader:
            batch = prepare_cls_batch_on_device(raw_batch, device, patch_size, method, is_pixel_model)
            with _amp_ctx(device, mp_mode):
                outputs = model(batch)
                loss = criterion(outputs, batch["label"])
            bs = batch["label"].size(0)
            running_loss += float(loss.detach().item()) * bs
            _, predicted = outputs.max(1)
            total += bs
            correct += int(predicted.eq(batch["label"]).sum().item())
    return running_loss / max(1, total), 100.0 * correct / max(1, total)


def run_session(args, model_name: str, method: str, fixed_length: int, seed: int, device: torch.device) -> dict:
    set_seed(seed)
    mp_mode = _resolve_mixed_precision(args.mixed_precision)
    cov_tag = f"cov{args.coverage}" if method != "base" else "base"
    param_str = f"{model_name}_{method}_{cov_tag}_fl{fixed_length}_seed{seed}" if method != "base" else f"{model_name}_base_seed{seed}"
    output_dir = os.path.join(args.output_base, param_str)
    if not args.no_save:
        os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 72)
    print(f" [CLS-SHF-Exp] Model={model_name} | Method={method} | Len={fixed_length} | Scale={args.backbone_scale} | Seed={seed}")
    print(f" Output Dir: {output_dir}")
    print(f" Attn={get_attention_backend_summary()} | AMP={mp_mode}")
    print("=" * 72)

    samples = discover_classification_samples(
        args.data_dir, mask_dir=args.mask_dir, label_mode=args.label_mode, split_char=args.split_char
    )
    ds_kw = dict(
        root_dir=args.data_dir,
        mask_dir=args.mask_dir,
        target_size=args.target_size,
        fixed_length=fixed_length,
        patch_size=args.patch_size,
        label_mode=args.label_mode,
        split_char=args.split_char,
        method=method,
        invert=args.inv,
        fixed_threshold=args.texture_threshold,
        bgr=args.bgr,
        extract_on=args.extract_on,
        score_mode=args.score_mode,
        continuous_saliency=args.continuous_saliency,
        brightness_jitter=args.brightness_jitter,
        samples=samples,
    )
    train_full = ClassificationDatasetExp(is_train=True, **ds_kw)
    eval_full = ClassificationDatasetExp(is_train=False, **ds_kw)
    classes = list(train_full.classes)
    num_classes = len(classes)
    print(f" Discovered {len(train_full)} images across {num_classes} classes: {classes}")

    n_total = len(train_full)
    indices = list(range(n_total))
    random.Random(seed).shuffle(indices)

    val_split = max(0.0, min(args.val_split, 0.5))
    test_split = max(0.0, min(args.test_split, 0.5))
    n_test = int(math.floor(n_total * test_split)) if test_split > 0 else 0
    n_val = int(math.floor(n_total * val_split)) if val_split > 0 else 0
    n_train = max(1, n_total - n_val - n_test)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:n_train + n_val + n_test]

    train_ds = Subset(train_full, train_idx)
    val_ds = Subset(eval_full, val_idx) if len(val_idx) > 0 else None
    test_ds = Subset(eval_full, test_idx) if len(test_idx) > 0 else None

    nw = _auto_num_workers(args.num_workers)
    ctx = ("spawn" if _platform.system() == "Windows" else "forkserver") if nw > 0 else None
    dl_kw = dict(
        batch_size=args.batch_size,
        num_workers=nw,
        pin_memory=True,
        persistent_workers=(nw > 0),
        worker_init_fn=_worker_init_fn if nw > 0 else None,
        multiprocessing_context=ctx,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **dl_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **dl_kw) if val_ds is not None else train_loader
    test_loader = DataLoader(test_ds, shuffle=False, **dl_kw) if test_ds is not None else None

    embed_dim, depth, num_heads = resolve_backbone_dims(
        args.backbone_scale, args.embed_dim, args.depth, args.num_heads
    )
    model, is_pixel_model = build_classifier_exp(
        model_name, method, num_classes, args.target_size, args.patch_size, fixed_length, device, args
    )
    criterion = nn.CrossEntropyLoss()
    if model_name.lower() in ("dino", "dinov3"):
        optimizer = build_dino_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, layer_lr_decay=args.layer_lr_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and mp_mode == "fp16") else None

    best_acc = -1.0
    epochs_no_imp = 0
    start_epoch = 0
    tr_losses, va_losses, tr_accs, va_accs = [], [], [], []

    best_ckpt = os.path.join(output_dir, f"best_model_{model_name.lower()}.pth")
    best_ckpt_alias = os.path.join(output_dir, "best_model.pth")

    if args.resume and os.path.exists(args.resume):
        print(f"Resuming classification run from: {args.resume}")
        ckpt_data = torch.load(args.resume, map_location=device, weights_only=False)
        if isinstance(ckpt_data, dict) and "model_state" in ckpt_data:
            model.load_state_dict(ckpt_data["model_state"])
            if "optimizer_state" in ckpt_data:
                optimizer.load_state_dict(ckpt_data["optimizer_state"])
            start_epoch = int(ckpt_data.get("epoch", 0)) + 1
            best_acc = float(ckpt_data.get("best_val_acc", -1.0))
            tr_losses = list(ckpt_data.get("tr_losses", []))
            va_losses = list(ckpt_data.get("va_losses", []))
            tr_accs = list(ckpt_data.get("tr_accs", []))
            va_accs = list(ckpt_data.get("va_accs", []))
            epochs_no_imp = int(ckpt_data.get("epochs_no_imp", 0))
        else:
            model.load_state_dict(ckpt_data)

    def _save_cls_bundle(path: str, ep: int):
        ckpt_args = dict(vars(args))
        ckpt_args["model"] = model_name.lower()
        ckpt_args["method"] = method.lower()
        ckpt_args["fixed_length"] = int(fixed_length)
        ckpt_args["embed_dim"] = int(embed_dim)
        ckpt_args["depth"] = int(depth)
        ckpt_args["num_heads"] = int(num_heads)
        payload = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": ep,
            "best_val_acc": best_acc,
            "classes": classes,
            "class_to_idx": train_full.class_to_idx,
            "num_classes": num_classes,
            "is_pixel_model": is_pixel_model,
            "tr_losses": tr_losses,
            "va_losses": va_losses,
            "tr_accs": tr_accs,
            "va_accs": va_accs,
            "epochs_no_imp": epochs_no_imp,
            "task": "classification",
            "protocol": "shf_exp",
            "args": ckpt_args,
        }
        torch.save(payload, path)

    monitor = EnergyMonitor(interval=2.0) if EnergyMonitor else None
    if monitor:
        monitor.start()

    last_epoch = start_epoch
    for epoch in range(start_epoch, args.epochs):
        last_epoch = epoch
        t0 = time.perf_counter()
        tr_loss, tr_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            args.patch_size,
            method,
            is_pixel_model,
            mp_mode,
            scaler,
            args.no_print,
        )
        va_loss, va_acc = validate_cls(
            model,
            val_loader,
            criterion,
            device,
            args.patch_size,
            method,
            is_pixel_model,
            mp_mode,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_sec = time.perf_counter() - t0

        tr_losses.append(tr_loss)
        va_losses.append(va_loss)
        tr_accs.append(tr_acc)
        va_accs.append(va_acc)

        print(
            f"Epoch {epoch + 1}/{args.epochs} ({ep_sec:.2f}s) | "
            f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.2f}% | "
            f"Val Loss: {va_loss:.4f}, Acc: {va_acc:.2f}%"
        )

        if va_acc > best_acc:
            best_acc = va_acc
            epochs_no_imp = 0
            if not args.no_save and args.save_models:
                _save_cls_bundle(best_ckpt, epoch)
                _save_cls_bundle(best_ckpt_alias, epoch)
                print(f"  -> New best val Acc {best_acc:.2f}% — saved.")
        else:
            epochs_no_imp += 1

        if not args.no_save:
            csv_path = os.path.join(output_dir, "train_log.csv")
            stats = monitor.get_stats() if monitor else {"joules": 0.0, "kwh": 0.0}
            new_file = not os.path.exists(csv_path)
            with open(csv_path, "a") as f:
                if new_file:
                    f.write("epoch,epoch_sec,train_loss,train_acc,val_loss,val_acc,joules,kwh\n")
                f.write(
                    f"{epoch + 1},{ep_sec:.4f},{tr_loss:.4f},{tr_acc:.2f},"
                    f"{va_loss:.4f},{va_acc:.2f},{stats['joules']:.2f},{stats['kwh']:.6f}\n"
                )

            if (epoch + 1) % 5 == 0 or (epoch + 1) == args.epochs:
                plt.figure(figsize=(10, 4))
                plt.subplot(1, 2, 1)
                plt.plot(tr_losses, label="Train Loss")
                plt.plot(va_losses, label="Val Loss")
                plt.title(f"Loss — {model_name} {method}")
                plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
                plt.subplot(1, 2, 2)
                plt.plot(tr_accs, label="Train Acc")
                plt.plot(va_accs, label="Val Acc")
                plt.title("Accuracy (%)")
                plt.xlabel("Epoch"); plt.ylabel("Acc (%)"); plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, "loss_acc_curve.png"))
                plt.close()

        if args.patience is not None and epochs_no_imp >= args.patience:
            print(f"  [Early Stop] No improvement for {args.patience} epochs.")
            break
        if args.target_acc is not None and va_acc >= args.target_acc:
            print(f"  [Target Reached] Accuracy {va_acc:.2f}% >= {args.target_acc}%.")
            break

    if not args.no_save and args.save_models:
        _save_cls_bundle(os.path.join(output_dir, "final_model.pth"), last_epoch)

    test_acc = best_acc
    if test_loader is not None:
        if os.path.exists(best_ckpt):
            best_bundle = torch.load(best_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(best_bundle["model_state"])
        _, test_acc = validate_cls(
            model, test_loader, criterion, device, args.patch_size, method, is_pixel_model, mp_mode
        )
        print(f"--- Final Test Split Accuracy: {test_acc:.2f}% ---")

    res = {"acc": best_acc, "test_acc": test_acc, "joules": 0.0, "kwh": 0.0}
    if monitor:
        monitor.stop()
        st = monitor.get_stats()
        res["joules"], res["kwh"] = st["joules"], st["kwh"]

    del model, optimizer, train_loader, val_loader, train_ds, val_ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return res


def main():
    parser = argparse.ArgumentParser(description="Optimized Texture-SHF (shf_exp) Classification Training Pipeline.")
    parser.add_argument("--data-dir", "--image-dir", dest="data_dir", type=str, required=True, help="Path to images (class subfolders or flat directory).")
    parser.add_argument("--mask-dir", type=str, default=None, help="Path to masks (required for --label-mode mask_presence).")
    parser.add_argument("--label-mode", choices=["folder", "filename", "mask_presence"], default="folder")
    parser.add_argument("--split-char", type=str, default="-sample-")
    parser.add_argument("--bgr", action="store_true")

    parser.add_argument("--method", choices=list(ALL_SHF_METHODS), default="bth")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--inv", dest="inv", action="store_true", default=None)
    parser.add_argument("--no-inv", dest="inv", action="store_false")
    parser.add_argument("--texture-threshold", type=int, default=None)
    parser.add_argument("--model", choices=["vit", "sam", "swin", "swinv2", "dinov3", "rfdetr"], default="vit")
    parser.add_argument("--models", nargs="+", default=None)

    # Texture-SHF shf_exp protocol flags
    parser.add_argument("--backbone-scale", choices=["light", "small", "base"], default="base")
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--sam-window-tokens", type=int, default=196)
    parser.add_argument("--extract-on", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--score-mode", choices=["density", "count"], default="density")
    parser.add_argument("--no-continuous-saliency", dest="continuous_saliency", action="store_false", default=True)

    # Training & splits
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--layer-lr-decay", type=float, default=0.9)
    parser.add_argument("--brightness-jitter", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--target-size", type=int, default=1024)
    parser.add_argument("--coverage", type=float, default=0.30)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--val-split", type=float, default=0.20)
    parser.add_argument("--test-split", type=float, default=0.0)
    parser.add_argument("--output-base", type=str, default="./output_classification")
    parser.add_argument("--pretrained", nargs="?", const="auto", default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--mixed-precision", choices=["auto", "no", "fp16", "bf16"], default="auto")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--full-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--target-acc", type=float, default=None)
    parser.add_argument("--no-print", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--save-models", dest="save_models", action="store_true", default=True)
    parser.add_argument("--no-save-models", dest="save_models", action="store_false")
    args = parser.parse_args()

    device = (
        torch.device("cpu")
        if args.gpu.lower() == "cpu"
        else torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    )
    if args.no_print:
        sys.stdout = open(os.devnull, "w")

    def get_fl(method: str, cov: float) -> int:
        if method == "base":
            return (args.target_size // args.patch_size) ** 2
        return snap_fixed_length(int((args.target_size * args.target_size * cov) // (args.patch_size ** 2)), min_length=16)

    all_models = ["vit", "sam", "swin", "swinv2", "dinov3", "rfdetr"]
    all_methods = ["base", "canny", "bth", "wavelet", "localvar"]
    models_to_run = (
        (all_models if "all" in [x.lower() for x in args.models] else [x.lower() for x in args.models])
        if args.models
        else ([args.model] if args.model else ["vit", "sam", "swin"])
    )
    methods_to_run = (
        (all_methods if "all" in [x.lower() for x in args.methods] else [x.lower() for x in args.methods])
        if args.methods
        else (["base", "canny", "bth", "wavelet"] if args.full_run else [args.method.lower()])
    )

    if args.full_run or args.models or args.methods:
        seeds = args.seeds if args.seeds else ([2, 10, 40] if args.full_run else [args.seed])
        results = {}
        for s in seeds:
            for m in models_to_run:
                for meth in methods_to_run:
                    try:
                        fl = get_fl(meth, args.coverage)
                        results[(s, m, meth)] = run_session(args, m, meth, fl, s, device)
                    except Exception as e:
                        print(f"Failed Seed={s} Model={m} Method={meth}: {e}")

        if not args.no_save:
            os.makedirs(args.output_base, exist_ok=True)
            summary_path = os.path.join(args.output_base, "summary_results.csv")
            with open(summary_path, "w") as f:
                f.write("seed,model,method,best_val_acc,test_acc,joules,kwh\n")
                for (s_val, m_val, meth_val), v in results.items():
                    f.write(
                        f"{s_val},{m_val},{meth_val},{v['acc']:.4f},{v['test_acc']:.4f},"
                        f"{v['joules']:.2f},{v['kwh']:.6f}\n"
                    )
            print(f"\nSummary results saved to: {summary_path}")
    else:
        fl = get_fl(args.method, args.coverage)
        run_session(args, args.model, args.method, fl, args.seed, device)


if __name__ == "__main__":
    main()

