"""
Optimized Texture-SHF Training Pipeline (shf_exp protocol).

Implements the full Texture-SHF `shf_exp` training and evaluation protocol:
  1. O(N log N) heapq Morton-ordered QuadTree + continuous saliency (`bth`, `canny`,
     `wavelet`, `localvar`, `psd`, `intensity`, `uniform`) + exact `1 + 3k` length snapping.
  2. Batched GPU `roi_align` patch & soft-area mask extraction (`--extract-on gpu`, default)
     with CPU `INTER_AREA` / `INTER_NEAREST` fallback (`--extract-on cpu`).
  3. All SHF backbones:
       - `sam`: Hybrid local-window + sparse-global `SHFSAMEncoderExp`
       - `vit`: `SHFVisionTransformerExp`
       - `swin` / `swinv2`: Non-masking compact Morton-grid `SwinSHFNetExp`
       - `dinov3`: Fixed-coord `DinoSHFBackboneExp` with layer-wise LR decay
       - `rfdetr`: Multi-scale hole-filled `RFDETRSegModelExp`
     Plus dense pixel-space `PixelDataset` baselines under `--method base`.
  4. Neighbor-aware `PatchSpatialDecoder` (`--no-spatial-decoder` to disable) and
     `AreaWeightedDiceBCELoss` (`--no-area-weighted-loss` to disable).
  5. Vectorized size-grouped `reconstruct_batch_preds`, auto `bf16`/`fp16` mixed precision,
     zero per-batch CUDA sync stalls (unless `--profile-sync`), checkpoint resume,
     and timing/energy CSV + plot outputs.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
from contextlib import nullcontext
import gc
from glob import glob
import importlib
import math
from pathlib import Path
import platform as _platform
import random
import sys
import time
import traceback

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision.transforms.functional as TF
from tqdm import tqdm

try:
    import accelerate
except ImportError:
    accelerate = None

# Ensure project root is in sys.path when invoked directly (e.g. `cd ml/train && accelerate launch train_comparison.py`)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ml.model.dino import build_dino_model_exp, build_dino_optimizer
from ml.model.rfdetr import build_rfdetr_model_exp, build_rfdetr_optimizer_exp
from ml.model.sam import (
    SHFSAMEncoderExp,
    checkpoint_filter_fn,
    create_sam_b_variant,
    default_cfgs,
)
from ml.model.swin import build_swin_shf_model_exp
from ml.model.vit import (
    GDTModelWrapperExp,
    SHFVisionTransformerExp,
    get_attention_backend_summary,
    resolve_backbone_dims,
)
from ml.shf.shf import (
    ImagePatchify,
    extract_shf_patches_from_image,
    snap_fixed_length,
)

try:
    from ml.train.energy_monitor import EnergyMonitor
except ImportError:
    EnergyMonitor = None


def _resolve_swin_root():
    workspace_root = os.path.abspath(os.path.join(project_root, ".."))
    search_bases = [
        project_root,
        workspace_root,
        os.path.join(workspace_root, "Texture-SHF"),
        os.path.join(workspace_root, "HSV-SHF-ViTs-for-RS"),
    ]
    candidates = (
        ("Swin-Transformer-main", "Swin-Transformer-main"),
        ("Swin-Transformer", "Swin-Transformer"),
        ("Swin-Transformer-main",),
        ("Swin-Transformer",),
    )
    for base in search_bases:
        if not os.path.isdir(base):
            continue
        for cand in candidates:
            root = os.path.join(base, *cand)
            if os.path.exists(os.path.join(root, "models", "swin_transformer.py")):
                return root
    return None


SWIN_ROOT = _resolve_swin_root()


def _auto_num_workers(requested: int) -> int:
    if requested > 0:
        return requested
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus is not None:
        try:
            return max(0, min(int(slurm_cpus) - 1, 8))
        except ValueError:
            pass
    try:
        return max(0, min(len(os.sched_getaffinity(0)) - 1, 8))
    except (AttributeError, OSError):
        pass
    if os.name == "nt":
        # Windows uses multiprocessing spawn, which incurs heavy worker startup overhead when unspecified.
        return 0
    n = os.cpu_count() or 1
    return max(0, min(n - 1, 8))


def _worker_init_fn(worker_id: int) -> None:
    cv2.setNumThreads(0)
    worker_seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _resolve_mixed_precision(req: str) -> str:
    if req != "auto":
        return req
    if not torch.cuda.is_available():
        return "no"
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return "bf16"
    return "fp16"


class _IdentityAccelerator:
    def __init__(self, cpu=False, mixed_precision="no"):
        self.device = torch.device("cpu" if cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_processes = 1
        self.process_index = 0
        self.is_main_process = True
        self.is_local_main_process = True
        self.sync_gradients = True
        self.mixed_precision = mixed_precision

    def prepare(self, *objs):
        return objs if len(objs) != 1 else objs[0]

    def accumulate(self, _model):
        return nullcontext()

    def autocast(self):
        if self.device.type == "cuda" and self.mixed_precision in ("bf16", "fp16"):
            dt = torch.bfloat16 if self.mixed_precision == "bf16" else torch.float16
            return torch.amp.autocast("cuda", dtype=dt)
        return nullcontext()

    def backward(self, loss):
        loss.backward()

    def unwrap_model(self, model):
        return model

    def gather_for_metrics(self, data):
        return data

    def wait_for_everyone(self):
        return None


def create_accelerator(args):
    mp = _resolve_mixed_precision(args.mixed_precision)
    cpu_mode = args.gpu.lower() == "cpu"
    if accelerate is None:
        return _IdentityAccelerator(cpu=cpu_mode, mixed_precision=mp)
    ddp_kwargs = None
    try:
        from accelerate.utils import DistributedDataParallelKwargs

        ddp_kwargs = DistributedDataParallelKwargs(
            gradient_as_bucket_view=False,
            find_unused_parameters=True,
        )
    except ImportError:
        pass
    return accelerate.Accelerator(
        cpu=cpu_mode,
        mixed_precision=mp,
        gradient_accumulation_steps=args.grad_accumulation_steps,
        kwargs_handlers=[ddp_kwargs] if ddp_kwargs is not None else None,
    )


def _sync_stop_flag(flag: bool, device: torch.device) -> bool:
    tensor = torch.tensor([1 if flag else 0], device=device, dtype=torch.int32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return bool(tensor.item())


def repeat_items(items, repeat_factor: int):
    repeat_factor = max(1, int(repeat_factor))
    if repeat_factor == 1:
        return list(items)
    return list(items) * repeat_factor


def extract_uniform_patches(image_rgb: np.ndarray, mask_gray: np.ndarray, patch_size: int = 16):
    h, w = image_rgb.shape[:2]
    img_patches, mask_patches, sizes, centers, coords = [], [], [], [], []
    for row in range(0, h - patch_size + 1, patch_size):
        for col in range(0, w - patch_size + 1, patch_size):
            img_patches.append(image_rgb[row:row + patch_size, col:col + patch_size])
            mask_patches.append((mask_gray[row:row + patch_size, col:col + patch_size] > 127).astype(np.float32))
            sizes.append(patch_size)
            centers.append((col + patch_size * 0.5, row + patch_size * 0.5))
            coords.append([col, col + patch_size, row, row + patch_size])
    return (
        np.stack(img_patches, axis=0),
        np.stack(mask_patches, axis=0),
        np.array(sizes, dtype=np.float32),
        np.array(centers, dtype=np.float32),
        np.array(coords, dtype=np.float32),
    )


def _enforce_len_np(arr: np.ndarray, tgt_len: int) -> np.ndarray:
    curr = arr.shape[0]
    if curr > tgt_len:
        return arr[:tgt_len]
    if curr < tgt_len:
        pad_shape = list(arr.shape)
        pad_shape[0] = tgt_len - curr
        return np.concatenate([arr, np.zeros(pad_shape, dtype=arr.dtype)], axis=0)
    return arr


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class OnlineSHFDatasetExp(Dataset):
    """
    Fast SHF Dataset (shf_exp protocol):
      - In `extract_on='gpu'` mode: runs only saliency + O(N log N) QuadTree on CPU,
        sending compact uint8 full_image/full_mask + [N,4] coords so patches & masks
        are extracted in one batched GPU roi_align kernel.
      - In `extract_on='cpu'` mode: uses INTER_AREA downsampling for image patches
        and single-channel INTER_NEAREST for masks (no 3-ch mask_3ch overhead).
    """

    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        target_size: int,
        fixed_length: int,
        patch_size: int = 16,
        is_train: bool = True,
        method: str = "bth",
        invert=None,
        bgr: bool = False,
        fixed_threshold=None,
        extract_on: str = "gpu",
        score_mode: str = "density",
        continuous_saliency: bool = True,
        brightness_jitter: float = 0.0,
    ) -> None:
        self.image_paths = sorted(
            glob(os.path.join(image_dir, "*.png"))
            + glob(os.path.join(image_dir, "*.jpg"))
            + glob(os.path.join(image_dir, "*.jpeg"))
            + glob(os.path.join(image_dir, "*.tif"))
            + glob(os.path.join(image_dir, "*.tiff"))
        )
        self.mask_dir = mask_dir
        self.target_size = int(target_size)
        self.fixed_length = int(fixed_length)
        self.patch_size = int(patch_size)
        self.is_train = is_train
        self.method = method
        self.invert = invert
        self.bgr = bgr
        self.fixed_threshold = fixed_threshold
        self.extract_on = extract_on
        self.score_mode = score_mode
        self.continuous_saliency = continuous_saliency
        self.brightness_jitter = float(brightness_jitter)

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

    def __len__(self):
        return len(self.image_paths)

    def set_fixed_length(self, fixed_length: int):
        self.fixed_length = int(fixed_length)
        self.patchify = ImagePatchify(
            fixed_length=self.fixed_length,
            patch_size=self.patch_size,
            num_channels=3,
            is_train=self.is_train,
            method=self.method,
            invert=self.invert,
            fixed_threshold=self.fixed_threshold,
            score_mode=self.score_mode,
            continuous_saliency=self.continuous_saliency,
        )

    def _find_mask_path(self, basename_no_ext: str):
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            cand = os.path.join(self.mask_dir, basename_no_ext + ext)
            if os.path.exists(cand):
                return cand
        return None

    def __getitem__(self, idx: int):
        P = self.patch_size
        S = self.target_size
        target_len = self.fixed_length

        img_path = self.image_paths[idx]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        msk_path = self._find_mask_path(stem)

        pil_img = Image.open(img_path).convert("RGB")
        if self.bgr:
            arr = np.array(pil_img)[..., ::-1]
            pil_img = Image.fromarray(arr)
        pil_mask = Image.open(msk_path).convert("L") if msk_path else Image.new("L", pil_img.size, color=0)

        if pil_img.size != (S, S):
            pil_img = pil_img.resize((S, S), Image.BICUBIC)
        if pil_mask.size != (S, S):
            pil_mask = pil_mask.resize((S, S), Image.NEAREST)

        if self.is_train:
            if random.random() > 0.5:
                pil_img = TF.hflip(pil_img)
                pil_mask = TF.hflip(pil_mask)
            if random.random() > 0.5:
                pil_img = TF.vflip(pil_img)
                pil_mask = TF.vflip(pil_mask)
            if self.brightness_jitter > 0.0:
                factor = 1.0 + random.uniform(-self.brightness_jitter, self.brightness_jitter)
                pil_img = TF.adjust_brightness(pil_img, factor)

        img_np = np.array(pil_img)
        mask_np = np.array(pil_mask)
        mask_bin_u8 = (mask_np > 127).astype(np.uint8)

        if self.method == "base":
            t0 = time.thread_time()
            img_patches, mask_patches, seq_sizes, seq_pos, coords = extract_uniform_patches(
                img_np, mask_np, patch_size=P
            )
            tex_ms = 0.0
            part_ms = (time.thread_time() - t0) * 1000.0
            img_patches = _enforce_len_np(img_patches, target_len)
            mask_patches = _enforce_len_np(mask_patches, target_len)
            coords = _enforce_len_np(coords, target_len)
            seq_sizes = _enforce_len_np(seq_sizes, target_len)
            seq_pos = _enforce_len_np(seq_pos, target_len)

            t1 = time.thread_time()
            patches_t = torch.from_numpy(img_patches).permute(0, 3, 1, 2).float()
            mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1)
            patches_t = (patches_t / 255.0 - mean) / std
            mask_t = torch.from_numpy(mask_patches).unsqueeze(1).float()
            emb_ms = (time.thread_time() - t1) * 1000.0

            return {
                "patches": patches_t,
                "mask": mask_t,
                "full_mask": torch.from_numpy(mask_bin_u8.astype(np.float32)),
                "positions": torch.from_numpy(seq_pos),
                "sizes": torch.from_numpy(seq_sizes),
                "coords": torch.from_numpy(coords),
                "full_image": torch.from_numpy(img_np.transpose(2, 0, 1).copy()).float() / 255.0,
                "texture_ms": tex_ms,
                "partition_ms": part_ms,
                "embed_ms": emb_ms,
            }

        if self.extract_on == "gpu":
            coords, seq_sizes, seq_pos, _, timings = self.patchify(img_np, return_patches=False)
            t1 = time.thread_time()
            # Compact uint8 transfers — cast & roi_align run batched on GPU
            full_img_u8 = torch.from_numpy(np.ascontiguousarray(img_np.transpose(2, 0, 1)))
            full_msk_u8 = torch.from_numpy(np.ascontiguousarray(mask_bin_u8))
            emb_ms = (time.thread_time() - t1) * 1000.0
            return {
                "full_image_u8": full_img_u8,
                "full_mask_u8": full_msk_u8,
                "positions": torch.from_numpy(seq_pos),
                "sizes": torch.from_numpy(seq_sizes),
                "coords": torch.from_numpy(coords),
                "texture_ms": timings["texture_ms"],
                "partition_ms": timings["partition_ms"],
                "embed_ms": emb_ms,
            }

        # CPU extraction path (INTER_AREA image downsampling + 1-ch INTER_NEAREST mask)
        seq_patches, seq_sizes, seq_pos, qdt, timings = self.patchify(img_np, return_patches=True)
        t_part_s = time.thread_time()
        mask_patches_raw, _, _ = qdt.serialize(mask_bin_u8, P, 1, interpolation=cv2.INTER_NEAREST)
        img_patches = _enforce_len_np(np.stack(seq_patches, axis=0), target_len)
        mask_patches = _enforce_len_np(np.stack(mask_patches_raw, axis=0).astype(np.float32), target_len)
        coords, seq_sizes_arr, seq_pos_arr = qdt.get_geometry()
        part_ms = timings["partition_ms"] + (time.thread_time() - t_part_s) * 1000.0

        t1 = time.thread_time()
        patches_t = torch.from_numpy(img_patches).permute(0, 3, 1, 2).float()
        mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1)
        patches_t = (patches_t / 255.0 - mean) / std
        mask_t = torch.from_numpy(mask_patches).unsqueeze(1).float()
        emb_ms = (time.thread_time() - t1) * 1000.0

        return {
            "patches": patches_t,
            "mask": mask_t,
            "full_mask": torch.from_numpy(mask_bin_u8.astype(np.float32)),
            "positions": torch.from_numpy(seq_pos_arr),
            "sizes": torch.from_numpy(seq_sizes_arr),
            "coords": torch.from_numpy(coords),
            "texture_ms": timings["texture_ms"],
            "partition_ms": part_ms,
            "embed_ms": emb_ms,
        }


class PreprocessedSHFDatasetExp(Dataset):
    """Loads preprocessed .npz files without building pixel-space Swin shf_mask."""

    def __init__(self, preproc_dir, image_paths, mask_dir, target_size, fixed_length, patch_size=16, is_train=True, bgr=False):
        self.image_paths = image_paths
        self.mask_dir = mask_dir
        self.target_size = target_size
        self.fixed_length = fixed_length
        self.patch_size = patch_size
        self.is_train = is_train
        self.bgr = bgr
        self.paths = []
        for img_p in image_paths:
            stem = os.path.splitext(os.path.basename(img_p))[0]
            npz_path = os.path.join(preproc_dir, stem + ".npz")
            self.paths.append(npz_path if os.path.exists(npz_path) else None)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        target_len = self.fixed_length
        P = self.patch_size
        stem = os.path.splitext(os.path.basename(self.image_paths[idx]))[0]
        mask_gt = np.zeros((self.target_size, self.target_size), dtype=np.float32)
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            m_path = os.path.join(self.mask_dir, stem + ext)
            if os.path.exists(m_path):
                m_arr = np.array(Image.open(m_path).convert("L"))
                if m_arr.shape != (self.target_size, self.target_size):
                    m_arr = cv2.resize(m_arr, (self.target_size, self.target_size), interpolation=cv2.INTER_NEAREST)
                mask_gt = (m_arr > 127).astype(np.float32)
                break

        npz_path = self.paths[idx]
        if npz_path is None or not os.path.exists(npz_path):
            return {
                "patches": torch.zeros((target_len, 3, P, P)),
                "mask": torch.zeros((target_len, 1, P, P)),
                "full_mask": torch.from_numpy(mask_gt).float(),
                "positions": torch.zeros((target_len, 2)),
                "sizes": torch.zeros(target_len),
                "coords": torch.zeros((target_len, 4)),
            }

        with np.load(npz_path) as data:
            img_data = _enforce_len_np(data["img"].astype(np.float32), target_len)
            mask_raw = _enforce_len_np(data["mask"], target_len)
            coords = _enforce_len_np(data["coords"].astype(np.float32), target_len)

        if self.bgr:
            img_data = img_data[:, [2, 1, 0], :, :]

        mask_data = mask_raw.astype(np.float32)
        if mask_data.max() > 1.5:
            mask_data = mask_data / 255.0

        patches_t = torch.from_numpy(img_data).float()
        mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1)
        patches_t = (patches_t / 255.0 - mean) / std

        x1, x2, y1, y2 = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
        seq_sizes = x2 - x1
        seq_pos = np.stack([(x1 + x2) * 0.5, (y1 + y2) * 0.5], axis=-1)

        return {
            "patches": patches_t,
            "mask": torch.from_numpy(mask_data).float(),
            "full_mask": torch.from_numpy(mask_gt).float(),
            "positions": torch.from_numpy(seq_pos).float(),
            "sizes": torch.from_numpy(seq_sizes).float(),
            "coords": torch.from_numpy(coords).float(),
        }


class PixelDataset(Dataset):
    """Full-image dataset for `--method base` baseline comparisons."""

    def __init__(self, image_paths, mask_dir, target_size, is_train=True, bgr=False, brightness_jitter: float = 0.0):
        self.image_paths = image_paths
        self.mask_dir = mask_dir
        self.target_size = target_size
        self.is_train = is_train
        self.bgr = bgr
        self.brightness_jitter = float(brightness_jitter)

    def __len__(self):
        return len(self.image_paths)

    def _find_mask_path(self, basename_no_ext):
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            cand = os.path.join(self.mask_dir, basename_no_ext + ext)
            if os.path.exists(cand):
                return cand
        return None

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        msk_path = self._find_mask_path(stem)

        pil_img = Image.open(img_path).convert("RGB")
        if self.bgr:
            pil_img = Image.fromarray(np.array(pil_img)[..., ::-1])
        pil_mask = Image.open(msk_path).convert("L") if msk_path else Image.new("L", pil_img.size, color=0)

        pil_img = pil_img.resize((self.target_size, self.target_size), Image.BICUBIC)
        pil_mask = pil_mask.resize((self.target_size, self.target_size), Image.NEAREST)

        if self.is_train:
            if random.random() > 0.5:
                pil_img = TF.hflip(pil_img)
                pil_mask = TF.hflip(pil_mask)
            if random.random() > 0.5:
                pil_img = TF.vflip(pil_img)
                pil_mask = TF.vflip(pil_mask)
            if self.brightness_jitter > 0.0:
                factor = 1.0 + random.uniform(-self.brightness_jitter, self.brightness_jitter)
                pil_img = TF.adjust_brightness(pil_img, factor)

        img_np = np.array(pil_img)
        mask_gt = (np.array(pil_mask) > 127).astype(np.float32)
        return {
            "full_image": torch.from_numpy(img_np.transpose(2, 0, 1).copy()).float() / 255.0,
            "full_mask": torch.from_numpy(mask_gt).float(),
        }


OnlineSHFDataset = OnlineSHFDatasetExp
PreprocessedSHFDataset = PreprocessedSHFDatasetExp


def prepare_batch_on_device(batch: dict, device: torch.device, patch_size: int) -> dict:
    """Move tensors to device and run batched GPU patch/mask extraction if needed."""
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v

    if "full_image_u8" in out:
        full_img = out.pop("full_image_u8").float().div_(255.0)
        full_msk = out.pop("full_mask_u8").float()
        patches, mask_patches = extract_shf_patches_from_image(
            images=full_img,
            coords=out["coords"],
            patch_size=patch_size,
            imagenet_norm=True,
            masks=full_msk.unsqueeze(1),
        )
        out["patches"] = patches
        out["mask"] = mask_patches
        out["full_mask"] = full_msk
        out["full_image"] = full_img

    return out


# ---------------------------------------------------------------------------
# Wrappers, Loss, Metrics, Vectorized Reconstruction
# ---------------------------------------------------------------------------

class BaseModelWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch_dict):
        out = self.model(batch_dict["full_image"])
        return {"logits": out, "pixel_space": True}


class BaseSwinWrapper(nn.Module):
    def __init__(self, swin_net):
        super().__init__()
        self.model = swin_net

    def forward(self, batch_dict):
        out = self.model({"image": batch_dict["full_image"]})
        return {"logits": out, "pixel_space": True}


class AreaWeightedDiceBCELoss(nn.Module):
    """
    Dice + BCE loss supporting:
      - `token_valid_mask` [B, N]: excludes zero-padded tokens.
      - `coords` [B, N, 4]: when `area_weighted=True`, weights each leaf by its
        spatial pixel area (normalized by batch mean valid leaf area) so training
        aligns with full-image pixel IoU / Dice.
    """

    def __init__(self, smooth: float = 1e-5, area_weighted: bool = True) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth
        self.area_weighted = area_weighted

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        token_valid_mask: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_valid_mask is None:
            sig = torch.sigmoid(inputs.float())
            inter = (sig * targets.float()).sum()
            dice = 1.0 - (2.0 * inter + self.smooth) / (sig.sum() + targets.float().sum() + self.smooth)
            return self.bce(inputs.float(), targets.float()) + dice

        valid = token_valid_mask.to(dtype=torch.float32)  # [B, N]
        if self.area_weighted and coords is not None:
            w = (coords[..., 1] - coords[..., 0]).clamp_min(0.0)
            h = (coords[..., 3] - coords[..., 2]).clamp_min(0.0)
            areas = (w * h) * valid
            mean_area = areas.sum() / valid.sum().clamp_min(1.0)
            weights = (areas / mean_area.clamp_min(1.0)) * valid
        else:
            weights = valid

        weights_4d = weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # [B, N, 1, 1, 1]
        pix_per_patch = float(inputs.shape[-2] * inputs.shape[-1])
        weight_sum = (weights.sum() * pix_per_patch).clamp_min(1.0)

        bce = F.binary_cross_entropy_with_logits(inputs.float(), targets.float(), reduction="none")
        bce = (bce * weights_4d).sum() / weight_sum

        sig = torch.sigmoid(inputs.float()) * weights_4d
        tgt = targets.float() * weights_4d
        inter = (sig * tgt).sum()
        dice = 1.0 - (2.0 * inter + self.smooth) / (sig.sum() + tgt.sum() + self.smooth)
        return bce + dice


DiceBCELoss = AreaWeightedDiceBCELoss
GDTModelWrapper = GDTModelWrapperExp


def compute_metrics(probs: torch.Tensor, masks: torch.Tensor, thresholds=None):
    if thresholds is None:
        thresholds = [round(t, 1) for t in np.linspace(0.1, 0.9, 9)]
    out = {}
    flat_g = masks.reshape(-1)
    g_sum = flat_g.sum().item()
    for t in thresholds:
        flat_p = (probs > t).float().reshape(-1)
        inter = (flat_p * flat_g).sum().item()
        p_sum = flat_p.sum().item()
        union = p_sum + g_sum - inter
        out[t] = {
            "iou": inter / (union + 1e-6),
            "dice": (2.0 * inter + 1e-6) / (p_sum + g_sum + 1e-6),
        }
    return out


def reconstruct_batch_preds(probs: torch.Tensor, coords: torch.Tensor, target_size: int) -> torch.Tensor:
    """
    Vectorized batch reconstruction grouping patches by unique (w, h) leaf dimensions.
    Reduces O(B*N) F.interpolate kernel launches down to ~6 batched calls per batch.
    """
    B, _, _, P, _ = probs.shape
    device = probs.device
    preds = torch.zeros((B, target_size, target_size), device=device, dtype=probs.dtype)

    coords_l = coords.long()
    widths = coords_l[..., 1] - coords_l[..., 0]
    heights = coords_l[..., 3] - coords_l[..., 2]
    valid = (widths > 0) & (heights > 0)
    if not bool(valid.any()):
        return preds

    b_idx, n_idx = valid.nonzero(as_tuple=True)
    v_coords = coords_l[b_idx, n_idx]      # [K, 4]
    v_probs = probs[b_idx, n_idx, 0]       # [K, P, P]
    v_w = widths[b_idx, n_idx]
    v_h = heights[b_idx, n_idx]

    # Fast path for native P x P leaves
    native = (v_w == P) & (v_h == P)
    if bool(native.any()):
        nb = b_idx[native]
        nc = v_coords[native]
        np_probs = v_probs[native]
        dy, dx = torch.meshgrid(
            torch.arange(P, device=device),
            torch.arange(P, device=device),
            indexing="ij",
        )
        ys = nc[:, 2].view(-1, 1, 1) + dy.view(1, P, P)
        xs = nc[:, 0].view(-1, 1, 1) + dx.view(1, P, P)
        preds[nb.view(-1, 1, 1), ys, xs] = np_probs

    # Group non-native leaf sizes so each distinct (w, h) is resized in one batch call
    non_native = ~native
    if bool(non_native.any()):
        nn_b = b_idx[non_native]
        nn_c = v_coords[non_native]
        nn_p = v_probs[non_native]
        nn_wh = torch.stack([v_w[non_native], v_h[non_native]], dim=-1)
        unique_wh, inv = torch.unique(nn_wh, dim=0, return_inverse=True)

        for g_idx in range(unique_wh.shape[0]):
            w_val = int(unique_wh[g_idx, 0].item())
            h_val = int(unique_wh[g_idx, 1].item())
            sel = inv == g_idx
            gb = nn_b[sel]
            gc_box = nn_c[sel]
            gp = nn_p[sel].unsqueeze(1)  # [M, 1, P, P]
            resized = F.interpolate(gp, size=(h_val, w_val), mode="bilinear", align_corners=False).squeeze(1)
            dy, dx = torch.meshgrid(
                torch.arange(h_val, device=device),
                torch.arange(w_val, device=device),
                indexing="ij",
            )
            ys = gc_box[:, 2].view(-1, 1, 1) + dy.view(1, h_val, w_val)
            xs = gc_box[:, 0].view(-1, 1, 1) + dx.view(1, h_val, w_val)
            preds[gb.view(-1, 1, 1), ys, xs] = resized

    return preds


def is_mask_empty(image_path: str, mask_dir: str) -> bool:
    stem = os.path.splitext(os.path.basename(image_path))[0]
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        cand = os.path.join(mask_dir, stem + ext)
        if os.path.exists(cand):
            try:
                m = cv2.imread(cand, cv2.IMREAD_GRAYSCALE)
                return m is None or int(np.sum(m)) == 0
            except Exception:
                return True
    return True


# ---------------------------------------------------------------------------
# Validation & Evaluation
# ---------------------------------------------------------------------------

def validate(model, loader, device, patch_size=16, threshold=0.5, target_size=1024, accelerator=None, no_print=False):
    accelerator = accelerator or _IdentityAccelerator(cpu=(device.type == "cpu"))
    model.eval()
    iou_sum, dice_sum, batch_count = 0.0, 0.0, 0.0
    with torch.no_grad():
        for raw_batch in tqdm(loader, desc="Validating", disable=(not accelerator.is_local_main_process or no_print)):
            batch = prepare_batch_on_device(raw_batch, device, patch_size)
            with accelerator.autocast() if hasattr(accelerator, "autocast") else nullcontext():
                out = model(batch)
                probs = torch.sigmoid(out["logits"].float())

            full_masks = batch["full_mask"]
            if out.get("pixel_space"):
                preds_full = probs.squeeze(1)
                if preds_full.shape[1:] != full_masks.shape[1:]:
                    preds_full = F.interpolate(
                        preds_full.unsqueeze(1), size=full_masks.shape[1:], mode="bilinear", align_corners=False
                    ).squeeze(1)
            else:
                preds_full = reconstruct_batch_preds(probs, out.get("coords", batch["coords"]), target_size)

            m = compute_metrics(preds_full, full_masks, thresholds=[threshold])
            iou_sum += m[threshold]["iou"]
            dice_sum += m[threshold]["dice"]
            batch_count += 1.0

    stats = torch.tensor([iou_sum, dice_sum, batch_count], device=device, dtype=torch.float64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    denom = max(float(stats[2].item()), 1.0)
    return float(stats[0].item() / denom), float(stats[1].item() / denom)


def evaluate(model, loader, device, output_dir, target_size, patch_size=16, accelerator=None, no_print=False):
    accelerator = accelerator or _IdentityAccelerator(cpu=(device.type == "cpu"))
    if accelerator.is_main_process:
        print("\n--- Starting Evaluation ---")
    model.eval()
    thresholds = [round(t, 1) for t in np.linspace(0.1, 0.9, 9)]
    accum = {t: {"iou": [], "dice": []} for t in thresholds}
    vis_data = None
    best_vis_score = -1.0

    with torch.no_grad():
        for raw_batch in tqdm(loader, desc="Evaluating", disable=(not accelerator.is_local_main_process or no_print)):
            batch = prepare_batch_on_device(raw_batch, device, patch_size)
            with accelerator.autocast() if hasattr(accelerator, "autocast") else nullcontext():
                out = model(batch)
                probs = torch.sigmoid(out["logits"].float())

            full_masks = batch["full_mask"]
            if out.get("pixel_space"):
                preds_full = probs.squeeze(1)
                if preds_full.shape[1:] != full_masks.shape[1:]:
                    preds_full = F.interpolate(
                        preds_full.unsqueeze(1), size=full_masks.shape[1:], mode="bilinear", align_corners=False
                    ).squeeze(1)
            else:
                preds_full = reconstruct_batch_preds(probs, out.get("coords", batch["coords"]), target_size)

            preds_full = accelerator.gather_for_metrics(preds_full)
            full_masks_g = accelerator.gather_for_metrics(full_masks)
            if accelerator.is_main_process:
                bm = compute_metrics(preds_full, full_masks_g, thresholds)
                for t, sc in bm.items():
                    accum[t]["iou"].append(sc["iou"])
                    accum[t]["dice"].append(sc["dice"])

            if out.get("pixel_space"):
                g_img = accelerator.gather_for_metrics(batch["full_image"])
                if accelerator.is_main_process:
                    for b_idx in range(g_img.shape[0]):
                        sc = float(full_masks_g[b_idx].sum().item())
                        if sc > best_vis_score:
                            best_vis_score = sc
                            vis_data = (g_img.cpu(), None, preds_full.cpu(), None, b_idx, full_masks_g.cpu())
            else:
                g_patches = accelerator.gather_for_metrics(batch["patches"])
                g_probs = accelerator.gather_for_metrics(probs)
                g_coords = accelerator.gather_for_metrics(out.get("coords", batch["coords"]))
                if accelerator.is_main_process:
                    mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=g_patches.device).view(1, 1, 3, 1, 1)
                    std = torch.tensor(IMAGENET_DEFAULT_STD, device=g_patches.device).view(1, 1, 3, 1, 1)
                    g_vis = (g_patches * std + mean).clamp(0.0, 1.0)
                    for b_idx in range(g_patches.shape[0]):
                        sc = float(full_masks_g[b_idx].sum().item())
                        if sc > best_vis_score:
                            best_vis_score = sc
                            vis_data = (g_vis.cpu(), None, g_probs.cpu(), g_coords.cpu(), b_idx, full_masks_g.cpu())

    if not accelerator.is_main_process:
        return None
    final_results = {
        t: {"iou": float(np.mean(v["iou"])) if v["iou"] else 0.0, "dice": float(np.mean(v["dice"])) if v["dice"] else 0.0}
        for t, v in accum.items()
    }
    print("\nEvaluation Results:")
    print(f"  {'Threshold':>10}  {'IoU':>8}  {'Dice':>8}")
    for t in sorted(final_results.keys()):
        r = final_results[t]
        print(f"  {t:>10.1f}  {r['iou']:>8.4f}  {r['dice']:>8.4f}")

    if vis_data is not None:
        p_img, _, p_pred, p_coords, idx, p_full_mask = vis_data
        S = target_size
        full_mask = p_full_mask[idx].numpy()
        if p_coords is None:
            canvas_img = p_img[idx].permute(1, 2, 0).numpy()
            canvas_pred = (p_pred[idx].numpy() > 0.5).astype(np.float32)
        else:
            img_patches = p_img[idx].numpy()
            pred_patches = p_pred[idx].numpy()
            coords = p_coords[idx].numpy()
            canvas_img = np.zeros((S, S, 3), dtype=np.float32)
            canvas_pred = np.zeros((S, S), dtype=np.float32)
            for j in range(len(img_patches)):
                x1, x2, y1, y2 = coords[j].astype(int)
                if x2 <= x1 or y2 <= y1:
                    continue
                sz = (x2 - x1, y2 - y1)
                canvas_img[y1:y2, x1:x2] = cv2.resize(img_patches[j].transpose(1, 2, 0), sz, interpolation=cv2.INTER_NEAREST)
                canvas_pred[y1:y2, x1:x2] = cv2.resize((pred_patches[j, 0] > 0.5).astype(np.float32), sz, interpolation=cv2.INTER_NEAREST)

        canvas_error = np.zeros((S, S, 3), dtype=np.float32)
        g_bin = full_mask > 0.5
        p_bin = canvas_pred > 0.5
        canvas_error[g_bin & p_bin] = [1, 1, 1]
        canvas_error[~g_bin & p_bin] = [1, 0, 0]
        canvas_error[g_bin & ~p_bin] = [1, 0.65, 0]

        plt.figure(figsize=(20, 5))
        plt.subplot(141); plt.imshow(canvas_img); plt.title("Reconstructed Input"); plt.axis("off")
        plt.subplot(142); plt.imshow(full_mask, cmap="gray"); plt.title("GT"); plt.axis("off")
        plt.subplot(143); plt.imshow(canvas_pred, cmap="gray"); plt.title("Prediction"); plt.axis("off")
        plt.subplot(144); plt.imshow(canvas_error); plt.title("Error (FP:Red FN:Orange)"); plt.axis("off")
        plt.tight_layout()
        vis_path = os.path.join(output_dir, "vis_reconstruct.png")
        plt.savefig(vis_path, bbox_inches="tight", pad_inches=0.25)
        print(f"Visualization saved to {vis_path}")
        plt.close()

    return final_results


def _build_base_swin_segnet(is_v2: bool, target_size: int, patch_size: int, num_classes: int = 1):
    out_ch = num_classes if num_classes > 1 else 1
    if SWIN_ROOT is None:
        raise RuntimeError(
            "Swin-Transformer repo not found. Place Swin-Transformer inside or adjacent to the project root."
        )
    if SWIN_ROOT in sys.path:
        sys.path.remove(SWIN_ROOT)
    sys.path.insert(0, SWIN_ROOT)
    importlib.invalidate_caches()
    for k in list(sys.modules.keys()):
        if k == "models" or k.startswith("models."):
            sys.modules.pop(k, None)
    mod = importlib.import_module("models.swin_transformer_v2" if is_v2 else "models.swin_transformer")
    SwinCls = mod.SwinTransformerV2 if is_v2 else mod.SwinTransformer

    embed_dim, depths, num_heads, fpn_ch = 96, (2, 2, 6, 2), (3, 6, 12, 24), 128
    dims = [embed_dim * (2 ** i) for i in range(len(depths))]
    feat_grid = target_size // patch_size
    min_grid = feat_grid // (2 ** (len(depths) - 1))
    window_size = max(w for w in range(1, 9) if min_grid % w == 0)
    stride = patch_size * (2 ** (len(depths) - 1)) * window_size
    swin_size = int(math.ceil(target_size / stride) * stride)

    class _BaseSwinSegNet(nn.Module):
        def __init__(self):
            super().__init__()
            v2_kw = {"pretrained_window_sizes": [0, 0, 0, 0]} if is_v2 else {}
            self.backbone = SwinCls(
                img_size=swin_size,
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
                use_checkpoint=False,
                **v2_kw,
            )
            self.laterals = nn.ModuleList([nn.Conv2d(d, fpn_ch, 1) for d in dims])
            self.td_convs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(fpn_ch, fpn_ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(fpn_ch),
                    nn.ReLU(inplace=True),
                )
                for _ in range(len(depths) - 1)
            ])
            self.head = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(fpn_ch, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(64, out_ch, 1),
            )

        def forward(self, batch_dict):
            x = batch_dict["image"]
            B, _, H, W = x.shape
            if H != swin_size or W != swin_size:
                x = F.pad(x, (0, swin_size - W, 0, swin_size - H))
            feat_h = feat_w = swin_size // patch_size
            x = self.backbone.pos_drop(self.backbone.patch_embed(x))
            feats = []
            for i, layer in enumerate(self.backbone.layers):
                for blk in layer.blocks:
                    x = blk(x)
                feats.append(x.permute(0, 2, 1).reshape(B, int(embed_dim * (2 ** i)), feat_h // (2 ** i), feat_w // (2 ** i)))
                if layer.downsample is not None:
                    x = layer.downsample(x)
            p = self.laterals[-1](feats[-1])
            for i in range(len(feats) - 2, -1, -1):
                lat = self.laterals[i](feats[i])
                p = self.td_convs[i](lat + F.interpolate(p, size=lat.shape[2:], mode="bilinear", align_corners=False))
            out = self.head(p)
            if out.shape[2:] != (H, W):
                out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
            return out

    return _BaseSwinSegNet()


# ---------------------------------------------------------------------------
# Training Session
# ---------------------------------------------------------------------------

def save_metrics(args, monitor, epoch, val_iou=0.0, val_dice=0.0, out_dir="./logs"):
    stats = monitor.get_stats()
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    file_path = out_dir_p / f"{args.method}_{args.coverage}_comparison_metrics.txt"
    file_exists = file_path.exists()
    with open(file_path, "a") as f:
        if not file_exists:
            f.write("Epoch\tValIoU\tValDice\tEnergy(J)\tTime(s)\tkWh\n")
        f.write(
            f"{epoch + 1}\t{val_iou:.4f}\t{val_dice:.4f}\t"
            f"{stats['joules']:.2f}\t{stats['seconds']:.1f}\t{stats['kwh']:.6f}\n"
        )
    return file_path


def run_training_session(args, fixed_length: int, seed: int, output_dir: str, device: torch.device, baseline_times=None):
    accelerator = create_accelerator(args)
    device = accelerator.device
    os.makedirs(output_dir, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    patch_size = args.patch_size
    target_size = args.target_size
    model_choice = args.model.lower()

    if accelerator.is_main_process:
        print("\n" + "=" * 80)
        print(f" [SHF-Exp] Model={model_choice} | Method={args.method} | Length={fixed_length} | Scale={args.backbone_scale} | Seed={seed}")
        print(f" Output Dir: {output_dir}")
        print("=" * 80)

    args.image_dir = os.path.abspath(args.image_dir)
    args.mask_dir = os.path.abspath(args.mask_dir)
    if args.preprocessed_dir:
        args.preprocessed_dir = os.path.abspath(args.preprocessed_dir)

    if not os.path.exists(args.mask_dir):
        print(f"\n[!] ERROR: Mask directory not found: {args.mask_dir}")
        sys.exit(1)
    has_masks = any(
        os.path.isfile(os.path.join(args.mask_dir, f))
        for f in os.listdir(args.mask_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    )
    if not has_masks:
        print(f"\n[!] ERROR: Mask directory exists but contains no recognized image files: {args.mask_dir}")
        sys.exit(1)

    all_image_paths = sorted(
        glob(os.path.join(args.image_dir, "*.png"))
        + glob(os.path.join(args.image_dir, "*.jpg"))
        + glob(os.path.join(args.image_dir, "*.jpeg"))
        + glob(os.path.join(args.image_dir, "*.tif"))
        + glob(os.path.join(args.image_dir, "*.tiff"))
    )
    n_total = len(all_image_paths)
    if n_total == 0:
        if accelerator.is_main_process:
            print("Dataset is empty. Skipping run.")
        return 0.0

    val_split = max(0.0, min(args.val_split, 0.5))
    test_split = max(0.0, min(args.test_split, 0.5))
    if val_split + test_split >= 1.0:
        if accelerator.is_main_process:
            print(f"Invalid split configuration: val_split ({val_split}) + test_split ({test_split}) >= 1.0")
        return 0.0

    n_test = int(math.floor(n_total * test_split)) if test_split > 0 else 0
    n_val = int(math.floor(n_total * val_split)) if val_split > 0 else 0
    n_train = max(0, n_total - n_val - n_test)
    if n_train == 0:
        return 0.0

    indices = list(range(n_total))
    random.Random(seed).shuffle(indices)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:n_train + n_val + n_test]

    if accelerator.is_main_process:
        def _bg_stats(idx_list):
            bg_c = sum(1 for i in idx_list if is_mask_empty(all_image_paths[i], args.mask_dir))
            return bg_c, len(idx_list)

        tr_bg, tr_tot = _bg_stats(train_idx)
        va_bg, va_tot = _bg_stats(val_idx)
        te_bg, te_tot = _bg_stats(test_idx)
        print(" Dataset Stats:")
        print(f"   - Train Split : {tr_bg}/{tr_tot} empty-mask tiles ({(tr_bg / max(1, tr_tot)) * 100:.1f}%)")
        print(f"   - Val Split   : {va_bg}/{va_tot} empty-mask tiles ({(va_bg / max(1, va_tot)) * 100:.1f}%)")
        print(f"   - Test Split  : {te_bg}/{te_tot} empty-mask tiles ({(te_bg / max(1, te_tot)) * 100:.1f}%)")

    is_ap_texture = args.method.startswith("AP-texture-")
    is_base_pixel = (args.method == "base" and model_choice in ("sam", "vit", "swin", "swinv2", "rfdetr"))
    train_indices_expanded = repeat_items(train_idx, args.train_repeat_factor)

    if is_ap_texture:
        method_short = args.method.replace("AP-texture-", "")
        preproc_dir = (
            args.preprocessed_dir
            if glob(os.path.join(args.preprocessed_dir, "*.npz"))
            else os.path.join(args.preprocessed_dir, f"{method_short}_cov{args.coverage}")
        )
        existing = [
            p for p in all_image_paths
            if os.path.exists(os.path.join(preproc_dir, os.path.splitext(os.path.basename(p))[0] + ".npz"))
        ]
        all_image_paths = existing
        n_total = len(all_image_paths)
        if n_total == 0:
            return 0.0
        indices = list(range(n_total))
        random.Random(seed).shuffle(indices)
        n_test = int(math.floor(n_total * test_split)) if test_split > 0 else 0
        n_val = int(math.floor(n_total * val_split)) if val_split > 0 else 0
        n_train = max(0, n_total - n_val - n_test)
        train_idx, val_idx, test_idx = indices[:n_train], indices[n_train:n_train + n_val], indices[n_train + n_val:n_train + n_val + n_test]
        train_indices_expanded = repeat_items(train_idx, args.train_repeat_factor)

        train_dataset = PreprocessedSHFDatasetExp(preproc_dir, [all_image_paths[i] for i in train_indices_expanded], args.mask_dir, target_size, fixed_length, patch_size, is_train=True, bgr=args.bgr)
        val_dataset = PreprocessedSHFDatasetExp(preproc_dir, [all_image_paths[i] for i in val_idx], args.mask_dir, target_size, fixed_length, patch_size, is_train=False, bgr=args.bgr) if n_val > 0 else None
        test_dataset = PreprocessedSHFDatasetExp(preproc_dir, [all_image_paths[i] for i in test_idx], args.mask_dir, target_size, fixed_length, patch_size, is_train=False, bgr=args.bgr) if n_test > 0 else None
    elif is_base_pixel:
        train_dataset = PixelDataset([all_image_paths[i] for i in train_indices_expanded], args.mask_dir, target_size, is_train=True, bgr=args.bgr, brightness_jitter=args.brightness_jitter)
        val_dataset = PixelDataset([all_image_paths[i] for i in val_idx], args.mask_dir, target_size, is_train=False, bgr=args.bgr) if n_val > 0 else None
        test_dataset = PixelDataset([all_image_paths[i] for i in test_idx], args.mask_dir, target_size, is_train=False, bgr=args.bgr) if n_test > 0 else None
    else:
        ds_kw = dict(
            image_dir=args.image_dir,
            mask_dir=args.mask_dir,
            target_size=target_size,
            fixed_length=fixed_length,
            patch_size=patch_size,
            method=args.method,
            invert=args.inv,
            bgr=args.bgr,
            fixed_threshold=args.texture_threshold,
            extract_on=args.extract_on,
            score_mode=args.score_mode,
            continuous_saliency=args.continuous_saliency,
            brightness_jitter=args.brightness_jitter,
        )
        train_dataset = Subset(OnlineSHFDatasetExp(is_train=True, **ds_kw), train_indices_expanded)
        val_dataset = Subset(OnlineSHFDatasetExp(is_train=False, **ds_kw), val_idx) if n_val > 0 else None
        test_dataset = Subset(OnlineSHFDatasetExp(is_train=False, **ds_kw), test_idx) if n_test > 0 else None

    nw = _auto_num_workers(args.num_workers)
    pw = nw > 0
    wfn = _worker_init_fn if nw > 0 else None
    ctx = ("spawn" if _platform.system() == "Windows" else "forkserver") if nw > 0 else None
    if accelerator.is_main_process:
        print(
            f"DataLoader workers: {nw} (extract_on={args.extract_on}, "
            f"mixed_precision={_resolve_mixed_precision(args.mixed_precision)}, "
            f"attn={get_attention_backend_summary()})"
        )

    dl_kw = dict(
        batch_size=args.batch_size,
        num_workers=nw,
        pin_memory=True,
        persistent_workers=pw,
        worker_init_fn=wfn,
        multiprocessing_context=ctx,
    )
    loader = DataLoader(train_dataset, shuffle=True, **dl_kw)
    val_loader = DataLoader(val_dataset, shuffle=False, **dl_kw) if val_dataset is not None else None
    test_loader = DataLoader(test_dataset, shuffle=False, **dl_kw) if test_dataset is not None else None

    if val_loader is not None and test_loader is not None:
        loader, val_loader, test_loader = accelerator.prepare(loader, val_loader, test_loader)
    elif val_loader is not None:
        loader, val_loader = accelerator.prepare(loader, val_loader)
    elif test_loader is not None:
        loader, test_loader = accelerator.prepare(loader, test_loader)
    else:
        loader = accelerator.prepare(loader)

    # ---- Model Construction ----
    scale = args.backbone_scale
    if args.pretrained is not None and model_choice == "sam" and args.backbone_scale == "small":
        scale = "base"
        if accelerator.is_main_process:
            print("[Note] --pretrained set for SAM: upgrading backbone_scale to 'base' (768, 12, 12) to match SAM-B weights.")
    embed_dim, depth, num_heads = resolve_backbone_dims(scale, args.embed_dim, args.depth, args.num_heads)

    if model_choice == "rfdetr":
        model = build_rfdetr_model_exp(args, target_size, patch_size, device, accelerator)
    elif model_choice in ("dino", "dinov3"):
        args.backbone_scale = scale
        model = build_dino_model_exp(args, target_size, patch_size, device, accelerator)
    elif model_choice in ("swin", "swinv2"):
        is_v2 = (model_choice == "swinv2")
        if is_base_pixel:
            model = BaseSwinWrapper(_build_base_swin_segnet(is_v2, target_size, patch_size)).to(device)
        else:
            if SWIN_ROOT is None:
                raise RuntimeError("Swin-Transformer repo not found.")
            model = build_swin_shf_model_exp(SWIN_ROOT, is_v2, target_size, patch_size, fixed_length, num_classes=1).to(device)
            if accelerator.is_main_process:
                print(f"  Non-masking Swin-SHF: compact_grid={model.grid_side}x{model.grid_side}, window_size={model.window_size}")
    elif model_choice == "vit":
        if is_base_pixel:
            base_m = create_sam_b_variant(
                img_size=target_size,
                in_chans=3,
                target_patch_grid_size=target_size // patch_size,
                pretrained=(args.pretrained == "auto"),
                num_classes=1,
            )
            model = BaseModelWrapper(base_m).to(device)
        else:
            enc = SHFVisionTransformerExp(
                img_size=target_size,
                patch_size=patch_size,
                in_channels=3,
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
            )
            model = GDTModelWrapperExp(enc, patch_size=patch_size, img_size=target_size, spatial_decoder=args.spatial_decoder).to(device)
    else:  # sam
        if is_base_pixel:
            base_m = create_sam_b_variant(
                img_size=target_size,
                in_chans=3,
                target_patch_grid_size=target_size // patch_size,
                pretrained=(args.pretrained == "auto"),
                num_classes=1,
            )
            model = BaseModelWrapper(base_m).to(device)
        else:
            enc = SHFSAMEncoderExp(
                img_size=target_size,
                patch_size=patch_size,
                in_chans=3,
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
                window_tokens=args.sam_window_tokens,
            )
            if args.pretrained == "auto" or (args.pretrained is None and embed_dim == 768 and depth == 12):
                sam_cfg = default_cfgs.get("samvit_base_patch16.sa1b")
                if sam_cfg and embed_dim == 768 and depth == 12:
                    try:
                        if accelerator.is_main_process:
                            print("Loading SAM-B encoder weights into SHFSAMEncoderExp...")
                        sd = checkpoint_filter_fn(load_state_dict_from_url(sam_cfg["url"], map_location=device), enc)
                        enc_sd = {k: v for k, v in sd.items() if k in enc.state_dict() and enc.state_dict()[k].shape == v.shape}
                        enc.load_state_dict(enc_sd, strict=False)
                    except Exception as exc:
                        if accelerator.is_main_process:
                            print(f"[Warning][SAM-Exp] Could not download SAM-B weights ({exc}). Continuing from scratch.")
            elif args.pretrained and os.path.exists(args.pretrained):
                if accelerator.is_main_process:
                    print(f"Loading pretrained encoder weights from: {args.pretrained}")
                ckpt = torch.load(args.pretrained, map_location=device)
                sd = ckpt.get("model", ckpt)
                if any(k.startswith("image_encoder.") for k in sd):
                    sd = checkpoint_filter_fn(sd, enc)
                enc_sd = {k: v for k, v in sd.items() if k in enc.state_dict() and enc.state_dict()[k].shape == v.shape}
                enc.load_state_dict(enc_sd, strict=False)
            model = GDTModelWrapperExp(enc, patch_size=patch_size, img_size=target_size, spatial_decoder=args.spatial_decoder).to(device)

    if model_choice == "rfdetr":
        optimizer = build_rfdetr_optimizer_exp(
            accelerator.unwrap_model(model), lr=args.lr, lr_backbone=args.lr / 10.0, weight_decay=args.weight_decay
        )
    elif model_choice in ("dino", "dinov3"):
        optimizer = build_dino_optimizer(
            model, lr=args.lr, weight_decay=args.weight_decay, layer_lr_decay=args.layer_lr_decay
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    model, optimizer = accelerator.prepare(model, optimizer)
    criterion = AreaWeightedDiceBCELoss(area_weighted=args.area_weighted_loss)
    monitor = EnergyMonitor(interval=2.0) if EnergyMonitor and accelerator.is_main_process else None

    def _get_model_state():
        return accelerator.unwrap_model(model).state_dict()

    def _load_model_state(state_dict):
        target_state = accelerator.unwrap_model(model).state_dict()
        if state_dict and next(iter(state_dict)).startswith("module.") and not next(iter(target_state)).startswith("module."):
            state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
        accelerator.unwrap_model(model).load_state_dict(state_dict)

    losses, val_ious, val_dices = [], [], []
    best_val_iou, best_val_dice, best_ckpt_score = -1.0, -1.0, -1.0
    best_train_loss = float("inf")
    epochs_no_imp = 0
    start_epoch = 0
    best_ckpt = os.path.join(output_dir, f"best_model_{model_choice}.pth")
    best_ckpt_alias = os.path.join(output_dir, "best_model.pth")
    stop_reason = None

    if args.resume and os.path.exists(args.resume):
        if accelerator.is_main_process:
            print(f"Resuming from checkpoint: {args.resume}")
        ckpt_data = torch.load(args.resume, map_location=device)
        if isinstance(ckpt_data, dict) and "model_state" in ckpt_data:
            _load_model_state(ckpt_data["model_state"])
            if "optimizer_state" in ckpt_data:
                optimizer.load_state_dict(ckpt_data["optimizer_state"])
            start_epoch = int(ckpt_data.get("epoch", 0)) + 1
            best_val_iou = float(ckpt_data.get("best_val_iou", -1.0))
            best_val_dice = float(ckpt_data.get("best_val_dice", -1.0))
            best_ckpt_score = float(ckpt_data.get("best_ckpt_score", max(best_val_iou, best_val_dice)))
            losses = list(ckpt_data.get("losses", []))
            val_ious = list(ckpt_data.get("val_ious", []))
            val_dices = list(ckpt_data.get("val_dices", []))
            epochs_no_imp = int(ckpt_data.get("epochs_no_imp", 0))
            if accelerator.is_main_process:
                print(
                    f"  Resumed at epoch {start_epoch} | best_val_iou={best_val_iou:.4f} | best_val_dice={best_val_dice:.4f}"
                )
        else:
            _load_model_state(ckpt_data)
            if accelerator.is_main_process:
                print("  Loaded model weights only.")

    if monitor:
        monitor.start()

    epoch_times = []
    epoch_timing_summaries = {k: [] for k in ("tex", "part", "emb", "data", "fwd", "bwd", "total")}
    training_succeeded = False
    last_epoch = start_epoch

    def _save_bundle(path: str, ep: int):
        ckpt_args = dict(vars(args))
        ckpt_args["fixed_length"] = int(fixed_length)
        ckpt_args["embed_dim"] = int(embed_dim)
        ckpt_args["depth"] = int(depth)
        ckpt_args["num_heads"] = int(num_heads)
        ckpt_args["backbone_scale"] = scale
        payload = {
            "model_state": _get_model_state(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": ep,
            "best_val_iou": best_val_iou,
            "best_val_dice": best_val_dice,
            "best_ckpt_score": best_ckpt_score,
            "best_checkpoint_metric": args.best_checkpoint_metric,
            "losses": losses,
            "val_ious": val_ious,
            "val_dices": val_dices,
            "epochs_no_imp": epochs_no_imp,
            "protocol": "shf_exp",
            "args": ckpt_args,
        }
        torch.save(payload, path)

    try:
        for epoch in range(start_epoch, args.epochs):
            last_epoch = epoch
            if monitor:
                monitor.reset()
            model.train()
            ep_loss, count = 0.0, 0
            ep_tex, ep_part, ep_emb = 0.0, 0.0, 0.0
            ep_data, ep_fwd, ep_bwd = 0.0, 0.0, 0.0
            t_ep_start = time.perf_counter()
            t_data_start = time.perf_counter()

            pbar = tqdm(
                loader,
                desc=f"Epoch {epoch + 1}/{args.epochs}",
                disable=(not accelerator.is_local_main_process or args.no_print),
            )
            for raw_batch in pbar:
                ep_data += (time.perf_counter() - t_data_start) * 1000.0
                if "texture_ms" in raw_batch:
                    ep_tex += raw_batch["texture_ms"].float().mean().item()
                    ep_part += raw_batch["partition_ms"].float().mean().item()
                    ep_emb += raw_batch["embed_ms"].float().mean().item()

                batch = prepare_batch_on_device(raw_batch, device, patch_size)
                optimizer.zero_grad(set_to_none=True)

                t_fwd = time.perf_counter()
                with accelerator.accumulate(model):
                    with accelerator.autocast() if hasattr(accelerator, "autocast") else nullcontext():
                        out = model(batch)
                        logits = out["logits"]
                        if out.get("pixel_space"):
                            gt = batch["full_mask"].unsqueeze(1)
                            if gt.shape[2:] != logits.shape[2:]:
                                gt = F.interpolate(gt, size=logits.shape[2:], mode="nearest")
                            loss = criterion(logits, gt)
                        else:
                            loss = criterion(
                                logits,
                                batch["mask"],
                                out.get("token_valid_mask"),
                                out.get("coords", batch.get("coords")),
                            )

                    if args.profile_sync and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ep_fwd += (time.perf_counter() - t_fwd) * 1000.0

                    t_bwd = time.perf_counter()
                    accelerator.backward(loss)
                    optimizer.step()
                    if args.profile_sync and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ep_bwd += (time.perf_counter() - t_bwd) * 1000.0

                ep_loss += float(loss.detach().item())
                count += 1
                pbar.set_postfix(loss=f"{loss.detach().item():.4f}")
                t_data_start = time.perf_counter()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ep_sec = time.perf_counter() - t_ep_start
            epoch_times.append(ep_sec)
            avg = ep_loss / max(1, count)
            losses.append(avg)

            pure_load = max(0.0, ep_data - (ep_tex + ep_part + ep_emb))
            epoch_timing_summaries["tex"].append(ep_tex)
            epoch_timing_summaries["part"].append(ep_part)
            epoch_timing_summaries["emb"].append(ep_emb)
            epoch_timing_summaries["data"].append(pure_load)
            epoch_timing_summaries["fwd"].append(ep_fwd)
            epoch_timing_summaries["bwd"].append(ep_bwd)
            epoch_timing_summaries["total"].append(ep_sec * 1000.0)

            if accelerator.is_main_process:
                print(
                    f"Epoch {epoch + 1} — loss: {avg:.4f} | "
                    f"EpochTime={ep_sec:.2f}s (CPU Tex={ep_tex/1000:.2f}s Part={ep_part/1000:.2f}s Emb={ep_emb/1000:.2f}s)"
                )

            should_stop = False
            val_iou, val_dice = 0.0, 0.0
            if val_loader is not None:
                val_iou, val_dice = validate(
                    model,
                    val_loader,
                    device,
                    patch_size=patch_size,
                    target_size=target_size,
                    accelerator=accelerator,
                    no_print=args.no_print,
                )
                val_ious.append(val_iou)
                val_dices.append(val_dice)
                if accelerator.is_main_process:
                    print(f"  | val IoU: {val_iou:.4f}  val Dice: {val_dice:.4f}")

                if val_iou > best_val_iou:
                    best_val_iou = val_iou
                    epochs_no_imp = 0
                else:
                    epochs_no_imp += 1
                best_val_dice = max(best_val_dice, val_dice)

                metric_val = val_iou if args.best_checkpoint_metric == "iou" else val_dice
                if metric_val > best_ckpt_score:
                    best_ckpt_score = metric_val
                    if args.save_models and accelerator.is_main_process:
                        _save_bundle(best_ckpt, epoch)
                        _save_bundle(best_ckpt_alias, epoch)
                        print(f"  -> New best val {args.best_checkpoint_metric.upper()} {best_ckpt_score:.4f} — saved.")

                if args.target_iou is not None and val_iou >= args.target_iou:
                    stop_reason = f"target IoU {args.target_iou} reached"
                    should_stop = True
                elif args.target_dice is not None and val_dice >= args.target_dice:
                    stop_reason = f"target Dice {args.target_dice} reached"
                    should_stop = True
                elif args.patience is not None and epochs_no_imp >= args.patience:
                    stop_reason = f"patience {args.patience} reached"
                    should_stop = True
            else:
                if avg < best_train_loss:
                    best_train_loss = avg
                    if args.save_models and accelerator.is_main_process:
                        _save_bundle(best_ckpt, epoch)
                        _save_bundle(best_ckpt_alias, epoch)
                        print(f"  -> New best train loss {avg:.4f} — saved.")

            if monitor:
                if accelerator.is_main_process:
                    monitor.print_stats(prefix=f"EP{epoch + 1}")
                    save_metrics(args, monitor, epoch, val_iou=val_iou, val_dice=val_dice, out_dir=output_dir)
                if args.target_compute is not None and monitor.get_stats()["cumulative_joules"] >= args.target_compute:
                    stop_reason = "compute budget reached"
                    should_stop = True

            if accelerator.is_main_process and (epoch + 1) % 5 == 0:
                plt.figure(figsize=(10, 4))
                plt.subplot(1, 2, 1)
                plt.plot(losses, label="Train Loss")
                plt.title(f"Training Loss — {args.method} len={fixed_length}")
                plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
                if val_ious:
                    plt.subplot(1, 2, 2)
                    plt.plot(val_ious, label="Val IoU")
                    plt.plot(val_dices, label="Val Dice")
                    plt.title("Validation Metrics (t=0.5)")
                    plt.xlabel("Epoch"); plt.ylabel("Score"); plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, "loss_curve.png"))
                plt.close()

            if _sync_stop_flag(should_stop, device):
                break
        training_succeeded = True
    finally:
        accelerator.wait_for_everyone()
        if monitor:
            monitor.stop()
        if accelerator.is_main_process and stop_reason:
            print(f"\nEarly stop: {stop_reason}")

        if accelerator.is_main_process and len(epoch_timing_summaries["total"]) > 0:
            mean_total = np.array(epoch_timing_summaries["total"]).mean() / 1000.0
            speedup_str = "1.00x"
            base_key = (model_choice, seed) if (baseline_times and (model_choice, seed) in baseline_times) else seed
            if args.method != "base" and baseline_times and base_key in baseline_times:
                speedup_val = baseline_times[base_key] / mean_total if mean_total > 0 else 0.0
                speedup_str = f"{speedup_val:.2f}x"

            cov_str = f"{float(args.coverage):g}"
            method_combined = f"{args.method}_{cov_str}"
            keys = list(epoch_timing_summaries.keys())

            os.makedirs(args.output_base, exist_ok=True)
            sum_csv = os.path.join(args.output_base, "training_time_summary.csv")
            sum_exists = os.path.exists(sum_csv)
            with open(sum_csv, "a") as f:
                if not sum_exists:
                    hdr_cols = ["Model", "Method", "Seed", "Speedup"]
                    for k in keys:
                        hdr_cols.extend([f"{k.upper()}_Mean(s)", f"{k.upper()}_Std(s)", f"{k.upper()}_Total(s)"])
                    f.write(",".join(hdr_cols) + "\n")
                row_cols = [f"{model_choice}", f"{method_combined}", f"{seed}", f"{speedup_str}"]
                for k in keys:
                    arr = np.array(epoch_timing_summaries[k]) / 1000.0
                    row_cols.extend([f"{arr.mean():.4f}", f"{arr.std():.4f}", f"{arr.sum():.4f}"])
                f.write(",".join(row_cols) + "\n")

            os.makedirs(output_dir, exist_ok=True)
            raw_csv = os.path.join(output_dir, "training_time_raw.csv")
            with open(raw_csv, "w") as f:
                f.write("Epoch," + ",".join([k.upper() for k in keys]) + "\n")
                for e in range(len(epoch_timing_summaries["total"])):
                    row = [f"{e + 1}"] + [f"{epoch_timing_summaries[k][e] / 1000.0:.4f}" for k in keys]
                    f.write(",".join(row) + "\n")

        if args.save_models and accelerator.is_main_process:
            _save_bundle(os.path.join(output_dir, "final_model.pth"), last_epoch)

        eval_loader = test_loader if test_loader is not None else (val_loader if val_loader is not None else loader)
        if training_succeeded and eval_loader is not None and args.run_eval:
            if os.path.exists(best_ckpt):
                best_data = torch.load(best_ckpt, map_location=device)
                best_state = best_data["model_state"] if isinstance(best_data, dict) and "model_state" in best_data else best_data
                _load_model_state(best_state)
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    print(f"Loaded best checkpoint for final evaluation: {best_ckpt}")
            evaluate(
                model,
                eval_loader,
                device,
                output_dir,
                target_size,
                patch_size=patch_size,
                accelerator=accelerator,
                no_print=args.no_print,
            )

        mean_sec = float(np.mean(epoch_times)) if epoch_times else 0.0
        del model, optimizer, loader, val_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return mean_sec


def main():
    parser = argparse.ArgumentParser(description="Optimized Texture-SHF (shf_exp) training pipeline.")
    parser.add_argument(
        "--method",
        choices=[
            "intensity",
            "uniform",
            "canny",
            "bth",
            "wavelet",
            "localvar",
            "psd",
            "base",
            "AP-texture-localvar",
            "AP-texture-bth",
            "AP-texture-wavelet",
        ],
        default="bth",
    )
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--inv", dest="inv", action="store_true", default=None)
    parser.add_argument("--no-inv", dest="inv", action="store_false")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--mask-dir", required=True)
    parser.add_argument("--preprocessed-dir", default="")
    parser.add_argument("--bgr", action="store_true")
    parser.add_argument("--coverage", type=float, default=0.30)
    parser.add_argument("--target-size", type=int, default=1024)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--texture-threshold", type=int, default=None)

    # Texture-SHF shf_exp protocol flags
    parser.add_argument("--backbone-scale", choices=["light", "small", "base"], default="base")
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--sam-window-tokens", type=int, default=196)
    parser.add_argument("--extract-on", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--score-mode", choices=["density", "count"], default="density")
    parser.add_argument("--no-continuous-saliency", dest="continuous_saliency", action="store_false", default=True)
    parser.add_argument("--no-spatial-decoder", dest="spatial_decoder", action="store_false", default=True)
    parser.add_argument("--no-area-weighted-loss", dest="area_weighted_loss", action="store_false", default=True)
    parser.add_argument("--profile-sync", action="store_true", default=False)
    parser.add_argument("--no-eval", dest="run_eval", action="store_false", default=True)
    parser.add_argument("--neck-type", choices=["scatter", "cross_attn"], default="scatter")
    parser.add_argument("--grid-size", type=int, default=64)

    # Training & splits
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--brightness-jitter", type=float, default=0.0)
    parser.add_argument("--train-repeat-factor", type=int, default=1)
    parser.add_argument("--output-base", default="output_comparison")
    parser.add_argument("--pretrained", nargs="?", const="auto", default=None)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--coverages", type=float, nargs="+", default=None)
    parser.add_argument("--fixed-lengths", type=int, nargs="+", default=None)
    parser.add_argument("--full-run", action="store_true")

    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument("--target-iou", type=float, default=None)
    target_group.add_argument("--target-dice", type=float, default=None)
    target_group.add_argument("--target-compute", type=float, default=None, help="Stop once cumulative energy reaches this many kJ.")

    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--best-checkpoint-metric", choices=["iou", "dice"], default="iou")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--mixed-precision", choices=["auto", "no", "fp16", "bf16"], default="auto")
    parser.add_argument("--grad-accumulation-steps", type=int, default=1)
    parser.add_argument("--model", choices=["sam", "vit", "swin", "swinv2", "dinov3", "rfdetr"], default="sam")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--layer-lr-decay", type=float, default=0.9)
    parser.add_argument("--no-print", action="store_true")
    parser.add_argument("--save-models", dest="save_models", action="store_true", default=True)
    parser.add_argument("--no-save-models", dest="save_models", action="store_false")
    args = parser.parse_args()

    if args.target_iou is not None and args.target_iou > 1.0:
        args.target_iou /= 100.0
    if args.target_dice is not None and args.target_dice > 1.0:
        args.target_dice /= 100.0
    if args.target_compute is not None:
        args.target_compute *= 1000.0

    device = (
        torch.device("cpu")
        if args.gpu.lower() == "cpu"
        else torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    )
    if args.no_print:
        sys.stdout = open(os.devnull, "w")

    all_methods = ["base", "canny", "bth", "wavelet", "localvar"]
    all_models = ["sam", "vit", "swin", "swinv2", "dinov3", "rfdetr"]
    methods_to_test = (
        (all_methods if "all" in [m.lower() for m in args.methods] else [m.lower() for m in args.methods])
        if args.methods
        else (["base", "canny", "bth", "wavelet"] if args.full_run else [args.method.lower()])
    )
    models_to_test = (
        (all_models if "all" in [m.lower() for m in args.models] else [m.lower() for m in args.models])
        if args.models
        else [args.model.lower()]
    )
    seeds = args.seeds or ([2, 10, 40] if args.full_run else [args.seed])
    coverages = args.coverages or [args.coverage]

    baseline_times = {}
    for m_name in models_to_test:
        for sd in seeds:
            for meth in methods_to_test:
                covs = [1.0] if meth == "base" else coverages
                for cov in covs:
                    args.model = m_name
                    args.method = meth
                    args.coverage = cov
                    if meth == "base":
                        fl = (args.target_size // args.patch_size) ** 2
                    elif args.fixed_lengths:
                        fl = snap_fixed_length(args.fixed_lengths[0], min_length=16)
                    else:
                        raw_len = int((args.target_size * args.target_size * cov) // (args.patch_size ** 2))
                        fl = snap_fixed_length(raw_len, min_length=16)

                    tag = f"{m_name}_{meth}_seed{sd}" if meth == "base" else f"{m_name}_{meth}_cov{cov}_seed{sd}"
                    out_dir = os.path.join(args.output_base, tag)
                    try:
                        mean_time = run_training_session(args, fl, sd, out_dir, device, baseline_times=baseline_times)
                        if meth == "base" and mean_time > 0:
                            baseline_times[(m_name, sd)] = mean_time
                            baseline_times[sd] = mean_time
                    except KeyboardInterrupt:
                        return
                    except Exception as e:
                        print(f"[ERROR] {tag}: {e}")
                        traceback.print_exc()


if __name__ == "__main__":
    main()
