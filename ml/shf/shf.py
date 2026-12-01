"""
SHF (Symmetrical Hierarchical Forest) QuadTree & Patch Extraction (shf_exp protocol).

Key features:
  1. O(N log N) heapq-based FixedQuadTree construction over a float64 summed-area table.
  2. Morton (Z-order) leaf ordering so 1D token sequences preserve 2D spatial locality
     for windowed SAM and Morton-packed Swin without pixel-space masking.
  3. Continuous or area-balanced splitting scores + configurable min_leaf_size.
  4. Anti-aliased cv2.INTER_AREA downsampling when serializing large leaves on CPU.
  5. Coords-only mode + batched GPU patch/mask extraction via torchvision.ops.roi_align
     (with F.grid_sample fallback).
  6. Exact (N - 1) % 3 == 0 fixed_length snapping so no QuadTree leaf is truncated.
"""
from __future__ import annotations

import heapq
import random
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

try:
    import pywt
except ImportError:
    pywt = None

try:
    from torchvision.ops import roi_align as _tv_roi_align
except ImportError:
    _tv_roi_align = None


SHF_TEXTURE_METHODS = ("intensity", "uniform", "canny", "bth", "wavelet", "localvar", "psd")
ALL_SHF_METHODS = ("base",) + SHF_TEXTURE_METHODS


def snap_fixed_length(raw_length: int, min_length: int = 16) -> int:
    """Snap a target token count to the nearest valid QuadTree leaf count (1 + 3k)."""
    n = max(4, int(raw_length), int(min_length))
    rem = (n - 1) % 3
    if rem != 0:
        n += (3 - rem)
    return n


def _morton_code_2d(ix: int, iy: int) -> int:
    """Interleave bits of 16-bit integers (ix, iy) into a 32-bit Morton Z-order key."""
    x = ix & 0xFFFF
    y = iy & 0xFFFF
    x = (x | (x << 8)) & 0x00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F
    x = (x | (x << 2)) & 0x33333333
    x = (x | (x << 1)) & 0x55555555
    y = (y | (y << 8)) & 0x00FF00FF
    y = (y | (y << 4)) & 0x0F0F0F0F
    y = (y | (y << 2)) & 0x33333333
    y = (y | (y << 1)) & 0x55555555
    return (y << 1) | x


class Rect:
    """Axis-aligned integer bounding rectangle [x1, x2) x [y1, y2)."""

    __slots__ = ("x1", "x2", "y1", "y2")

    def __init__(self, x1: int, x2: int, y1: int, y2: int) -> None:
        self.x1 = int(x1)
        self.x2 = int(x2)
        self.y1 = int(y1)
        self.y2 = int(y2)
        assert self.x1 <= self.x2, "x1 > x2, wrong coordinate."
        assert self.y1 <= self.y2, "y1 > y2, wrong coordinate."

    def get_area(self, img: np.ndarray) -> np.ndarray:
        return img[self.y1:self.y2, self.x1:self.x2]

    def get_coord(self) -> Tuple[int, int, int, int]:
        return self.x1, self.x2, self.y1, self.y2

    def get_size(self) -> Tuple[int, int]:
        return self.x2 - self.x1, self.y2 - self.y1

    def get_center(self) -> Tuple[float, float]:
        return (self.x2 + self.x1) * 0.5, (self.y2 + self.y1) * 0.5


class FixedQuadTree:
    """
    O(N log N) heap-based QuadTree producing Morton-ordered adaptive leaves.

    score_mode:
      - 'count'   : raw saliency sum in region (compatible with legacy behavior).
      - 'density' : raw_sum / (area ** area_alpha), preventing huge sparse regions
                    from starving small dense edge clusters.
    """

    def __init__(
        self,
        domain: np.ndarray,
        fixed_length: int = 128,
        min_leaf_size: int = 8,
        score_mode: str = "density",
        area_alpha: float = 0.25,
    ) -> None:
        self.domain = domain
        self.fixed_length = int(fixed_length)
        self.min_leaf_size = max(2, int(min_leaf_size))
        self.score_mode = score_mode
        self.area_alpha = float(area_alpha)
        self.nodes = []
        self._build_tree()

    def _build_tree(self) -> None:
        h, w = self.domain.shape[:2]
        assert h > 0 and w > 0, "Wrong img size."

        # Summed-area table (float64 handles both binary {0,255} and continuous [0,255] maps)
        integral = cv2.integral(self.domain, sdepth=cv2.CV_64F)
        score_mode = self.score_mode
        area_alpha = self.area_alpha
        min_sz = self.min_leaf_size

        def _region_score(x1: int, x2: int, y1: int, y2: int) -> float:
            rw = x2 - x1
            rh = y2 - y1
            if rw <= 0 or rh <= 0:
                return 0.0
            s = float(
                integral[y2, x2]
                - integral[y1, x2]
                - integral[y2, x1]
                + integral[y1, x1]
            ) / 255.0
            if s <= 0.0:
                return 0.0
            if score_mode == "density" and area_alpha > 0.0:
                return s / ((rw * rh) ** area_alpha)
            return s

        # Store leaf geometry as tuples for minimal Python overhead; convert to Rect at end.
        # Heap entries: (-split_priority, node_id, x1, x2, y1, y2, score)
        # Nodes that cannot be split (size < 2*min_sz) go directly to final_leaves.
        final_leaves = []
        heap = []
        next_id = 0

        root_score = _region_score(0, w, 0, h)
        if w >= 2 * min_sz and h >= 2 * min_sz and root_score > 0.0:
            heapq.heappush(heap, (-root_score, next_id, 0, w, 0, h, root_score))
            next_id += 1
        else:
            final_leaves.append((0, w, 0, h, root_score))

        # Total leaf count = len(final_leaves) + len(heap)
        while heap and (len(final_leaves) + len(heap)) < self.fixed_length:
            _, _, x1, x2, y1, y2, score = heapq.heappop(heap)
            if score <= 0.0:
                final_leaves.append((x1, x2, y1, y2, score))
                break

            width = x2 - x1
            height = y2 - y1
            if width < 2 * min_sz or height < 2 * min_sz:
                final_leaves.append((x1, x2, y1, y2, score))
                continue

            cx = x1 + width // 2
            cy = y1 + height // 2

            for c_x1, c_x2, c_y1, c_y2 in (
                (x1, cx, y1, cy),
                (cx, x2, y1, cy),
                (x1, cx, cy, y2),
                (cx, x2, cy, y2),
            ):
                cs = _region_score(c_x1, c_x2, c_y1, c_y2)
                cw = c_x2 - c_x1
                ch = c_y2 - c_y1
                if cw >= 2 * min_sz and ch >= 2 * min_sz and cs > 0.0:
                    heapq.heappush(heap, (-cs, next_id, c_x1, c_x2, c_y1, c_y2, cs))
                    next_id += 1
                else:
                    final_leaves.append((c_x1, c_x2, c_y1, c_y2, cs))

        # Drain remaining unsplit nodes in heap into final_leaves
        for _, _, x1, x2, y1, y2, score in heap:
            final_leaves.append((x1, x2, y1, y2, score))

        # Sort leaves along 2D Morton Z-order curve using normalized centers
        scale_x = 65535.0 / max(w, 1)
        scale_y = 65535.0 / max(h, 1)
        final_leaves.sort(
            key=lambda item: _morton_code_2d(
                int(((item[0] + item[1]) * 0.5) * scale_x),
                int(((item[2] + item[3]) * 0.5) * scale_y),
            )
        )

        self.nodes = [[Rect(x1, x2, y1, y2), score] for (x1, x2, y1, y2, score) in final_leaves]

    def get_geometry(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return padded (coords [L,4], sizes [L], positions [L,2]) arrays."""
        L = self.fixed_length
        n = min(len(self.nodes), L)
        coords = np.zeros((L, 4), dtype=np.float32)
        sizes = np.zeros((L,), dtype=np.float32)
        positions = np.zeros((L, 2), dtype=np.float32)

        for i in range(n):
            bbox = self.nodes[i][0]
            x1, x2, y1, y2 = bbox.x1, bbox.x2, bbox.y1, bbox.y2
            coords[i] = (x1, x2, y1, y2)
            sizes[i] = float(x2 - x1)
            positions[i] = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

        return coords, sizes, positions

    def serialize(
        self,
        img: np.ndarray,
        patch_size: int,
        num_channels: int,
        interpolation: Optional[int] = None,
    ):
        """CPU fallback serialization using INTER_AREA when downsampling."""
        seq_patch = []
        seq_size = []
        seq_pos = []

        n = min(len(self.nodes), self.fixed_length)
        for i in range(n):
            bbox = self.nodes[i][0]
            patch = bbox.get_area(img)
            w, h = bbox.get_size()
            if patch.shape[0] > 0 and patch.shape[1] > 0:
                if interpolation is not None:
                    interp = interpolation
                elif w > patch_size or h > patch_size:
                    interp = cv2.INTER_AREA
                else:
                    interp = cv2.INTER_LINEAR
                resized = cv2.resize(patch, (patch_size, patch_size), interpolation=interp)
            else:
                shape = (patch_size, patch_size, num_channels) if img.ndim == 3 else (patch_size, patch_size)
                resized = np.zeros(shape, dtype=img.dtype)
            seq_patch.append(resized)
            seq_size.append(w)
            seq_pos.append(bbox.get_center())

        pad_needed = self.fixed_length - len(seq_patch)
        if pad_needed > 0:
            shape = (patch_size, patch_size, num_channels) if img.ndim == 3 else (patch_size, patch_size)
            pad_patch = np.zeros(shape, dtype=img.dtype)
            seq_patch.extend([pad_patch] * pad_needed)
            seq_size.extend([0] * pad_needed)
            seq_pos.extend([(0.0, 0.0)] * pad_needed)

        return seq_patch, seq_size, seq_pos


class ImagePatchify:
    """
    Texture-guided QuadTree builder (shf_exp protocol).

    Supports:
      - continuous_saliency=True: retains continuous edge/texture magnitude [0, 255]
        instead of hard-thresholding to binary, preventing premature tree termination.
      - return_patches=False: returns only QuadTree geometry (coords, sizes, positions)
        so patches can be extracted in one batched GPU roi_align call.
    """

    def __init__(
        self,
        fixed_length: int = 196,
        patch_size: int = 16,
        num_channels: int = 3,
        is_train: bool = True,
        method: str = "canny",
        invert: Optional[bool] = None,
        fixed_threshold: Optional[int] = None,
        min_leaf_size: Optional[int] = None,
        score_mode: str = "density",
        continuous_saliency: bool = True,
        blur_ksize: int = 3,
    ) -> None:
        self.fixed_length = int(fixed_length)
        self.patch_size = int(patch_size)
        self.num_channels = int(num_channels)
        self.is_train = is_train
        self.method = method
        self.invert = invert
        self.fixed_threshold = fixed_threshold
        self.min_leaf_size = min_leaf_size if min_leaf_size is not None else max(4, patch_size // 2)
        self.score_mode = score_mode
        self.continuous_saliency = continuous_saliency
        k = max(1, int(blur_ksize))
        self.blur_ksize = k if (k % 2 == 1) else (k + 1)

        self.cannys = list(range(50, 151, 10))
        self.bth_thresholds = list(range(15, 86, 10))
        self.localvar_thresholds = list(range(20, 61, 10))
        self.psd_thresholds = list(range(30, 51, 5))
        self.wavelet_thresholds = list(range(5, 21, 5))

        # Precompute reusable BTH structuring element
        self._bth_se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))

    def compute_saliency(self, img_np: np.ndarray) -> np.ndarray:
        if img_np.ndim == 2:
            grey_img = img_np
        elif img_np.shape[2] == 1:
            grey_img = img_np[:, :, 0]
        else:
            grey_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        if self.method == "uniform":
            return np.full(grey_img.shape[:2], 255, dtype=np.uint8)

        if self.method == "base":
            return grey_img

        if self.method == "intensity":
            sal = grey_img.astype(np.float32)
            if self.invert:
                sal = 255.0 - sal
            if self.fixed_threshold is not None and self.fixed_threshold > 0:
                _, sal = cv2.threshold(sal, float(self.fixed_threshold), 255.0, cv2.THRESH_TOZERO)
            return sal.clip(0.0, 255.0).astype(np.uint8)

        if self.method == "canny":
            blurred = (
                cv2.GaussianBlur(grey_img, (self.blur_ksize, self.blur_ksize), 0)
                if self.blur_ksize > 1
                else grey_img
            )
            canny_t1 = (
                self.fixed_threshold
                if self.fixed_threshold is not None
                else (random.choice(self.cannys) if self.is_train else 100)
            )
            edges = cv2.Canny(blurred, canny_t1, canny_t1 * 2)
            return edges

        if self.method == "bth":
            closed = cv2.morphologyEx(grey_img, cv2.MORPH_CLOSE, self._bth_se)
            bth = cv2.subtract(closed, grey_img).astype(np.float32)
            mn, mx = float(bth.min()), float(bth.max())
            if mx - mn > 1e-8:
                bth = (bth - mn) / (mx - mn) * 255.0
            do_invert = self.invert if self.invert is not None else True
            if self.continuous_saliency:
                sal = (255.0 - bth) if do_invert else bth
                sal[grey_img == 0] = 0.0
                return sal.astype(np.uint8)
            thresh_type = cv2.THRESH_BINARY_INV if do_invert else cv2.THRESH_BINARY
            t = (
                self.fixed_threshold
                if self.fixed_threshold is not None
                else (random.choice(self.bth_thresholds) if self.is_train else 40)
            )
            _, edges = cv2.threshold(bth.astype(np.uint8), t, 255, thresh_type)
            edges[grey_img == 0] = 0
            return edges

        if self.method == "localvar":
            img_f = grey_img.astype(np.float32)
            mean = cv2.boxFilter(img_f, cv2.CV_32F, (15, 15))
            mean2 = cv2.boxFilter(img_f * img_f, cv2.CV_32F, (15, 15))
            variance = np.maximum(mean2 - mean * mean, 0.0)
            mn, mx = float(variance.min()), float(variance.max())
            if mx - mn > 1e-8:
                variance = (variance - mn) / (mx - mn) * 255.0
            do_invert = self.invert if self.invert is not None else True
            if self.continuous_saliency:
                sal = (255.0 - variance) if do_invert else variance
                sal[grey_img == 0] = 0.0
                return sal.astype(np.uint8)
            thresh_type = cv2.THRESH_BINARY_INV if do_invert else cv2.THRESH_BINARY
            t = (
                self.fixed_threshold
                if self.fixed_threshold is not None
                else (random.choice(self.localvar_thresholds) if self.is_train else 40)
            )
            _, edges = cv2.threshold(variance.astype(np.uint8), t, 255, thresh_type)
            edges[grey_img == 0] = 0
            return edges

        if self.method == "wavelet":
            if pywt is None:
                raise ImportError(
                    "PyWavelets ('pywt') is required for method='wavelet'. "
                    "Install it via `pip install pywavelets` or `uv sync --extra inference`."
                )
            img_f = grey_img.astype(np.float32)
            _, (cH, cV, cD) = pywt.dwt2(img_f, "db1")
            energy = cH * cH + cV * cV + cD * cD
            h, w = grey_img.shape
            energy_smooth = cv2.GaussianBlur(energy, (5, 5), 0)
            wav = cv2.resize(energy_smooth, (w, h), interpolation=cv2.INTER_LINEAR)
            mn, mx = float(wav.min()), float(wav.max())
            if mx - mn > 1e-8:
                wav = (wav - mn) / (mx - mn) * 255.0
            do_invert = self.invert if self.invert is not None else False
            if self.continuous_saliency:
                sal = (255.0 - wav) if do_invert else wav
                sal[grey_img == 0] = 0.0
                return sal.astype(np.uint8)
            thresh_type = cv2.THRESH_BINARY_INV if do_invert else cv2.THRESH_BINARY
            t = (
                self.fixed_threshold
                if self.fixed_threshold is not None
                else (random.choice(self.wavelet_thresholds) if self.is_train else 10)
            )
            _, edges = cv2.threshold(wav.astype(np.uint8), t, 255, thresh_type)
            edges[grey_img == 0] = 0
            return edges

        if self.method == "psd":
            # Vectorized strided-window batched FFT (replaces Python nested loops)
            window_size, stride = 32, 8
            h, w = grey_img.shape
            pad = window_size // 2
            img_pad = np.pad(grey_img.astype(np.float32), pad, mode="reflect")
            nh = (h + stride - 1) // stride
            nw = (w + stride - 1) // stride
            s0, s1 = img_pad.strides
            windows = np.lib.stride_tricks.as_strided(
                img_pad,
                shape=(nh, nw, window_size, window_size),
                strides=(stride * s0, stride * s1, s0, s1),
            )
            win = (np.hanning(window_size)[:, None] * np.hanning(window_size)[None, :]).astype(np.float32)
            f = np.fft.rfft2(windows * win, axes=(-2, -1))
            mag_sq = f.real * f.real + f.imag * f.imag
            mag_sq[..., :3, :3] = 0.0
            mag_sq[..., -2:, :3] = 0.0
            psd_small = mag_sq.sum(axis=(-2, -1))
            psd = cv2.resize(psd_small, (w, h), interpolation=cv2.INTER_LINEAR)
            mn, mx = float(psd.min()), float(psd.max())
            if mx - mn > 1e-8:
                psd = (psd - mn) / (mx - mn) * 255.0
            do_invert = self.invert if self.invert is not None else False
            if self.continuous_saliency:
                sal = (255.0 - psd) if do_invert else psd
                sal[grey_img == 0] = 0.0
                return sal.astype(np.uint8)
            thresh_type = cv2.THRESH_BINARY_INV if do_invert else cv2.THRESH_BINARY
            t = (
                self.fixed_threshold
                if self.fixed_threshold is not None
                else (random.choice(self.psd_thresholds) if self.is_train else 40)
            )
            _, edges = cv2.threshold(psd.astype(np.uint8), t, 255, thresh_type)
            edges[grey_img == 0] = 0
            return edges

        raise ValueError(f"Unknown ImagePatchify method: {self.method}")

    def __call__(self, img_np: np.ndarray, return_patches: bool = True):
        if img_np.ndim == 2:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
        elif img_np.ndim == 3 and img_np.shape[2] == 1:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)

        t_tex_start = time.perf_counter()
        edges = self.compute_saliency(img_np)
        texture_ms = (time.perf_counter() - t_tex_start) * 1000.0

        t_part_start = time.perf_counter()
        qdt = FixedQuadTree(
            domain=edges,
            fixed_length=self.fixed_length,
            min_leaf_size=self.min_leaf_size,
            score_mode=self.score_mode,
        )

        if return_patches:
            seq_patches, seq_sizes, seq_pos = qdt.serialize(
                img_np, self.patch_size, self.num_channels
            )
            partition_ms = (time.perf_counter() - t_part_start) * 1000.0
            timings = {"texture_ms": texture_ms, "partition_ms": partition_ms}
            return seq_patches, seq_sizes, seq_pos, qdt, timings

        coords, sizes, pos = qdt.get_geometry()
        partition_ms = (time.perf_counter() - t_part_start) * 1000.0
        timings = {"texture_ms": texture_ms, "partition_ms": partition_ms}
        return coords, sizes, pos, qdt, timings


def extract_shf_patches_from_image(
    images: torch.Tensor,
    coords: torch.Tensor,
    patch_size: int = 16,
    imagenet_norm: bool = True,
    masks: Optional[torch.Tensor] = None,
    mask_mode: str = "area",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Batched extraction of adaptive SHF patches (and optionally soft-area masks)
    on GPU/CPU in a single call using torchvision.ops.roi_align.

    Args:
        images: [B, 3, H, W] float tensor in [0, 1]
        coords: [B, N, 4] tensor of (x1, x2, y1, y2) pixel coordinates (0-padded for invalid)
        patch_size: target square patch resolution P
        imagenet_norm: apply ImageNet mean/std normalization to extracted patches
        masks: optional [B, 1, H, W] float tensor in [0, 1]

    Returns:
        patches: [B, N, 3, P, P]
        mask_patches: [B, N, 1, P, P] or None
    """
    B, C, H, W = images.shape
    _, N, _ = coords.shape
    device = images.device

    # roi_align expects [batch_idx, x1, y1, x2, y2]
    batch_ids = torch.arange(B, device=device, dtype=coords.dtype).view(B, 1, 1).expand(B, N, 1)
    rois = torch.cat(
        [
            batch_ids,
            coords[..., 0:1],
            coords[..., 2:3],
            coords[..., 1:2],
            coords[..., 3:4],
        ],
        dim=-1,
    ).reshape(B * N, 5)

    valid = ((coords[..., 1] > coords[..., 0]) & (coords[..., 3] > coords[..., 2])).reshape(B, N, 1, 1, 1)

    if _tv_roi_align is not None:
        # sampling_ratio=-1 uses adaptive bin sampling (area-averaging like INTER_AREA)
        img_f = images.float()
        patches = _tv_roi_align(
            img_f,
            rois.float(),
            output_size=(patch_size, patch_size),
            spatial_scale=1.0,
            sampling_ratio=-1,
            aligned=True,
        ).view(B, N, C, patch_size, patch_size)
        patches = patches * valid.to(patches.dtype)

        mask_patches = None
        if masks is not None:
            if mask_mode == "nearest":
                gy, gx = torch.meshgrid(
                    torch.linspace(0.5, patch_size - 0.5, patch_size, device=device, dtype=torch.float32) / patch_size,
                    torch.linspace(0.5, patch_size - 0.5, patch_size, device=device, dtype=torch.float32) / patch_size,
                    indexing="ij",
                )
                x1, x2 = coords[..., 0].view(B, N, 1, 1), coords[..., 1].view(B, N, 1, 1)
                y1, y2 = coords[..., 2].view(B, N, 1, 1), coords[..., 3].view(B, N, 1, 1)
                px = x1 + gx.view(1, 1, patch_size, patch_size) * (x2 - x1)
                py = y1 + gy.view(1, 1, patch_size, patch_size) * (y2 - y1)
                norm_x = (px / max(W, 1)) * 2.0 - 1.0
                norm_y = (py / max(H, 1)) * 2.0 - 1.0
                grid = torch.stack([norm_x, norm_y], dim=-1).view(B, N * patch_size, patch_size, 2)
                mp = F.grid_sample(masks.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)
                mask_patches = mp.view(B, 1, N, patch_size, patch_size).permute(0, 2, 1, 3, 4).contiguous()
            else:
                mask_patches = _tv_roi_align(
                    masks.float(),
                    rois.float(),
                    output_size=(patch_size, patch_size),
                    spatial_scale=1.0,
                    sampling_ratio=-1,
                    aligned=True,
                ).view(B, N, 1, patch_size, patch_size)
            mask_patches = mask_patches * valid.to(mask_patches.dtype)
    else:
        # Fallback using F.grid_sample if torchvision.ops.roi_align is unavailable
        gy, gx = torch.meshgrid(
            torch.linspace(0.5, patch_size - 0.5, patch_size, device=device, dtype=torch.float32) / patch_size,
            torch.linspace(0.5, patch_size - 0.5, patch_size, device=device, dtype=torch.float32) / patch_size,
            indexing="ij",
        )
        x1 = coords[..., 0].view(B, N, 1, 1)
        x2 = coords[..., 1].view(B, N, 1, 1)
        y1 = coords[..., 2].view(B, N, 1, 1)
        y2 = coords[..., 3].view(B, N, 1, 1)
        px = x1 + gx.view(1, 1, patch_size, patch_size) * (x2 - x1)
        py = y1 + gy.view(1, 1, patch_size, patch_size) * (y2 - y1)
        norm_x = (px / max(W, 1)) * 2.0 - 1.0
        norm_y = (py / max(H, 1)) * 2.0 - 1.0
        grid = torch.stack([norm_x, norm_y], dim=-1).view(B, N * patch_size, patch_size, 2)
        patches = F.grid_sample(images.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        patches = patches.view(B, C, N, patch_size, patch_size).permute(0, 2, 1, 3, 4).contiguous()
        patches = patches * valid.to(patches.dtype)
        mask_patches = None
        if masks is not None:
            m_interp = "nearest" if mask_mode == "nearest" else "bilinear"
            mp = F.grid_sample(masks.float(), grid, mode=m_interp, padding_mode="zeros", align_corners=False)
            mask_patches = mp.view(B, 1, N, patch_size, patch_size).permute(0, 2, 1, 3, 4).contiguous()
            mask_patches = mask_patches * valid.to(mask_patches.dtype)

    if imagenet_norm:
        mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=device, dtype=patches.dtype).view(1, 1, 3, 1, 1)
        std = torch.tensor(IMAGENET_DEFAULT_STD, device=device, dtype=patches.dtype).view(1, 1, 3, 1, 1)
        patches = (patches - mean) / std
        patches = patches * valid.to(patches.dtype)

    return patches, mask_patches


def denormalize(tensor, mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD):
    mean_t = torch.tensor(mean)
    std_t = torch.tensor(std)
    if tensor.ndim == 4:
        tensor = tensor.cpu() * std_t.view(1, 3, 1, 1) + mean_t.view(1, 3, 1, 1)
        return torch.clamp(tensor, 0, 1).permute(0, 2, 3, 1).numpy()
    if tensor.ndim == 3:
        tensor = tensor.cpu() * std_t.view(3, 1, 1) + mean_t.view(3, 1, 1)
        return torch.clamp(tensor, 0, 1).permute(1, 2, 0).numpy()
    raise TypeError(f"Unsupported tensor dimension: {tensor.ndim}")


def deserialize_patches(patches_tensor, coords_tensor, image_size):
    """Reconstructs an RGB image from serialized normalized patches."""
    reconstructed_img = np.zeros((image_size, image_size, 3), dtype=np.float32)
    denormalized_patches = denormalize(patches_tensor)

    for i in range(patches_tensor.shape[0]):
        patch_np = denormalized_patches[i]
        x1, x2, y1, y2 = coords_tensor[i].detach().cpu().numpy().astype(int)
        width, height = x2 - x1, y2 - y1
        if width <= 0 or height <= 0:
            continue
        resized_patch = cv2.resize(patch_np, (width, height), interpolation=cv2.INTER_LINEAR)
        reconstructed_img[y1:y2, x1:x2, :] = resized_patch

    return np.clip(reconstructed_img, 0, 1)
