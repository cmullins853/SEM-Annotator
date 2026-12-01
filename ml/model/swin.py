"""
Non-Masking Swin-SHF Architecture (shf_exp protocol).

Operates on compact Morton-packed SHF tokens without zeroing out background pixels
on a full-resolution image:
  1. Embeds the N Morton-ordered SHF patch tokens via Linear + SpatioStructuralPosEmbedExp.
  2. Packs the N tokens onto a compact M x M 2D grid (M % 8 == 0, M^2 >= N) along a
     2D Morton curve so spatially adjacent QuadTree leaves remain neighbors in 2D.
  3. Runs Swin V1 / Swin V2 stages (W-MSA / SW-MSA + PatchMerging) and a 4-stage FPN
     at the compact M x M grid size.
  4. Gathers the N decoded token predictions back to [B, N, out_ch, P, P] in
     symmetrical patch space.
"""
from __future__ import annotations

import importlib
import math
import sys
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.model.vit import SpatioStructuralPosEmbedExp
from ml.shf.shf import _morton_code_2d


def compute_compact_swin_grid(fixed_length: int, n_stages: int = 4) -> Tuple[int, int]:
    """
    Compute compact grid side M (divisible by 2^(n_stages-1) = 8) with M^2 >= fixed_length,
    and the largest window_size <= 8 dividing the deepest stage grid M // 8.
    """
    stride = 2 ** (n_stages - 1)  # 8 for 4 stages
    m_raw = math.ceil(math.sqrt(max(1, fixed_length)))
    m = max(stride * 2, ((m_raw + stride - 1) // stride) * stride)
    min_grid = m // stride
    window_size = max(w for w in range(1, 9) if min_grid % w == 0)
    return m, window_size


def _build_morton_grid_index(grid_side: int, num_tokens: int) -> torch.Tensor:
    """
    Return flat 2D indices [num_tokens] mapping Morton-ordered token i -> (y * M + x)
    on an M x M grid sorted in 2D Morton Z-order.
    """
    coords = [(x, y, _morton_code_2d(x, y)) for y in range(grid_side) for x in range(grid_side)]
    coords.sort(key=lambda item: item[2])
    flat_indices = [y * grid_side + x for (x, y, _) in coords[:num_tokens]]
    return torch.tensor(flat_indices, dtype=torch.long)


class SwinSHFNetExp(nn.Module):
    """
    Non-masking Swin / SwinV2 segmentation network operating on compact Morton-packed
    SHF tokens.
    """

    def __init__(
        self,
        swin_cls,
        img_size: int = 1024,
        patch_size: int = 16,
        fixed_length: int = 1216,
        in_chans: int = 3,
        num_classes: int = 1,
        embed_dim: int = 96,
        depths: Tuple[int, ...] = (2, 2, 6, 2),
        num_heads: Tuple[int, ...] = (3, 6, 12, 24),
        fpn_ch: int = 128,
        is_v2: bool = False,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.fixed_length = int(fixed_length)
        self.embed_dim = int(embed_dim)
        self.out_ch = num_classes if num_classes > 1 else 1

        grid_side, window_size = compute_compact_swin_grid(fixed_length, n_stages=len(depths))
        self.grid_side = grid_side
        self.window_size = window_size

        # SHF token embedder (replaces full-image Conv2d PatchEmbed)
        patch_dim = in_chans * patch_size * patch_size
        self.shf_patch_embed = nn.Linear(patch_dim, embed_dim)
        self.shf_patch_norm = nn.LayerNorm(embed_dim)
        self.shf_pos_embed = SpatioStructuralPosEmbedExp(embed_dim, img_size=img_size)

        v2_kwargs = {"pretrained_window_sizes": [0, 0, 0, 0]} if is_v2 else {}
        self.backbone = swin_cls(
            img_size=grid_side * patch_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=0,
            embed_dim=embed_dim,
            depths=list(depths),
            num_heads=list(num_heads),
            window_size=window_size,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            ape=False,
            patch_norm=True,
            use_checkpoint=False,
            **v2_kwargs,
        )
        # Drop unused PatchEmbed / head modules so DDP sees zero unused parameters
        self.backbone.patch_embed = nn.Identity()
        self.backbone.norm = nn.Identity()
        self.backbone.head = nn.Identity()

        dims = [embed_dim * (2 ** i) for i in range(len(depths))]
        self.laterals = nn.ModuleList([nn.Conv2d(d, fpn_ch, 1) for d in dims])
        self.td_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(fpn_ch),
                nn.ReLU(inplace=True),
            )
            for _ in range(len(depths) - 1)
        ])
        self.token_head = nn.Conv2d(fpn_ch, self.out_ch * patch_size * patch_size, kernel_size=1)

        self.register_buffer(
            "morton_grid_idx",
            _build_morton_grid_index(grid_side, fixed_length),
            persistent=False,
        )

    def forward(self, batch_dict: dict) -> dict:
        patches = batch_dict["patches"]      # [B, N, C, P, P]
        positions = batch_dict["positions"]  # [B, N, 2]
        sizes = batch_dict["sizes"]          # [B, N]

        B, N, _, P, _ = patches.shape
        M = self.grid_side

        tok = self.shf_patch_norm(self.shf_patch_embed(patches.flatten(2)))
        tok = tok + self.shf_pos_embed(positions, sizes)
        valid_mask = sizes > 0
        tok = tok * valid_mask.unsqueeze(-1).to(tok.dtype)

        # Scatter N Morton-ordered tokens into compact M*M grid
        grid_idx = self.morton_grid_idx[:N]
        x = tok.new_zeros((B, M * M, self.embed_dim))
        x[:, grid_idx, :] = tok
        x = self.backbone.pos_drop(x)

        feats = []
        for i, layer in enumerate(self.backbone.layers):
            for blk in layer.blocks:
                x = blk(x)
            H_i = M // (2 ** i)
            W_i = M // (2 ** i)
            C_i = int(self.embed_dim * (2 ** i))
            feats.append(x.permute(0, 2, 1).reshape(B, C_i, H_i, W_i))
            if layer.downsample is not None:
                x = layer.downsample(x)

        p = self.laterals[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            lat = self.laterals[i](feats[i])
            p = F.interpolate(p, size=lat.shape[2:], mode="bilinear", align_corners=False)
            p = self.td_convs[i](lat + p)

        # [B, out_ch*P*P, M, M] -> gather N active tokens -> [B, N, out_ch, P, P]
        dense_tok_logits = self.token_head(p).flatten(2).transpose(1, 2)  # [B, M*M, out_ch*P*P]
        logits = dense_tok_logits[:, grid_idx, :].contiguous().view(B, N, self.out_ch, P, P)

        out = {
            "logits": logits,
            "token_valid_mask": valid_mask,
        }
        if "coords" in batch_dict:
            out["coords"] = batch_dict["coords"]
        return out


def build_swin_shf_model_exp(
    swin_root: str,
    is_v2: bool,
    target_size: int,
    patch_size: int,
    fixed_length: int,
    num_classes: int = 1,
) -> SwinSHFNetExp:
    if swin_root in sys.path:
        sys.path.remove(swin_root)
    sys.path.insert(0, swin_root)
    importlib.invalidate_caches()
    for k in list(sys.modules.keys()):
        if k == "models" or k.startswith("models."):
            sys.modules.pop(k, None)

    if is_v2:
        swin_mod = importlib.import_module("models.swin_transformer_v2")
        swin_cls = swin_mod.SwinTransformerV2
    else:
        swin_mod = importlib.import_module("models.swin_transformer")
        swin_cls = swin_mod.SwinTransformer

    return SwinSHFNetExp(
        swin_cls=swin_cls,
        img_size=target_size,
        patch_size=patch_size,
        fixed_length=fixed_length,
        in_chans=3,
        num_classes=num_classes,
        is_v2=is_v2,
    )


SwinSHFNet = SwinSHFNetExp
build_swin_shf_model = build_swin_shf_model_exp

