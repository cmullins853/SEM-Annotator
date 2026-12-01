"""
ViT & Shared SHF Components (shf_exp protocol).

Key features:
  1. Multi-head self-attention via `run_qkv_attention` (`flash_attn` primary on CUDA
     fp16/bf16, automatic PyTorch SDPA fallback) without global `enable_math_sdp` side effects.
  2. Multi-band Fourier + log-scale `SpatioStructuralPosEmbed` across multi-scale QuadTree leaves.
  3. Key-padding mask support (`valid_mask`) so padded tokens (`size == 0`) do not
     pollute attention keys/values.
  4. Configurable backbone scale presets (`light`, `small`, `base`).
  5. Shared `PatchSpatialDecoder` and `GDTModelWrapper` giving cross-patch 2D
     neighborhood context without full-image pixel masking.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath

try:
    from flash_attn import flash_attn_qkvpacked_func as _fa_qkvpacked
    from flash_attn import flash_attn_varlen_qkvpacked_func as _fa_varlen_qkvpacked
    HAS_FLASH_ATTN = True
except ImportError:
    _fa_qkvpacked = None
    _fa_varlen_qkvpacked = None
    HAS_FLASH_ATTN = False


def get_attention_backend_summary() -> str:
    if HAS_FLASH_ATTN:
        return "flash_attn (primary CUDA fp16/bf16) -> PyTorch SDPA (fallback)"
    return "PyTorch SDPA (flash_attn package not installed; Linux PyTorch uses built-in flash_sdp when unmasked in fp16/bf16)"


def run_qkv_attention(
    qkv_packed: torch.Tensor,
    valid_1d: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """
    Execute multi-head self-attention from packed QKV [B, L, 3, H, D].

    Primary path: standalone `flash_attn` (supports both fixed and variable-length
    unpadded sequences via cu_seqlens on Linux CUDA in fp16/bf16).
    Fallback path: PyTorch `F.scaled_dot_product_attention` (for Windows, FP32,
    CPU, or environments without `flash-attn`).
    """
    B, L, _, H, D = qkv_packed.shape
    C = H * D

    use_flash_pkg = (
        HAS_FLASH_ATTN
        and qkv_packed.is_cuda
        and qkv_packed.dtype in (torch.float16, torch.bfloat16)
        and D <= 256
    )

    if use_flash_pkg:
        if valid_1d is None or bool(valid_1d.all()):
            out = _fa_qkvpacked(qkv_packed.contiguous(), dropout_p=dropout_p, causal=False)
            return out.reshape(B, L, C)

        valid_bool = valid_1d.bool()
        seqlens = valid_bool.sum(dim=1, dtype=torch.int32)
        max_seqlen = int(seqlens.max().item())
        if max_seqlen == 0:
            return qkv_packed.new_zeros((B, L, C))
        cu_seqlens = F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0))
        valid_flat = valid_bool.reshape(-1)
        qkv_unpad = qkv_packed.reshape(B * L, 3, H, D)[valid_flat].contiguous()
        unpad_out = _fa_varlen_qkvpacked(
            qkv_unpad,
            cu_seqlens,
            max_seqlen,
            dropout_p=dropout_p,
            causal=False,
        )
        out_flat = qkv_packed.new_zeros((B * L, C))
        out_flat[valid_flat] = unpad_out.reshape(-1, C).to(out_flat.dtype)
        return out_flat.view(B, L, C)

    # Fallback: PyTorch SDPA
    q, k, v = qkv_packed.permute(2, 0, 3, 1, 4).unbind(0)
    attn_mask = None
    zero_pad_rows = None
    if valid_1d is not None and not bool(valid_1d.all()):
        valid_bool = valid_1d.bool()
        all_pad = ~valid_bool.any(dim=1, keepdim=True)
        mask_safe = valid_bool | all_pad
        attn_mask = mask_safe.view(B, 1, 1, L)
        if bool(all_pad.any()):
            zero_pad_rows = valid_bool.unsqueeze(-1).to(qkv_packed.dtype)

    out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
    )
    out = out.transpose(1, 2).reshape(B, L, C)
    if zero_pad_rows is not None:
        out = out * zero_pad_rows
    return out


# Recommended lightweight presets for SHF encoders
BACKBONE_PRESETS: Dict[str, Dict[str, int]] = {
    "light": {"embed_dim": 256, "depth": 6, "num_heads": 4},
    "small": {"embed_dim": 384, "depth": 8, "num_heads": 6},
    "base":  {"embed_dim": 768, "depth": 12, "num_heads": 12},
}


def resolve_backbone_dims(
    scale: str = "base",
    embed_dim: Optional[int] = None,
    depth: Optional[int] = None,
    num_heads: Optional[int] = None,
) -> Tuple[int, int, int]:
    preset = BACKBONE_PRESETS.get(scale, BACKBONE_PRESETS["base"])
    return (
        int(embed_dim if embed_dim is not None else preset["embed_dim"]),
        int(depth if depth is not None else preset["depth"]),
        int(num_heads if num_heads is not None else preset["num_heads"]),
    )


class SpatioStructuralPosEmbedExp(nn.Module):
    """
    Fourier + log-scale spatio-structural positional embedding.
    Maps (cx, cy, size) in pixel coordinates -> [B, N, embed_dim].
    """

    def __init__(self, embed_dim: int, img_size: float = 1024.0, num_bands: int = 8) -> None:
        super().__init__()
        self.img_size = float(img_size)
        self.num_bands = int(num_bands)

        freqs = (2.0 ** torch.arange(num_bands, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

        # Raw 3 + 2 * num_bands * 3 sin/cos features
        in_dim = 3 + 2 * 3 * num_bands
        hidden = max(embed_dim // 2, 64)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, positions: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
        pos_norm = (positions / max(self.img_size, 1.0)).clamp(0.0, 1.0)
        size_ratio = (sizes / max(self.img_size, 1.0)).clamp_min(1e-4)
        # Normalized log-scale depth proxy in ~[0, 1] for leaves between 1px and img_size
        log_scale = (-torch.log2(size_ratio) / 10.0).clamp(0.0, 1.0).unsqueeze(-1)

        base = torch.cat([pos_norm, log_scale], dim=-1)  # [B, N, 3]
        angles = base.unsqueeze(-1) * self.freqs.to(dtype=base.dtype, device=base.device)  # [B, N, 3, B_f]
        angles = angles.flatten(-2)  # [B, N, 3*B_f]
        fourier = torch.cat([base, torch.sin(angles), torch.cos(angles)], dim=-1)
        out = self.proj(fourier)

        valid = (sizes > 0).unsqueeze(-1).to(out.dtype)
        return out * valid


class _Mlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class _SDPAugAttention(nn.Module):
    """Multi-head attention preferring FlashAttention with PyTorch SDPA fallback."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop_p = float(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, _ = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        out = run_qkv_attention(
            qkv,
            valid_1d=valid_mask,
            dropout_p=self.attn_drop_p if self.training else 0.0,
        )
        return self.proj_drop(self.proj(out))


class _SHFTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _SDPAugAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), valid_mask=valid_mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


def build_valid_seq_mask(
    valid_tokens: Optional[torch.Tensor],
    has_cls: bool = True,
) -> Optional[torch.Tensor]:
    """
    Build [B, L] boolean valid-token mask (or None immediately when all tokens are valid).
    """
    if valid_tokens is None or bool(valid_tokens.all()):
        return None
    B, _ = valid_tokens.shape
    if has_cls:
        cls_valid = torch.ones((B, 1), dtype=torch.bool, device=valid_tokens.device)
        return torch.cat([cls_valid, valid_tokens.bool()], dim=1)
    return valid_tokens.bool()


def build_key_padding_attn_mask(
    valid_tokens: Optional[torch.Tensor],
    has_cls: bool = True,
) -> Optional[torch.Tensor]:
    """Kept for backward compatibility with SDPA 4D mask callers."""
    mask_1d = build_valid_seq_mask(valid_tokens, has_cls=has_cls)
    if mask_1d is None:
        return None
    return mask_1d.view(mask_1d.shape[0], 1, 1, -1)


class SHFVisionTransformerExp(nn.Module):
    """Lightweight/configurable SHF Vision Transformer encoder."""

    def __init__(
        self,
        img_size: int = 1024,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)

        patch_dim = in_channels * patch_size * patch_size
        self.patch_embed = nn.Linear(patch_dim, embed_dim)
        self.dynamic_pos_embed = SpatioStructuralPosEmbedExp(embed_dim, img_size=img_size)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_pos_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            _SHFTransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                drop=drop_rate,
                drop_path=dpr[i],
            )
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.cls_pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_features(self, batch_dict: dict) -> torch.Tensor:
        patches = batch_dict["patches"]
        positions = batch_dict["positions"]
        sizes = batch_dict["sizes"]

        x = self.patch_embed(patches.flatten(2))
        x = x + self.dynamic_pos_embed(positions, sizes)

        cls_tok = (self.cls_token + self.cls_pos_embed).expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tok, x], dim=1)
        x = self.pos_drop(x)

        valid_seq_mask = build_valid_seq_mask(sizes > 0, has_cls=True)
        for blk in self.blocks:
            x = blk(x, valid_mask=valid_seq_mask)

        return self.norm(x)

    def forward(self, batch_dict: dict) -> torch.Tensor:
        return self.forward_features(batch_dict)


class PatchSpatialDecoder(nn.Module):
    """
    Lightweight 2D neighbor-aware refinement decoder for unstructured QuadTree tokens.

    Scatters patch tokens onto a coarse GxG 2D canvas, runs two depthwise-separable
    3x3 residual conv blocks so adjacent leaves of different QuadTree depths exchange
    local boundary context, then gathers refined features back per token.
    """

    def __init__(
        self,
        embed_dim: int,
        patch_size: int = 16,
        img_size: int = 1024,
        out_ch: int = 1,
        dec_dim: int = 128,
        grid_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.img_size = float(img_size)
        self.out_ch = int(out_ch)
        self.dec_dim = int(dec_dim)
        self.grid_size = int(grid_size if grid_size is not None else min(64, max(16, img_size // patch_size)))

        self.in_proj = nn.Linear(embed_dim, dec_dim)
        self.conv_refine = nn.Sequential(
            nn.Conv2d(dec_dim, dec_dim, kernel_size=3, padding=1, groups=dec_dim, bias=False),
            nn.BatchNorm2d(dec_dim),
            nn.GELU(),
            nn.Conv2d(dec_dim, dec_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dec_dim),
            nn.GELU(),
            nn.Conv2d(dec_dim, dec_dim, kernel_size=3, padding=1, groups=dec_dim, bias=False),
            nn.BatchNorm2d(dec_dim),
            nn.GELU(),
            nn.Conv2d(dec_dim, dec_dim, kernel_size=1),
        )
        self.fuse_norm = nn.LayerNorm(dec_dim)
        self.head = nn.Linear(dec_dim, patch_size * patch_size * out_ch)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        positions: torch.Tensor,
        sizes: torch.Tensor,
    ) -> torch.Tensor:
        B, N, _ = patch_tokens.shape
        G = self.grid_size
        C = self.dec_dim

        tok = self.in_proj(patch_tokens)  # [B, N, C]
        valid = (sizes > 0).to(tok.dtype)  # [B, N]

        # Map centers (cx, cy) -> grid indices [0, G-1]
        gx = ((positions[..., 0] / max(self.img_size, 1.0)) * G).long().clamp(0, G - 1)
        gy = ((positions[..., 1] / max(self.img_size, 1.0)) * G).long().clamp(0, G - 1)
        flat_idx = gy * G + gx  # [B, N]

        canvas = tok.new_zeros((B, G * G, C))
        counts = tok.new_zeros((B, G * G, 1))

        canvas.scatter_add_(1, flat_idx.unsqueeze(-1).expand(-1, -1, C), tok * valid.unsqueeze(-1))
        counts.scatter_add_(1, flat_idx.unsqueeze(-1), valid.unsqueeze(-1))
        canvas = canvas / counts.clamp_min(1.0)

        grid_2d = canvas.view(B, G, G, C).permute(0, 3, 1, 2).contiguous()
        refined_2d = self.conv_refine(grid_2d)
        refined_flat = refined_2d.permute(0, 2, 3, 1).reshape(B, G * G, C)

        gathered = torch.gather(refined_flat, 1, flat_idx.unsqueeze(-1).expand(-1, -1, C))
        fused = self.fuse_norm(tok + gathered)
        logits = self.head(fused)
        return logits.view(B, N, self.out_ch, self.patch_size, self.patch_size)


class GDTModelWrapperExp(nn.Module):
    """
    Wraps any SHF token encoder (ViT / SAM / DINO) with either PatchSpatialDecoder
    or a lightweight linear head, and emits `token_valid_mask` + `coords` for
    area-weighted loss and vectorized reconstruction.
    """

    def __init__(
        self,
        encoder: nn.Module,
        patch_size: int = 16,
        img_size: int = 1024,
        num_classes: int = 1,
        spatial_decoder: bool = True,
        dec_dim: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.embed_dim = encoder.embed_dim
        self.patch_size = int(patch_size)
        self.out_ch = num_classes if num_classes > 1 else 1
        self.spatial_decoder = bool(spatial_decoder)

        if self.spatial_decoder:
            self.mask_decoder = PatchSpatialDecoder(
                embed_dim=self.embed_dim,
                patch_size=self.patch_size,
                img_size=img_size,
                out_ch=self.out_ch,
                dec_dim=dec_dim,
            )
        else:
            self.mask_decoder = nn.Linear(self.embed_dim, self.patch_size * self.patch_size * self.out_ch)

    def forward(self, batch_dict: dict) -> dict:
        feats = self.encoder.forward_features(batch_dict)
        if isinstance(feats, dict):
            patch_tokens = feats["patch_tokens"]
        else:
            patch_tokens = feats[:, 1:, :]

        B, N, _ = patch_tokens.shape
        P = self.patch_size
        sizes = batch_dict["sizes"]
        valid_mask = sizes > 0

        if self.spatial_decoder:
            logits = self.mask_decoder(patch_tokens, batch_dict["positions"], sizes)
        else:
            logits = self.mask_decoder(patch_tokens).view(B, N, self.out_ch, P, P)

        out = {
            "logits": logits,
            "token_valid_mask": valid_mask,
        }
        if "coords" in batch_dict:
            out["coords"] = batch_dict["coords"]
        return out


# Canonical aliases so callers importing non-Exp names use the shf_exp protocol
SpatioStructuralPosEmbed = SpatioStructuralPosEmbedExp
SHFVisionTransformer = SHFVisionTransformerExp
GDTModelWrapper = GDTModelWrapperExp
