"""
Self-Contained RF-DETR SHF Architecture (shf_exp protocol).

Key features:
  1. `ScatterLinearNeckExp` with normalized multi-scale average-pool pyramid hole
     filling + zero-padded token filtering (`sizes <= 0`), plus `CrossAttentionNeckExp`.
  2. Fourier + log-scale `SpatioStructuralPosEmbedExp` and `run_qkv_attention`
     (`flash_attn` primary, PyTorch SDPA fallback) + valid-token masking.
  3. Configurable `--backbone-scale {light,small,base}` via `resolve_backbone_dims`.
  4. Uses `ml.shf.shf` O(N log N) Morton QuadTree + batched GPU `roi_align` extraction
     when invoked on raw `[0, 1]` `full_image` tensors.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch import Tensor

from ml.model.vit import (
    SpatioStructuralPosEmbedExp,
    build_valid_seq_mask,
    resolve_backbone_dims,
    run_qkv_attention,
)
from ml.shf.shf import (
    ImagePatchify as _ExpImagePatchify,
    extract_shf_patches_from_image,
    snap_fixed_length,
)


class NestedTensor:
    """Padded image batch with a boolean padding mask."""

    def __init__(self, tensors: Tensor, mask: Optional[Tensor]) -> None:
        self.tensors = tensors
        self.mask = mask


def cast_to_autocast_dtype(t: Tensor) -> Tensor:
    """Cast tensor to active AMP autocast dtype on its device, or return unchanged."""
    dev_type = t.device.type
    try:
        if torch.is_autocast_enabled(dev_type):
            return t.to(torch.get_autocast_dtype(dev_type))
    except TypeError:
        if dev_type == "cuda" and torch.is_autocast_enabled():
            return t.to(torch.get_autocast_gpu_dtype())
    return t


class _AutocastGroupNorm(nn.GroupNorm):
    """GroupNorm that casts its output back to the active AMP autocast dtype."""

    def forward(self, input: Tensor) -> Tensor:
        return cast_to_autocast_dtype(super().forward(input))


class _SHFProjector(nn.Module):
    """Lightweight projector for scale_factors subset of {4.0, 2.0, 1.0, 0.5, 0.25}."""

    def __init__(self, in_dim: int, out_channels: int, scale_factors: list[float]) -> None:
        super().__init__()
        self.heads = nn.ModuleList()
        for scale in scale_factors:
            layers: list[nn.Module] = []
            if scale == 4.0:
                layers += [
                    nn.ConvTranspose2d(in_dim, in_dim // 2, 2, 2),
                    nn.ConvTranspose2d(in_dim // 2, in_dim // 4, 2, 2),
                ]
                mid = in_dim // 4
            elif scale == 2.0:
                layers.append(nn.ConvTranspose2d(in_dim, in_dim // 2, 2, 2))
                mid = in_dim // 2
            elif scale == 1.0:
                mid = in_dim
            elif scale == 0.5:
                layers.append(nn.Conv2d(in_dim, in_dim, 3, stride=2, padding=1, bias=False))
                mid = in_dim
            elif scale == 0.25:
                layers += [
                    nn.Conv2d(in_dim, in_dim, 3, stride=2, padding=1, bias=False),
                    nn.Conv2d(in_dim, in_dim, 3, stride=2, padding=1, bias=False),
                ]
                mid = in_dim
            else:
                raise ValueError(f"Unsupported scale_factor: {scale}")
            layers += [
                nn.Conv2d(mid, out_channels, 1, bias=False),
                _AutocastGroupNorm(1, out_channels),
                nn.GELU(),
            ]
            self.heads.append(nn.Sequential(*layers))

    def forward(self, x: list[Tensor]) -> list[Tensor]:
        feat = x[0]  # (B, D, G, G)
        return [head(feat) for head in self.heads]


class RFDETRSegHead(nn.Module):
    def __init__(self, in_channels: int = 256, num_classes: int = 1) -> None:
        super().__init__()
        self.lat_p5 = nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False)
        self.lat_p4 = nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False)
        self.lat_p3 = nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False)
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, num_classes, 1),
        )

    def forward(self, features: list[Tensor], target_size: Tuple[int, int]) -> Tensor:
        feats = features[:3]
        p3, p4 = feats[0], feats[1]
        p5 = feats[2] if len(feats) > 2 else p4
        lp5 = self.lat_p5(p5)
        p5u = F.interpolate(lp5, size=p4.shape[-2:], mode="bilinear", align_corners=False).to(lp5.dtype)
        lp4 = self.lat_p4(p4)
        p4f = lp4 + p5u.to(lp4.dtype)
        p4u = F.interpolate(p4f, size=p3.shape[-2:], mode="bilinear", align_corners=False).to(p4f.dtype)
        lp3 = self.lat_p3(p3)
        p3f = lp3 + p4u.to(lp3.dtype)
        fused = self.fusion(p3f)
        return F.interpolate(fused, size=target_size, mode="bilinear", align_corners=False)


class ScatterLinearNeckExp(nn.Module):
    """
    Valid-token-masked scatter neck with normalized multi-scale hole filling.
    Filters out zero-padded tokens (`sizes <= 0`) before scattering onto G x G,
    and fills empty grid cells from coarse avg-pooled neighborhoods -> `bg_embed`.
    """

    def __init__(self, embed_dim: int, grid_size: int = 16, img_size: int = 1024) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.grid_size = int(grid_size)
        self.img_size = float(img_size)
        self.bg_embed = nn.Parameter(torch.zeros(embed_dim))

    def forward(
        self,
        patch_tokens: Tensor,
        positions: Tensor,
        sizes: Optional[Tensor] = None,
    ) -> Tensor:
        patch_tokens = cast_to_autocast_dtype(patch_tokens)
        B, N, D = patch_tokens.shape
        G = self.grid_size
        device = patch_tokens.device
        dtype = patch_tokens.dtype

        pos_norm = (positions / max(self.img_size, 1.0)).clamp(0.0, 0.999999)
        gi = (pos_norm * G).long().clamp(0, G - 1)
        gi_flat = gi[..., 1] * G + gi[..., 0]  # [B, N]

        if sizes is not None:
            valid = (sizes > 0).to(dtype)  # [B, N]
        else:
            valid = torch.ones((B, N), device=device, dtype=dtype)

        canvas = torch.zeros((B, D, G * G), device=device, dtype=dtype)
        count = torch.zeros((B, 1, G * G), device=device, dtype=torch.float32)

        tokens_masked = (patch_tokens * valid.unsqueeze(-1)).transpose(1, 2)  # [B, D, N]
        canvas.scatter_add_(2, gi_flat.unsqueeze(1).expand(B, D, N), tokens_masked)
        count.scatter_add_(2, gi_flat.unsqueeze(1), valid.unsqueeze(1).float())

        has = (count > 0).view(B, 1, G, G)
        canvas_2d = (canvas / count.clamp_min(1.0).to(dtype)).view(B, D, G, G)
        filled_mask = has

        # Fill empty cells cleanly using multi-scale normalized pooling (2x, 4x, 8x)
        if not bool(filled_mask.all()):
            has_f = has.to(dtype)
            cur_data = canvas_2d * has_f
            cur_has = has_f
            for factor in (2, 4, 8):
                if G < factor or (G % factor) != 0:
                    continue
                if bool(filled_mask.all()):
                    break
                p_data = F.avg_pool2d(cur_data, kernel_size=factor, stride=factor)
                p_has = F.avg_pool2d(cur_has, kernel_size=factor, stride=factor)
                p_valid = p_has > 1e-6
                p_norm = p_data / p_has.clamp_min(1e-6)
                up_data = F.interpolate(p_norm, size=(G, G), mode="bilinear", align_corners=False)
                up_valid = F.interpolate(p_valid.to(dtype), size=(G, G), mode="nearest") > 0.5
                take = (~filled_mask) & up_valid
                canvas_2d = torch.where(take, up_data.to(dtype), canvas_2d)
                filled_mask = filled_mask | take

            if not bool(filled_mask.all()):
                bg = self.bg_embed.view(1, D, 1, 1).to(dtype).expand(B, D, G, G)
                canvas_2d = torch.where(filled_mask, canvas_2d, bg)

        return canvas_2d


class _CrossAttnExp(nn.Module):
    """Cross-attention using PyTorch SDPA with optional key-padding mask."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim)

    def forward(
        self,
        q: Tensor,
        ctx: Tensor,
        valid_mask: Optional[Tensor] = None,
    ) -> Tensor:
        B, Q, D = q.shape
        K = ctx.shape[1]
        H, HD = self.num_heads, self.head_dim
        q_ = self.q(q).view(B, Q, H, HD).transpose(1, 2)
        k_ = self.k(ctx).view(B, K, H, HD).transpose(1, 2)
        v_ = self.v(ctx).view(B, K, H, HD).transpose(1, 2)

        attn_mask = None
        if valid_mask is not None and not bool(valid_mask.all()):
            vm = valid_mask.bool()
            all_pad = ~vm.any(dim=1, keepdim=True)
            attn_mask = (vm | all_pad).view(B, 1, 1, K)

        out = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=attn_mask)
        return self.out(out.transpose(1, 2).reshape(B, Q, D))


class _CrossAttnLayerExp(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim, eps=1e-6)
        self.n2 = nn.LayerNorm(dim, eps=1e-6)
        self.n3 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _CrossAttnExp(dim, num_heads)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, q: Tensor, ctx: Tensor, valid_mask: Optional[Tensor] = None) -> Tensor:
        q = q + self.attn(self.n1(q), self.n2(ctx), valid_mask=valid_mask)
        return q + self.ff(self.n3(q))


class CrossAttentionNeckExp(nn.Module):
    def __init__(self, embed_dim: int, grid_size: int = 16, num_heads: int = 8, depth: int = 2) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.grid_size = int(grid_size)
        self.queries = nn.Parameter(torch.empty(1, grid_size * grid_size, embed_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.layers = nn.ModuleList([_CrossAttnLayerExp(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(
        self,
        patch_tokens: Tensor,
        positions: Optional[Tensor] = None,
        sizes: Optional[Tensor] = None,
    ) -> Tensor:
        B = patch_tokens.shape[0]
        G = self.grid_size
        valid_mask = (sizes > 0) if sizes is not None else None
        q = self.queries.expand(B, -1, -1)
        for layer in self.layers:
            q = layer(q, patch_tokens, valid_mask=valid_mask)
        return cast_to_autocast_dtype(self.norm(q)).permute(0, 2, 1).view(B, self.embed_dim, G, G)


class _SelfAttnExp(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, valid_mask: Optional[Tensor] = None) -> Tensor:
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        out = run_qkv_attention(qkv, valid_1d=valid_mask, dropout_p=0.0)
        return self.proj(out)


class _SHFBlockExp(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _SelfAttnExp(dim, num_heads)
        self.n2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: Tensor, valid_mask: Optional[Tensor] = None) -> Tensor:
        x = x + self.attn(self.n1(x), valid_mask=valid_mask)
        return x + self.mlp(self.n2(x))


class DinoSHFEncoderExp(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        patch_size: int = 16,
        img_size: int = 1024,
        in_chans: int = 3,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.img_size = int(img_size)
        self.patch_proj = nn.Linear(in_chans * patch_size * patch_size, embed_dim)
        self.pos_embed = SpatioStructuralPosEmbedExp(embed_dim, img_size=img_size)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        self.blocks = nn.ModuleList([_SHFBlockExp(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(
        self,
        patches: Tensor,
        positions: Tensor,
        sizes: Tensor,
    ) -> dict[str, Tensor]:
        B = patches.shape[0]
        x = self.patch_proj(patches.flatten(2)) + self.pos_embed(positions, sizes)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        valid_seq_mask = build_valid_seq_mask(sizes > 0, has_cls=True)
        for blk in self.blocks:
            x = blk(x, valid_mask=valid_seq_mask)
        x = cast_to_autocast_dtype(self.norm(x))
        return {
            "cls_token": x[:, 0],
            "patch_tokens": x[:, 1:],
            "positions": positions,
            "sizes": sizes,
        }


def _patchify_image_tensor_exp(
    tensor_01: Tensor,
    patchifier: _ExpImagePatchify,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Convert a [B, 3, H, W] float tensor in [0, 1] into ImageNet-normalized SHF tokens
    using GPU unfold (`base`) or CPU QuadTree coords + batched GPU `roi_align` (SHF).
    """
    B, C, H, W = tensor_01.shape
    device = tensor_01.device
    P = patchifier.patch_size

    if getattr(patchifier, "method", "bth") == "base":
        mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=device, dtype=tensor_01.dtype).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_DEFAULT_STD, device=device, dtype=tensor_01.dtype).view(1, 3, 1, 1)
        norm_img = (tensor_01 - mean) / std
        Hp, Wp = H // P, W // P
        N = Hp * Wp
        patches = (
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
        pos = torch.stack([(gx + 0.5) * P, (gy + 0.5) * P], dim=-1).reshape(1, N, 2).expand(B, N, 2)
        sizes = torch.full((B, N), float(P), device=device, dtype=torch.float32)
        return patches, pos, sizes

    imgs_u8 = (tensor_01.detach().cpu().permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    coords_l, sizes_l, pos_l = [], [], []
    for i in range(B):
        c_np, s_np, p_np, _, _ = patchifier(imgs_u8[i], return_patches=False)
        coords_l.append(torch.from_numpy(c_np))
        sizes_l.append(torch.from_numpy(s_np))
        pos_l.append(torch.from_numpy(p_np))

    coords_t = torch.stack(coords_l, dim=0).to(device)
    sizes_t = torch.stack(sizes_l, dim=0).to(device)
    pos_t = torch.stack(pos_l, dim=0).to(device)
    patches_t, _ = extract_shf_patches_from_image(
        images=tensor_01,
        coords=coords_t,
        patch_size=P,
        imagenet_norm=True,
        masks=None,
    )
    return patches_t, pos_t, sizes_t


class SHFBackboneExp(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        patch_size: int = 16,
        img_size: int = 1024,
        fixed_length: int = 1228,
        grid_size: int = 64,
        neck_type: str = "scatter",
        method: str = "bth",
        invert: Optional[bool] = None,
        fixed_threshold: Optional[int] = None,
        score_mode: str = "density",
        continuous_saliency: bool = True,
        out_channels: int = 256,
        projector_scale: Optional[list[str]] = None,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.img_size = int(img_size)
        self.fixed_length = int(fixed_length)

        self.encoder = DinoSHFEncoderExp(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            patch_size=patch_size,
            img_size=img_size,
        )

        if neck_type == "scatter":
            self.neck = ScatterLinearNeckExp(embed_dim, grid_size=grid_size, img_size=img_size)
        elif neck_type == "cross_attn":
            self.neck = CrossAttentionNeckExp(embed_dim, grid_size=grid_size, num_heads=num_heads)
        else:
            raise ValueError(f"Unknown neck_type: {neck_type!r}. Choose 'scatter' or 'cross_attn'.")

        scales = projector_scale or ["P3", "P4", "P5"]
        lvl2s = {"P3": 2.0, "P4": 1.0, "P5": 0.5, "P6": 0.25}
        self.projector = _SHFProjector(embed_dim, out_channels, [lvl2s[s] for s in scales])

        self.patchifier = _ExpImagePatchify(
            fixed_length=fixed_length,
            patch_size=patch_size,
            num_channels=3,
            is_train=False,
            method=method,
            invert=invert,
            fixed_threshold=fixed_threshold,
            score_mode=score_mode,
            continuous_saliency=continuous_saliency,
        )

    def forward(
        self,
        x: Optional[Tensor] = None,
        patches: Optional[Tensor] = None,
        positions: Optional[Tensor] = None,
        sizes: Optional[Tensor] = None,
    ) -> Tuple[list[NestedTensor], None]:
        if patches is not None and positions is not None and sizes is not None:
            enc = self.encoder(patches, positions, sizes)
            ref_dev = patches.device
        else:
            assert x is not None, "Either patches or full image x must be supplied"
            p_t, pos_t, sz_t = _patchify_image_tensor_exp(x, self.patchifier)
            enc = self.encoder(p_t, pos_t, sz_t)
            ref_dev = x.device

        spatial = self.neck(enc["patch_tokens"], enc["positions"], enc["sizes"])
        feats = self.projector([spatial])
        out = []
        for f in feats:
            m = torch.zeros((f.shape[0], f.shape[2], f.shape[3]), dtype=torch.bool, device=ref_dev)
            out.append(NestedTensor(f, m))
        return out, None


class RFDETRSegModelExp(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        patch_size: int = 16,
        img_size: int = 1024,
        fixed_length: int = 1228,
        grid_size: int = 64,
        neck_type: str = "scatter",
        method: str = "bth",
        invert: Optional[bool] = None,
        fixed_threshold: Optional[int] = None,
        score_mode: str = "density",
        continuous_saliency: bool = True,
        num_classes: int = 1,
        out_channels: int = 256,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.backbone = SHFBackboneExp(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            patch_size=patch_size,
            img_size=img_size,
            fixed_length=fixed_length,
            grid_size=grid_size,
            neck_type=neck_type,
            method=method,
            invert=invert,
            fixed_threshold=fixed_threshold,
            score_mode=score_mode,
            continuous_saliency=continuous_saliency,
            out_channels=out_channels,
            projector_scale=["P3", "P4", "P5"],
        )
        self.head = RFDETRSegHead(out_channels, num_classes)

    def forward(
        self,
        x: Optional[Tensor] = None,
        patches: Optional[Tensor] = None,
        positions: Optional[Tensor] = None,
        sizes: Optional[Tensor] = None,
        target_hw: Optional[Tuple[int, int]] = None,
    ) -> Tensor:
        feats_nested, _ = self.backbone(x, patches, positions, sizes)
        raw_feats = [nt.tensors for nt in feats_nested]
        hw = target_hw if target_hw is not None else (
            (int(x.shape[2]), int(x.shape[3])) if x is not None else (self.img_size, self.img_size)
        )
        return self.head(raw_feats, hw)


class RFDETRModelWrapperExp(nn.Module):
    """
    Accepts either pre-tokenized (`patches`, `positions`, `sizes` in pixel space)
    or raw [0, 1] `full_image`, returning pixel-space `{'logits': ..., 'pixel_space': True}`.
    """

    def __init__(self, model: RFDETRSegModelExp) -> None:
        super().__init__()
        self.model = model

    def forward(self, batch_dict: dict) -> dict:
        img = batch_dict.get("full_image")
        patches = batch_dict.get("patches")
        positions = batch_dict.get("positions")
        sizes = batch_dict.get("sizes")

        target_hw = (int(img.shape[2]), int(img.shape[3])) if img is not None else (self.model.img_size, self.model.img_size)
        if patches is not None and positions is not None and sizes is not None and patches.shape[1] > 1:
            logits = self.model(None, patches, positions, sizes, target_hw=target_hw)
        else:
            assert img is not None, "batch_dict must contain either valid patches or full_image"
            logits = self.model(img, target_hw=target_hw)

        return {"logits": logits, "pixel_space": True}


def build_rfdetr_optimizer_exp(
    model: nn.Module,
    lr: float = 1e-4,
    lr_backbone: float = 1e-5,
    weight_decay: float = 0.05,
) -> torch.optim.AdamW:
    bb_params, hd_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            bb_params.append(param)
        else:
            hd_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": hd_params, "lr": lr, "weight_decay": weight_decay},
        ]
    )


def build_rfdetr_model_exp(
    args,
    target_size: int,
    patch_size: int,
    device: torch.device,
    accelerator=None,
) -> RFDETRModelWrapperExp:
    method = getattr(args, "method", "bth")
    coverage = getattr(args, "coverage", 0.30)
    scale = getattr(args, "backbone_scale", "base")
    embed_dim, depth, num_heads = resolve_backbone_dims(
        scale=scale,
        embed_dim=getattr(args, "embed_dim", None),
        depth=getattr(args, "depth", None),
        num_heads=getattr(args, "num_heads", None),
    )

    if method == "base":
        fixed_length = (target_size // patch_size) ** 2
    else:
        raw = int((target_size * target_size * coverage) // (patch_size ** 2))
        fixed_length = snap_fixed_length(raw, min_length=16)

    neck_type = getattr(args, "neck_type", "scatter")
    grid_size = getattr(args, "grid_size", target_size // patch_size)
    invert = getattr(args, "inv", None)
    threshold = getattr(args, "texture_threshold", None)
    score_mode = getattr(args, "score_mode", "density")
    continuous_saliency = getattr(args, "continuous_saliency", True)
    num_classes = getattr(args, "num_classes", 1)

    if accelerator is None or getattr(accelerator, "is_main_process", True):
        print(
            f"[RF-DETR-Exp] Building RFDETRSegModelExp (scale={scale}, "
            f"embed_dim={embed_dim}, depth={depth}, num_heads={num_heads}, "
            f"fixed_length={fixed_length}, neck={neck_type}, grid={grid_size})."
        )

    seg_model = RFDETRSegModelExp(
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        patch_size=patch_size,
        img_size=target_size,
        fixed_length=fixed_length,
        grid_size=grid_size,
        neck_type=neck_type,
        method=method,
        invert=invert,
        fixed_threshold=threshold,
        score_mode=score_mode,
        continuous_saliency=continuous_saliency,
        num_classes=num_classes,
        out_channels=256,
    ).to(device)

    return RFDETRModelWrapperExp(seg_model).to(device)


RFDETRSegModel = RFDETRSegModelExp
RFDETRModelWrapper = RFDETRModelWrapperExp
build_rfdetr_model = build_rfdetr_model_exp
build_rfdetr_optimizer = build_rfdetr_optimizer_exp

