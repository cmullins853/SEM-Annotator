"""
DINO / DINOv3 SHF Backbone (shf_exp protocol).

Key features:
  1. Proper `img_size` normalization into Fourier + log-scale `SpatioStructuralPosEmbedExp`.
  2. Key-padding attention masks (`build_valid_seq_mask`) and `run_qkv_attention`
     (`flash_attn` primary, PyTorch SDPA fallback).
  3. Lightweight presets (`light`, `small`, `base`) and optional `PatchSpatialDecoder`
     via `GDTModelWrapperExp`.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
from torch import Tensor

from ml.model.vit import (
    GDTModelWrapperExp,
    SpatioStructuralPosEmbedExp,
    build_valid_seq_mask,
    resolve_backbone_dims,
    run_qkv_attention,
)

logger = logging.getLogger(__name__)


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class SelfAttention(nn.Module):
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
        self.attn_drop_p = attn_drop
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: Tensor, valid_mask: Optional[Tensor] = None) -> Tensor:
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        out = run_qkv_attention(
            qkv,
            valid_1d=valid_mask,
            dropout_p=self.attn_drop_p if self.training else 0.0,
        )
        return self.proj_drop(self.proj(out))


class SHFBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        layerscale_init: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = SelfAttention(
            dim,
            num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * ffn_ratio), drop=drop)

        if layerscale_init is not None:
            self.ls1 = nn.Parameter(layerscale_init * torch.ones(dim))
            self.ls2 = nn.Parameter(layerscale_init * torch.ones(dim))
        else:
            self.ls1 = self.ls2 = None

    def forward(self, x: Tensor, valid_mask: Optional[Tensor] = None) -> Tensor:
        attn_out = self.attn(self.norm1(x), valid_mask=valid_mask)
        if self.ls1 is not None:
            attn_out = self.ls1 * attn_out
        x = x + attn_out

        mlp_out = self.mlp(self.norm2(x))
        if self.ls2 is not None:
            mlp_out = self.ls2 * mlp_out
        return x + mlp_out


class DinoSHFBackboneExp(nn.Module):
    """DINO SHF backbone with proper img_size normalization and key-padding masks."""

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        patch_size: int = 16,
        img_size: int = 1024,
        in_chans: int = 3,
        qkv_bias: bool = True,
        layerscale_init: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.patch_size = int(patch_size)
        self.img_size = int(img_size)

        in_dim = in_chans * patch_size * patch_size
        self.patch_proj = nn.Linear(in_dim, embed_dim)
        self.pos_embed = SpatioStructuralPosEmbedExp(embed_dim, img_size=img_size)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))

        self.blocks = nn.ModuleList([
            SHFBlock(
                dim=embed_dim,
                num_heads=num_heads,
                ffn_ratio=ffn_ratio,
                qkv_bias=qkv_bias,
                layerscale_init=layerscale_init,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def load_pretrained(
        self,
        source: str,
        source_type: str = "hub",
        strict: bool = False,
    ) -> None:
        if str(source).lower() == "auto":
            source = "dinov2_vitb14" if self.embed_dim == 768 else "dinov2_vits14"
            source_type = "hub"

        if source_type == "hub":
            hub_dir = torch.hub.get_dir()
            ckpt_candidates = [
                os.path.join(hub_dir, "checkpoints", f"{source}_pretrain.pth"),
                os.path.join(hub_dir, "checkpoints", f"{source}.pth"),
                os.path.join(hub_dir, f"{source}_pretrain.pth"),
                os.path.join(hub_dir, f"{source}.pth"),
            ]
            local_ckpt = next((p for p in ckpt_candidates if os.path.exists(p)), None)
            if local_ckpt is not None:
                logger.info(f"Loading DINO weights from local hub cache: {local_ckpt}")
                src_sd = torch.load(local_ckpt, map_location="cpu")
                src_sd = src_sd.get("model", src_sd.get("state_dict", src_sd))
            else:
                cached_repo = os.path.join(hub_dir, "facebookresearch_dinov2_main")
                try:
                    if os.path.isdir(cached_repo):
                        pretrained = torch.hub.load(cached_repo, source, source="local", pretrained=True)
                    else:
                        pretrained = torch.hub.load("facebookresearch/dinov2", source, pretrained=True)
                    src_sd = pretrained.state_dict()
                except Exception as exc:
                    print(
                        f"[Warning][DINO-Exp] Could not download '{source}' ({exc}). "
                        "On offline compute nodes, either omit --pretrained, place "
                        f"'{source}_pretrain.pth' in '{os.path.join(hub_dir, 'checkpoints')}', "
                        "or pass `--pretrained /path/to/weights.pth`. Continuing from scratch."
                    )
                    return
        elif source_type == "hf":
            from transformers import AutoModel

            try:
                src_sd = AutoModel.from_pretrained(source, local_files_only=True).state_dict()
            except Exception:
                try:
                    src_sd = AutoModel.from_pretrained(source).state_dict()
                except Exception as exc:
                    print(f"[Warning][DINO-Exp] Could not load HF model '{source}' ({exc}). Continuing from scratch.")
                    return
        elif source_type == "local":
            src_sd = torch.load(source, map_location="cpu")
            src_sd = src_sd.get("model", src_sd.get("state_dict", src_sd))
        else:
            raise ValueError(f"Unknown source_type: '{source_type}'")

        skip_prefixes = (
            "patch_embed.",
            "rope_embed.",
            "pos_embed",
            "mask_token",
            "storage_tokens",
            "head.",
            "local_cls_norm.",
            "cls_norm.",
        )
        remap = {"embeddings.cls_token": "cls_token"}
        model_sd = self.state_dict()
        filtered = {}
        for k, v in src_sd.items():
            k = remap.get(k, k)
            if any(k.startswith(pfx) for pfx in skip_prefixes):
                continue
            if k in model_sd and model_sd[k].shape == v.shape:
                filtered[k] = v

        missing, unexpected = self.load_state_dict(filtered, strict=strict)
        logger.info(f"DINO pretrained load complete. Missing: {len(missing)}, Unexpected: {len(unexpected)}")

    def forward_features(self, batch: Union[dict, Any]) -> Dict[str, Tensor]:
        patches = batch["patches"]
        positions = batch["positions"]
        sizes = batch["sizes"]
        coords = batch.get("coords")

        B = patches.shape[0]
        x = self.patch_proj(patches.flatten(2))
        x = x + self.pos_embed(positions, sizes)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        valid_seq_mask = build_valid_seq_mask(sizes > 0, has_cls=True)
        for blk in self.blocks:
            x = blk(x, valid_mask=valid_seq_mask)

        x = self.norm(x)
        return {
            "cls_token": x[:, 0],
            "patch_tokens": x[:, 1:],
            "positions": positions,
            "sizes": sizes,
            "coords": coords,
        }

    def forward(self, batch: Union[dict, Any]) -> Dict[str, Tensor]:
        return self.forward_features(batch)


def build_dino_optimizer(
    model: nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 0.05,
    layer_lr_decay: float = 0.9,
) -> torch.optim.AdamW:
    backbone = model.encoder if hasattr(model, "encoder") else (model.backbone if hasattr(model, "backbone") else model)
    depth = getattr(backbone, "depth", 12)
    no_decay = {"bias", "norm", "cls_token", "pos_embed"}
    param_groups = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        layer_idx = depth
        if "blocks." in name:
            try:
                layer_idx = int(name.split("blocks.")[1].split(".")[0])
            except (IndexError, ValueError):
                layer_idx = depth
        elif any(token in name for token in ("patch_proj", "pos_embed", "cls_token")):
            layer_idx = 0

        lr_scale = layer_lr_decay ** (depth - layer_idx)
        group_lr = lr * lr_scale
        group_wd = 0.0 if any(token in name for token in no_decay) else weight_decay
        param_groups.append({"params": [param], "lr": group_lr, "weight_decay": group_wd, "name": name})

    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999))


def build_dino_model_exp(
    args,
    target_size: int,
    patch_size: int,
    device: torch.device,
    accelerator=None,
) -> GDTModelWrapperExp:
    scale = getattr(args, "backbone_scale", "base")
    pretrained_path = getattr(args, "pretrained", None)
    if pretrained_path and scale not in ("small", "base"):
        scale = "small"
    embed_dim, depth, num_heads = resolve_backbone_dims(
        scale=scale,
        embed_dim=getattr(args, "embed_dim", None),
        depth=getattr(args, "depth", None),
        num_heads=getattr(args, "num_heads", None),
    )
    if pretrained_path and scale == "small" and getattr(args, "depth", None) is None:
        depth = 12

    is_main = accelerator.is_main_process if accelerator else True
    if is_main:
        print(
            f"[DINO-Exp] DinoSHFBackboneExp (embed_dim={embed_dim}, depth={depth}, "
            f"num_heads={num_heads}, img_size={target_size}, patch_size={patch_size})."
        )

    backbone = DinoSHFBackboneExp(
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        patch_size=patch_size,
        img_size=target_size,
    ).to(device)

    if pretrained_path:
        if str(pretrained_path).lower() == "auto" or pretrained_path is True:
            source = "dinov2_vitb14" if embed_dim == 768 else "dinov2_vits14"
            load_type = "hub"
        elif isinstance(pretrained_path, str) and "dinov2" in pretrained_path.lower() and "/" not in pretrained_path:
            source = pretrained_path
            load_type = "hub"
        else:
            load_type = "local" if os.path.exists(str(pretrained_path)) else "hf"
            source = str(pretrained_path)
        backbone.load_pretrained(source, source_type=load_type)

    return GDTModelWrapperExp(
        encoder=backbone,
        patch_size=patch_size,
        img_size=target_size,
        num_classes=getattr(args, "num_classes", 1),
        spatial_decoder=getattr(args, "spatial_decoder", True),
    ).to(device)


DinoSHFBackbone = DinoSHFBackboneExp
build_dino_model = build_dino_model_exp

