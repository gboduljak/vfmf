import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import einops
import torch
import torch.nn as nn

from models.convnext_isotropic_vae import ConvNeXtIsotropicVAE
from models.vae_output import VAEOutput

_EVAL_DIR = str(Path(__file__).resolve().parents[2] / "eval")
if _EVAL_DIR not in sys.path:
    sys.path.append(_EVAL_DIR)
from common import load_dinov2, load_stats


class DINORawVAE(nn.Module):
    def __init__(
        self,
        name: str,
        dinov2_variant: str,
        intermediate_layers: List[int],
        patch_size: int,
        feature_stats: Optional[Union[str, Path, Dict[str, torch.Tensor]]] = None,
        pretrained_dinov2: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.dino_v2 = load_dinov2(
            "dinov2_" + dinov2_variant,
            pretrained=pretrained_dinov2,
        )
        if intermediate_layers == [-1]:
            self.dino_v2.head = nn.Identity()
        self.dino_v2.eval()
        for param in self.dino_v2.parameters():
            param.requires_grad = False
        self.d_layers = intermediate_layers
        self.d_num_layers = len(self.d_layers)

        if feature_stats is not None:
            if isinstance(feature_stats, dict):
                mean, std = feature_stats["mean"], feature_stats["std"]
            else:
                mean, std = load_stats(feature_stats)
            self.feature_per_channel_mean = mean
            self.feature_per_channel_std = std
            self.epsilon = 1e-8
        else:
            self.feature_per_channel_mean = None
            self.feature_per_channel_std = None

        self.patch_size = patch_size
        if "convnext" not in name:
            raise ValueError(f"Unsupported VAE architecture {name!r}; expected convnext.")
        self.vae = ConvNeXtIsotropicVAE(**kwargs)

    def extract_features(self, x: torch.Tensor, reshape: bool = False) -> torch.Tensor:
        with torch.no_grad():
            if self.d_layers == [-1]:
                return self.dino_v2.forward_features(x)["x_norm_patchtokens"]
            x = self.dino_v2.get_intermediate_layers(
                x,
                n=self.d_layers,
                reshape=reshape,
            )
            return torch.cat(x, dim=-1) if self.d_num_layers > 1 else x[0]

    def feature_transform(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.feature_per_channel_mean.view((1, 1, -1)).to(x.device)
        std = self.feature_per_channel_std.view((1, 1, -1)).to(x.device) + self.epsilon
        return (x - mean) / std

    def feature_inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.feature_per_channel_mean.view((1, 1, -1)).to(x.device)
        std = self.feature_per_channel_std.view((1, 1, -1)).to(x.device) + self.epsilon
        return x * std + mean

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        x = x.flatten(end_dim=1)
        x = self.extract_features(x)
        if self.feature_per_channel_mean is not None:
            x = self.feature_transform(x)
        x = einops.rearrange(
            x,
            "b (h w) c -> b h w c",
            h=H // self.patch_size,
            w=W // self.patch_size,
        )
        return x.unflatten(dim=0, sizes=(B, T))

    def postprocess(self, x: torch.Tensor) -> torch.Tensor:
        if self.feature_per_channel_mean is not None:
            x = self.feature_inverse_transform(x)
        return x

    def encode(self, f: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        B, T, H, W, _ = f.shape
        x = einops.rearrange(f, "b t h w c -> (b t) (h w) c")
        if self.feature_per_channel_mean is not None:
            x = self.feature_transform(x)
        x = einops.rearrange(x, "b (h w) c -> b h w c", h=H, w=W)
        out = self.vae(x, deterministic=deterministic)
        return einops.rearrange(out.latents, "(b t) h w c -> b t h w c", b=B, t=T)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        B, *_ = z.shape
        z = einops.rearrange(z, "b t h w c -> (b t) h w c")
        f = self.vae.decode(z)
        if self.feature_per_channel_mean is not None:
            f = self.feature_inverse_transform(f)
        return einops.rearrange(f, "(b t) h w c -> b t h w c", b=B)

    def forward(self, x: torch.Tensor, deterministic: bool = False) -> VAEOutput:
        f = self.preprocess(x)
        f = einops.rearrange(f, "b t h w c -> (b t) h w c")
        return self.vae(f, deterministic=deterministic)
