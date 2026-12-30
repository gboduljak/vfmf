import sys
from pathlib import Path
from typing import Tuple

import einops
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from safetensors.torch import load_file

from models.dino_foresight_dit import MaskTransformer
from models.vae.dino_raw_vae import DINORawVAE

_EVAL_DIR = str(Path(__file__).resolve().parents[2] / "eval")
if _EVAL_DIR not in sys.path:
    sys.path.append(_EVAL_DIR)
from common import load_stats


class AutoregressiveDINOForesightLatent(nn.Module):
    def __init__(
        self,
        sequence_length: int,
        img_size: Tuple[int, int],
        patch_size: int,
        separable_attention: bool,
        separable_window_size: int,
        hidden_dim: int,
        heads: int,
        layers: int,
        dropout: float,
        vae: OmegaConf,
    ):
        super().__init__()
        shape = (
            sequence_length,
            img_size[0] // patch_size,
            img_size[1] // patch_size,
        )
        self.patch_size = patch_size
        self.sequence_length = sequence_length

        vae_model_cfg = vae["model"] if isinstance(vae, dict) else vae.model
        ckpt_path = vae.get("ckpt_path") if isinstance(vae, dict) else getattr(vae, "ckpt_path", None)
        latent_stats_path = (
            vae.get("latent_dist_stats_path")
            if isinstance(vae, dict)
            else getattr(vae, "latent_dist_stats_path", None)
        )

        self.vae = DINORawVAE(**vae_model_cfg)
        if ckpt_path is not None:
            p = Path(ckpt_path)
            if p.suffix == ".safetensors":
                sd = load_file(str(p), device="cpu")
            else:
                ckpt = torch.load(p, map_location="cpu", weights_only=True)
                sd = ckpt["model_state_dict"]
            self.vae.load_state_dict(sd)
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad = False

        if latent_stats_path is not None:
            mean, std = load_stats(latent_stats_path)
        else:
            latent_channels = vae_model_cfg["latent_channels"]
            mean = torch.zeros(latent_channels, dtype=torch.float32)
            std = torch.ones(latent_channels, dtype=torch.float32)
        self.register_buffer("latent_dist_mean", mean)
        self.register_buffer("latent_dist_std", std)
        self.embedding_dim = int(self.latent_dist_mean.shape[0])

        self.transformer = MaskTransformer(
            shape=shape,
            embedding_dim=self.embedding_dim,
            hidden_dim=hidden_dim,
            depth=layers,
            heads=heads,
            mlp_dim=4 * hidden_dim,
            dropout=dropout,
            separable_attention=separable_attention,
            separable_window_size=separable_window_size,
        )

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        b, t, *_ = x.shape
        z = self.vae(x, deterministic=False).latents
        z = einops.rearrange(z, "(b t) h w c -> b t h w c", b=b, t=t)
        mean = einops.repeat(self.latent_dist_mean.to(z.dtype), "c -> () () () () c")
        std = einops.repeat(self.latent_dist_std.to(z.dtype), "c -> () () () () c")
        return (z - mean) / std

    @torch.no_grad()
    def encode_latents(self, f: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """Encode DINOv2 features [b, t, h, w, 3072] to normalized latents without running VAE decode."""
        b = f.shape[0]
        q = self.vae.vae.encode(self.vae.preprocess_features(f).flatten(0, 1))
        z = q.mode() if deterministic else q.sample()
        z = einops.rearrange(z, "(b t) h w c -> b t h w c", b=b)
        mean = self.latent_dist_mean.to(f.dtype)
        std = self.latent_dist_std.to(f.dtype)
        return (z - mean) / std

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        b, t, *_ = z.shape
        mean = einops.repeat(self.latent_dist_mean.to(z.dtype), "c -> () () () () c")
        std = einops.repeat(self.latent_dist_std.to(z.dtype), "c -> () () () () c")
        z = z * std + mean
        z = einops.rearrange(z, "b t h w c -> (b t) h w c")
        f_norm = self.vae.vae.decode(z)
        f = self.vae.postprocess(f_norm)
        return einops.rearrange(f, "(b t) h w c -> b t h w c", b=b, t=t)

    def forward(self, z_ctx: torch.Tensor, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        _, t_future, h, w, _ = z_t.shape
        z = torch.cat([z_ctx, z_t], dim=1)
        v = self.transformer(z, t)
        v = einops.rearrange(v, "b (t h w) d -> b t h w d", h=h, w=w)
        return v[:, -t_future:, ...]
