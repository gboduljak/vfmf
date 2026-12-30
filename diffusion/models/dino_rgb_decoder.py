import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

import einops
import torch
import torch.nn as nn

from models.rgb.attention_masked import AddBroadcastPosEmbed, Transformer
from models.rgb.dpt_head import DPTHead

_EVAL_DIR = str(Path(__file__).resolve().parents[2] / "eval")
if _EVAL_DIR not in sys.path:
    sys.path.append(_EVAL_DIR)
from common import load_stats


class DINORGBDecoder(nn.Module):
    """Decodes DINOv2 multi-layer patch features back to RGB images."""

    def __init__(
        self,
        decoder_intermediate_layers: List[int],
        resolution: Tuple[int, int],
        patch_size: int,
        num_layers: int,
        heads: int,
        input_dim: int,
        hidden_dim: int,
        mlp_dim: int,
        dropout: float,
        use_qk_norm: bool,
        shape: List[int],
        num_registers: int,
        feature_stats: Optional[Union[str, Path]] = None,
    ):
        super().__init__()
        self.height, self.width = resolution
        self.patch_size = patch_size

        if feature_stats is not None:
            mean, std = load_stats(feature_stats)
            self.feature_per_channel_mean = mean
            self.feature_per_channel_std = std
            self.epsilon = 1e-8
        else:
            self.feature_per_channel_mean = None
            self.feature_per_channel_std = None

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.in_proj.weight.data.normal_(std=0.02)
        self.decoder_pos_enc = AddBroadcastPosEmbed(shape=shape, embd_dim=hidden_dim)
        self.decoder_backbone = Transformer(
            dim=hidden_dim,
            depth=num_layers,
            heads=heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            use_qk_norm=use_qk_norm,
            num_registers=num_registers,
        )
        self.dpt = DPTHead(
            dim_in=hidden_dim,
            output_dim=4,
            activation="linear",
            intermediate_layer_idx=decoder_intermediate_layers,
        )

    def feature_transform(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.feature_per_channel_mean.view((1, 1, -1)).to(x.device)
        std = self.feature_per_channel_std.view((1, 1, -1)).to(x.device) + self.epsilon
        return (x - mean) / std

    @torch.no_grad()
    def decode(self, f: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Decode raw DINO features [b, t, h, w, c] -> RGB tensor [b, t, 3, H, W]."""
        b, t, *_ = f.shape
        if normalize and self.feature_per_channel_mean is not None:
            f = self.feature_transform(f)
        h = self.in_proj(f)
        h = einops.rearrange(h, "b t h w d -> (b t) h w d")
        h = self.decoder_pos_enc(h)
        h = einops.rearrange(h, "(b t) h w d -> b t h w d", b=b)
        h = einops.rearrange(h, "b t h w c -> (b t) (h w) c")
        hs = self.decoder_backbone(h, return_intermediate_layers=True)
        hs = [einops.repeat(layer_h, "b n d -> b t n d", t=t) for layer_h in hs]
        x_hat, *_ = self.dpt.forward(
            aggregated_tokens_list=hs,
            images=torch.zeros((b, t, 3, self.height, self.width), device=f.device),
            patch_start_idx=self.decoder_backbone.num_registers,
        )
        return einops.rearrange(x_hat, "b t h w c -> b t c h w")
