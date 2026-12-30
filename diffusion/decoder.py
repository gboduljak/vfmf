from pathlib import Path
from typing import List, Tuple, TypedDict, Union

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from models.dpt import DPTHead


class DiscreteModality(TypedDict):
    logits: torch.Tensor
    labels: torch.Tensor


class ContinuousModality(TypedDict):
    preds: torch.Tensor


class Modalities(TypedDict):
    segm: DiscreteModality
    depth: DiscreteModality
    surface_normals: ContinuousModality


def _load_head_state(head_ckpt: Union[str, Path]) -> dict[str, torch.Tensor]:
    p = Path(head_ckpt)
    if p.suffix == ".safetensors":
        raw = load_file(str(p), device="cpu")
    else:
        raw = torch.load(p, map_location="cpu", weights_only=False)["state_dict"]
    return {k.replace("head.", ""): v for k, v in raw.items()}


class ModalityDecoder(nn.Module):
    def __init__(
        self,
        image_size: Tuple[int, int],
        resize_size: Tuple[int, int],
        num_classes: int,
        embed_dim: int,
        dpt_num_features: int,
        dpt_use_bn: bool,
        dpt_out_channels: List[int],
        dpt_layers: List[int],
        dpt_use_clstoken: bool,
        head_ckpt: Union[str, Path],
    ) -> None:
        super().__init__()
        self.dpt_layers = dpt_layers
        self.embed_dim = embed_dim
        self.head = DPTHead(
            nclass=num_classes,
            in_channels=embed_dim,
            features=dpt_num_features,
            use_bn=dpt_use_bn,
            out_channels=dpt_out_channels,
            use_clstoken=dpt_use_clstoken,
        )
        self.head.load_state_dict(_load_head_state(head_ckpt))
        for param in self.head.scratch.refinenet4.resConfUnit1.parameters():
            param.requires_grad = False
        self.head.eval()
        self.image_size = image_size
        self.resize_size = resize_size
        self.patch_size = 14
        self.patch_h = image_size[0] // self.patch_size
        self.patch_w = image_size[1] // self.patch_size

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = einops.rearrange(x, "b t h w d -> (b t) (h w) d")
        x = [
            x[..., i * self.embed_dim : (i + 1) * self.embed_dim]
            for i in range(len(self.dpt_layers))
        ]
        x = self.head(x, self.patch_h, self.patch_w)
        x = F.interpolate(x, size=self.resize_size, mode="bicubic", align_corners=False)
        return einops.rearrange(x, "(b t) c h w -> b t c h w", b=b)


class ModalitiesDecoder(nn.Module):
    def __init__(
        self,
        segm_ckpt: Union[str, Path],
        depth_ckpt: Union[str, Path],
        normals_ckpt: Union[str, Path],
        image_size: Tuple[int, int],
        resize_size: Tuple[int, int],
        embed_dim: int,
        dpt_num_features: int,
        dpt_use_bn: bool,
        dpt_out_channels: List[int],
        dpt_layers: List[int],
        dpt_use_clstoken: bool,
        num_segm_classes: int,
    ):
        super().__init__()
        self.segm_decoder = ModalityDecoder(
            image_size,
            resize_size,
            num_classes=num_segm_classes,
            embed_dim=embed_dim,
            dpt_num_features=dpt_num_features,
            dpt_use_bn=dpt_use_bn,
            dpt_out_channels=dpt_out_channels,
            dpt_layers=dpt_layers,
            dpt_use_clstoken=dpt_use_clstoken,
            head_ckpt=segm_ckpt,
        )
        self.depth_decoder = ModalityDecoder(
            image_size,
            resize_size,
            num_classes=256,
            embed_dim=embed_dim,
            dpt_num_features=dpt_num_features,
            dpt_use_bn=dpt_use_bn,
            dpt_out_channels=dpt_out_channels,
            dpt_layers=dpt_layers,
            dpt_use_clstoken=dpt_use_clstoken,
            head_ckpt=depth_ckpt,
        )
        self.normals_decoder = ModalityDecoder(
            image_size,
            resize_size,
            num_classes=3,
            embed_dim=embed_dim,
            dpt_num_features=dpt_num_features,
            dpt_use_bn=dpt_use_bn,
            dpt_out_channels=dpt_out_channels,
            dpt_layers=dpt_layers,
            dpt_use_clstoken=dpt_use_clstoken,
            head_ckpt=normals_ckpt,
        )

    def forward(self, f: torch.Tensor) -> Modalities:
        segm_logits = self.segm_decoder(f)
        segm_preds = torch.argmax(segm_logits, dim=2).byte()
        depth_logits = self.depth_decoder(f)
        depth_preds = torch.argmax(depth_logits, dim=2).byte()
        normals_preds = F.normalize(self.normals_decoder(f), dim=2, p=2)
        return Modalities(
            segm=DiscreteModality(logits=segm_logits.cpu(), labels=segm_preds.cpu()),
            depth=DiscreteModality(logits=depth_logits.cpu(), labels=depth_preds.cpu()),
            surface_normals=ContinuousModality(preds=normals_preds.cpu()),
        )
