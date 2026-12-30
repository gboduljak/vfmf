#!/usr/bin/env python3
"""Precompute VAE latents for ReDi-preprocessed ImageNet shards.

Usage:
    CONFIG_NAME=imagenet.yaml python precompute_latents.py \
        +input_dir=/path/to/imagenet/train/images/shard_000 \
        +ckpt_path=/path/to/vae/checkpoints/best.pt \
        +batch_size=256 +device=cuda:0
"""
import os
from functools import partial
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose

from models.dino_raw_vae import DINORawVAE
from recipe import load_frames
from seed import seed_everything, worker_init_function
from transforms import transform_train

CONFIG_PATH = os.environ.get("CONFIG_PATH", str(Path(__file__).resolve().parent / "configs"))
CONFIG_NAME = os.environ.get("CONFIG_NAME", "imagenet.yaml")


class PrecompDataset(Dataset):
    def __init__(self, shard_path: Path, transform=None):
        super().__init__()
        self.shard_path = shard_path
        self.image_paths = sorted(p for p in shard_path.iterdir() if p.name.endswith(".png"))
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img_index = img_path.stem.split("img")[-1]
        if self.transform:
            return self.transform([img_path]), self.shard_path.stem, img_index
        return [img_path], self.shard_path.stem, img_index


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig):
    shard_path = Path(cfg.input_dir)
    out_path = shard_path.parent.parent / cfg.name / shard_path.stem
    out_path.mkdir(exist_ok=True, parents=True)
    seed_everything(cfg.training.seed)

    device = cfg.get("device", "cuda:0")
    batch_size = int(cfg.get("batch_size", 256))

    vae = DINORawVAE(**cfg.model)
    ckpt_path = Path(cfg.ckpt_path)
    if ckpt_path.suffix == ".safetensors":
        sd = load_file(str(ckpt_path), device="cpu")
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = ckpt["model_state_dict"]
    vae.load_state_dict(sd, strict=True)
    vae = vae.to(device).eval()

    val_transform = Compose([load_frames(), transform_train(**cfg.transforms.validation)])
    dataset = PrecompDataset(shard_path, val_transform)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=cfg.training.num_workers,
        worker_init_fn=partial(worker_init_function, global_rank=0),
        prefetch_factor=2 if cfg.training.num_workers > 0 else None,
    )

    deterministic = cfg.objective == "AE"
    latents = []
    for rgb, _, indices in dataloader:
        with torch.inference_mode():
            out = vae(rgb.to(device), deterministic=deterministic)
            latent_mean = out.latent_dist.mean
            latent_std = out.latent_dist.std
            latents.append(out.latents)

        for mean, std, index in zip(latent_mean, latent_std, indices):
            np.savez(
                out_path / f"feats-mean-std-{index}.npz",
                mean=mean.cpu().numpy(),
                std=std.cpu().numpy(),
            )

    latents = torch.cat(latents, dim=0)
    np.savez(
        shard_path.parent.parent / cfg.name / f"{shard_path.stem}_stats.npz",
        mean=latents.mean(dim=[0, 1, 2]).detach().cpu().numpy(),
        std=latents.std(dim=[0, 1, 2]).detach().cpu().numpy(),
        size=latents.shape[0],
    )
    print(f"Precomputed {latents.shape[0]} latents into {out_path}")


if __name__ == "__main__":
    main()
