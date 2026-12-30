#!/usr/bin/env python3
"""Compute per-channel DINOv2 feature stats or VAE latent stats for training.

Usage:
    # Stage 1 prerequisite: DINOv2 feature mean/std
    python compute_stats.py --dataset cityscapes --mode dino
    python compute_stats.py --dataset kubric --mode dino
    python compute_stats.py --dataset imagenet --mode dino

    # Stage 2 prerequisite: VAE latent mean/std (using a trained VAE checkpoint)
    python compute_stats.py --dataset cityscapes --mode latent --vae-ckpt ../outputs/vae/cityscapes/.../best.pt
    python compute_stats.py --dataset kubric --mode latent --vae-ckpt ../outputs/vae/kubric/.../best.pt
"""
import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from torchvision.transforms import Compose

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vae"), str(ROOT / "eval")]

from common import DATA, WEIGHTS, load_dinov2
from datasets.cityscapes import CityscapesFrameDataset
from datasets.ilsvrc import ILSVRC
from datasets.kubric import KubricDataset
from models.dino_raw_vae import DINORawVAE
from recipe import load_frames, sample_frame
from transforms import transform_train

DATASET_SPECS = {
    "cityscapes": dict(
        size=(224, 448),
        layers=[2, 5, 8, 11],
        input_dim=3072,
        latent_channels=16,
        depth=36,
        dim=1024,
        vae_name="raw_convnext_isotropic_large",
    ),
    "kubric": dict(
        size=(224, 224),
        layers=[2, 5, 8, 11],
        input_dim=3072,
        latent_channels=16,
        depth=18,
        dim=768,
        vae_name="raw_convnext_isotropic_base",
    ),
    "imagenet": dict(
        size=(224, 224),
        layers=[-1],
        input_dim=768,
        latent_channels=8,
        depth=18,
        dim=768,
        vae_name="raw_convnext_isotropic_base",
    ),
}


def build_dataset(dataset: str, data_root: Path | None, split: str, size: tuple[int, int]):
    tfm = Compose([
        sample_frame(),
        load_frames(),
        transform_train(resize_size=size, random_horizontal_flip=False, random_crop=False, dinov2=True),
    ])
    if dataset == "cityscapes":
        root = str(data_root or (DATA / "cityscapes"))
        return CityscapesFrameDataset(root, split=split, transform=tfm)
    if dataset == "kubric":
        root = str(data_root or (DATA / "google_kubric"))
        return KubricDataset(root, split=split, suite="movi_a", original_resolution=256, transform=tfm)
    root = str(data_root or (DATA / "imagenet"))
    return ILSVRC(root, split=split, transform=tfm)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASET_SPECS), required=True)
    parser.add_argument("--mode", choices=["dino", "latent"], required=True)
    parser.add_argument("--data-root", type=Path, default=None, help="override dataset root directory")
    parser.add_argument("--split", default="train", help="dataset split (default: train)")
    parser.add_argument("--feature-stats", type=Path, default=None, help="DINO feature stats (for --mode latent)")
    parser.add_argument("--vae-ckpt", type=Path, default=None, help="trained VAE checkpoint (.pt or .safetensors)")
    parser.add_argument("--out", type=Path, default=None, help="output .safetensors path")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=None, help="optional cap on batches")
    args = parser.parse_args()

    spec = DATASET_SPECS[args.dataset]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_dataset(args.dataset, args.data_root, args.split, spec["size"])
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    if args.mode == "dino":
        dino = load_dinov2("dinov2_vitb14_reg", pretrained=True).to(device).eval()
        layers = spec["layers"]
        if layers == [-1]:
            dino.head = torch.nn.Identity()
        out_path = args.out or (WEIGHTS / "stats" / args.dataset / "dino_features.safetensors")
        channels = spec["input_dim"]
    else:
        if args.vae_ckpt is None:
            raise SystemExit("--vae-ckpt is required when --mode latent")
        feat_stats = args.feature_stats or (WEIGHTS / "stats" / args.dataset / "dino_features.safetensors")
        hw = [spec["size"][0] // 14, spec["size"][1] // 14]
        vae = DINORawVAE(
            name=spec["vae_name"],
            dinov2_variant="vitb14_reg",
            intermediate_layers=spec["layers"],
            patch_size=14,
            feature_stats=str(feat_stats),
            input_dim=spec["input_dim"],
            depth=spec["depth"],
            dim=spec["dim"],
            latent_channels=spec["latent_channels"],
            drop_path_rate=0,
            layer_scale_init_value=0,
            shape=hw,
            beta=0.01,
        )
        if args.vae_ckpt.suffix == ".safetensors":
            sd = load_file(str(args.vae_ckpt), device="cpu")
        else:
            ckpt = torch.load(args.vae_ckpt, map_location="cpu", weights_only=True)
            sd = ckpt["model_state_dict"]
        vae.load_state_dict(sd, strict=True)
        vae = vae.to(device).eval()
        out_path = args.out or (WEIGHTS / "stats" / args.dataset / "vae_latents.safetensors")
        channels = spec["latent_channels"]

    total_count = 0
    sum_x = torch.zeros(channels, dtype=torch.float64, device=device)
    sum_x2 = torch.zeros(channels, dtype=torch.float64, device=device)

    for step, (rgb, *_) in enumerate(loader):
        if args.max_batches is not None and step >= args.max_batches:
            break
        rgb = rgb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if args.mode == "dino":
                x = rgb.flatten(end_dim=1)
                if spec["layers"] == [-1]:
                    feat = dino.forward_features(x)["x_norm_patchtokens"]
                else:
                    feat = torch.cat(dino.get_intermediate_layers(x, n=spec["layers"]), dim=-1)
                flat = feat.reshape(-1, channels).to(torch.float64)
            else:
                out = vae(rgb, deterministic=False)
                flat = out.latents.reshape(-1, channels).to(torch.float64)

        sum_x += flat.sum(dim=0)
        sum_x2 += (flat * flat).sum(dim=0)
        total_count += flat.shape[0]

    mean = (sum_x / total_count).to(torch.float32).cpu()
    var = (sum_x2 / total_count - mean.to(torch.float64).to(device) ** 2).clamp_min(0.0)
    std = torch.sqrt(var).to(torch.float32).cpu()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"mean": mean, "std": std}, str(out_path))
    print(f"Saved {args.mode} stats ({channels} ch, {total_count} tokens) to {out_path}")


if __name__ == "__main__":
    main()
