#!/usr/bin/env python3
"""Evaluate VAE (16) feature reconstruction on Cityscapes and Kubric.

Usage:
    python eval/eval_reconstruction.py --dataset cityscapes
    python eval/eval_reconstruction.py --dataset kubric
    python eval/eval_reconstruction.py --dataset cityscapes --report-only
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "diffusion")]

from common import DATA, RESULTS, load_dinov2, load_weights
from models.dpt import DPTHead
from models.vae.convnext_isotropic_vae import ConvNeXtIsotropicVAE

SEED = 123
MODALITIES = ("segmentation", "depth", "normals")

CONFIGS = {
    "cityscapes": dict(
        size=(224, 448),
        classes=19,
        ranks=8,
        batch_size=16,
        vae_ckpt="vae/cityscapes/convnext_l_beta0.01.safetensors",
        vae_arch=dict(depth=36, dim=1024),
    ),
    "kubric": dict(
        size=(224, 224),
        classes=2,
        ranks=4,
        batch_size=32,
        vae_ckpt="vae/kubric/convnext_b_beta0.01.safetensors",
        vae_arch=dict(depth=18, dim=768),
    ),
}


class ReconDataset(torch.utils.data.Dataset):
    """Validation frames and nearest-resized ground truth for reconstruction evaluation."""

    def __init__(self, dataset: str, size: tuple[int, int]):
        self.dataset = dataset
        self.size = list(size)
        order_file = Path(__file__).resolve().parent / "val_orders" / f"{dataset}_val_order.txt"
        names = order_file.read_text().split()
        if dataset == "cityscapes":
            self.root = DATA / "cityscapes"
            self.items = names
        else:
            self.root = DATA / "google_kubric/movi_a/256x256/validation"
            self.items = [f"{s}/{i:03d}" for s in names for i in range(24)]
            self.depth_range = {
                s: yaml.safe_load((self.root / s / "metadata.yaml").read_text())["depth_range"]
                for s in names
            }

    def __len__(self) -> int:
        return len(self.items)

    def _label(self, item: str, modality: str):
        if self.dataset == "cityscapes":
            if modality == "segmentation":
                return Image.open(self.root / f"gtFine/val/{item}_gtFine_labelTrainIds.png")
            if modality == "depth":
                return Image.open(self.root / f"leftImg8bit_sequence_depthv2/val/{item}_leftImg8bit_depthv2.png")
            a = np.load(self.root / f"leftImg8bit_normals/val/{item}_leftImg8bit.npy").astype(np.float32)
            return torch.from_numpy(a).permute(2, 0, 1)

        a = np.load(self.root / f"{item}_{modality}.npy")
        if modality == "segmentation":
            return Image.fromarray((a[..., 0] > 0).astype(np.uint8), "L")
        a = a.astype(np.float32) / 65535.0
        if modality == "depth":
            lo, hi = self.depth_range[item.split("/")[0]]
            d = (lo + a[..., 0] * (hi - lo) - lo) / (hi - lo)
            return Image.fromarray((np.clip(d, 0.0, 1.0) * 255).astype(np.uint8), "L")
        return torch.from_numpy(a).permute(2, 0, 1)

    def __getitem__(self, i: int):
        item = self.items[i]
        rgb_path = (
            self.root / f"leftImg8bit_sequence/val/{item}_leftImg8bit.png"
            if self.dataset == "cityscapes"
            else self.root / f"{item}_rgb.png"
        )
        x = TF.normalize(
            TF.to_tensor(TF.resize(Image.open(rgb_path).convert("RGB"), self.size)),
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        )
        gt = {}
        for m in MODALITIES:
            y = TF.resize(self._label(item, m), self.size, interpolation=InterpolationMode.NEAREST)
            gt[m] = y if m == "normals" else torch.from_numpy(np.array(y).astype(np.int64))
        return i, x, gt


class VAECompressor(torch.nn.Module):
    def __init__(self, dataset: str, cfg: dict):
        super().__init__()
        self.hw = (cfg["size"][0] // 14, cfg["size"][1] // 14)
        self.vae = ConvNeXtIsotropicVAE(
            **cfg["vae_arch"],
            input_dim=3072,
            latent_channels=16,
            shape=list(self.hw),
            beta=0.0,
            drop_path_rate=0,
            layer_scale_init_value=0,
        )
        sd = load_weights(cfg["vae_ckpt"])
        self.vae.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("vae.")}, strict=True)
        feat_s = load_weights(f"stats/{dataset}/dino_features.safetensors")
        self.register_buffer("mean", feat_s["mean"].view(1, 1, -1))
        self.register_buffer("std", feat_s["std"].view(1, 1, -1) + 1e-8)
        lat_s = load_weights(f"stats/{dataset}/vae_latents.safetensors")
        self.register_buffer("z_mean", lat_s["mean"])
        self.register_buffer("z_std", lat_s["std"])
        self.cuda().eval()

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b, n, c = f.shape
        q = self.vae.encode(((f - self.mean) / self.std).reshape(b, *self.hw, c))
        z = q.sample()
        z = (z - self.z_mean) / self.z_std * self.z_std + self.z_mean
        return self.vae.decode(z).reshape(b, n, c) * self.std + self.mean


class ReconHead(torch.nn.Module):
    def __init__(self, dataset: str, cfg: dict, modality: str):
        super().__init__()
        nclass = dict(segmentation=cfg["classes"], depth=256, normals=3)[modality]
        self.head = DPTHead(
            nclass=nclass,
            in_channels=768,
            features=256,
            use_bn=True,
            out_channels=[128, 256, 512, 512],
            use_clstoken=False,
        )
        self.load_state_dict(load_weights(f"heads/{dataset}/vae/{modality}.safetensors"), strict=True)
        self.patches = (cfg["size"][0] // 14, cfg["size"][1] // 14)
        self.out_size = tuple(cfg["size"])
        self.cuda().eval()

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        y = self.head([f[..., i * 768 : (i + 1) * 768] for i in range(4)], *self.patches)
        return F.interpolate(y, size=self.out_size, mode="bicubic", align_corners=False)


def ddp_batches(n: int, ranks: int, batch_size: int):
    per_rank = -(-n // ranks)
    for r in range(ranks):
        idx = [(r + k * ranks) % n for k in range(per_rank)]
        for i in range(0, per_rank, batch_size):
            yield r, idx[i : i + batch_size]


def depth_errors(pred: torch.Tensor, gt: torch.Tensor) -> tuple[float, float]:
    ok = gt > 0
    p, g = pred[ok], gt[ok]
    d1 = (torch.maximum(g / p, p / g) < 1.25).float().mean().item()
    abs_rel = ((g - p).abs() / g).mean().item()
    return d1, abs_rel


def measure_batch(modality: str, out: torch.Tensor, gt: torch.Tensor):
    if modality == "segmentation":
        n, p, ok = out.shape[1], out.argmax(1), gt != 255
        cms = [
            torch.bincount(g[k] * n + q[k], minlength=n * n).view(n, n).cpu().numpy()
            for q, g, k in zip(p, gt, ok)
        ]
        return dict(cm=cms), {}
    if modality == "depth":
        p = out.argmax(1)
        d1, rel = depth_errors(p, gt)
        return {}, dict(d1=d1, abs_rel=rel)
    e = torch.acos(torch.cosine_similarity(out, gt, dim=1).clamp(-1.0, 1.0)) * 180.0 / np.pi
    return {}, dict(a3=(100.0 * (e < 11.25).float().mean()).item(), mean_ae=e.mean().item())


def iou_pct(cm: np.ndarray) -> np.ndarray:
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    return 100.0 * np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)


def save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def run(dataset: str, out_dir: Path, workers: int):
    cfg = CONFIGS[dataset]
    data = ReconDataset(dataset, cfg["size"])
    plan = list(ddp_batches(len(data), cfg["ranks"], cfg["batch_size"]))
    loader = torch.utils.data.DataLoader(
        data,
        batch_sampler=[b for _, b in plan],
        num_workers=workers,
        pin_memory=True,
    )
    dino = load_dinov2("dinov2_vitb14_reg", pretrained=True).cuda().eval()
    vae = VAECompressor(dataset, cfg)
    heads = {m: ReconHead(dataset, cfg, m) for m in MODALITIES}

    cms = []
    batches = {m: {} for m in MODALITIES}
    last_rank = None
    for (rank, _), (_, x, gt) in zip(plan, loader):
        if rank != last_rank:
            torch.manual_seed(SEED)
            last_rank = rank
            print(f"Reconstruction | {dataset} VAE (16): split {rank + 1}/{cfg['ranks']}", flush=True)
        x = x.cuda(non_blocking=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=True):
            f = torch.cat(dino.get_intermediate_layers(x, [2, 5, 8, 11]), dim=-1)
            g = vae(f)
            for m, head in heads.items():
                per_img, whole = measure_batch(m, head(g), gt[m].cuda(non_blocking=True))
                if m == "segmentation":
                    cms.extend(per_img["cm"])
                else:
                    for k, v in whole.items():
                        batches[m].setdefault(k, []).append(v)

    save_npz(out_dir / "vae16_segmentation.npz", cm=np.stack(cms))
    save_npz(out_dir / "vae16_depth.npz", **{f"batch_{k}": np.array(v) for k, v in batches["depth"].items()})
    save_npz(out_dir / "vae16_normals.npz", **{f"batch_{k}": np.array(v) for k, v in batches["normals"].items()})


def report(dataset: str, out_dir: Path):
    with np.load(out_dir / "vae16_segmentation.npz") as z:
        v = iou_pct(z["cm"].sum(0))
        miou = float(v.mean())
        mov = float(v[11:].mean() if dataset == "cityscapes" else v[1:].mean())
    with np.load(out_dir / "vae16_depth.npz") as z:
        d1 = float(z["batch_d1"].mean() * 100.0)
        abs_rel = float(z["batch_abs_rel"].mean())
    with np.load(out_dir / "vae16_normals.npz") as z:
        a3 = float(z["batch_a3"].mean())
        mean_ae = float(z["batch_mean_ae"].mean())

    lines = [
        f"# Reconstruction — {dataset} (VAE 16)",
        "",
        "| Method | mIoU | Mov. | d1 | AbsRel | a3 | MeanAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| VAE (16) | {miou:.2f} | {mov:.2f} | {d1:.2f} | {abs_rel:.2f} ({abs_rel:.4f}) | {a3:.2f} | {mean_ae:.2f} |",
    ]
    text = "\n".join(lines) + "\n"
    (out_dir / "table_reconstruction.md").write_text(text)
    print("\n" + text, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=list(CONFIGS), required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(RESULTS / "reconstruction"))
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        run(args.dataset, out_dir, args.workers)
    report(args.dataset, out_dir)


if __name__ == "__main__":
    main()
