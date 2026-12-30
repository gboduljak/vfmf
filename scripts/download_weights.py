#!/usr/bin/env python3
"""Download pretrained VFMF weights (Cityscapes & Kubric VAE, VFMF, heads, stats, DINOv2) from Gabrijel/vfmf.

Usage:
    python scripts/download_weights.py                    # all 17 files (11.9 GB)
    python scripts/download_weights.py cityscapes         # Cityscapes subset only
    python scripts/download_weights.py kubric             # Kubric subset only
"""
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from common import WEIGHTS

REPO_ID = os.environ.get("VFMF_HF_REPO", "Gabrijel/vfmf")

SHARED_FILES = [
    "dinov2/dinov2_vitb14_reg4.safetensors",
]

DATASET_FILES = {
    "cityscapes": [
        "vfmf/cityscapes/vae.safetensors",
        "vae/cityscapes/convnext_l_beta0.01.safetensors",
        "heads/cityscapes/vae/segmentation.safetensors",
        "heads/cityscapes/vae/depth.safetensors",
        "heads/cityscapes/vae/normals.safetensors",
        "rgb/cityscapes/vae.safetensors",
        "stats/cityscapes/dino_features.safetensors",
        "stats/cityscapes/vae_latents.safetensors",
    ],
    "kubric": [
        "vfmf/kubric/vae.safetensors",
        "vae/kubric/convnext_b_beta0.01.safetensors",
        "heads/kubric/vae/segmentation.safetensors",
        "heads/kubric/vae/depth.safetensors",
        "heads/kubric/vae/normals.safetensors",
        "rgb/kubric/vae.safetensors",
        "stats/kubric/dino_features.safetensors",
        "stats/kubric/vae_latents.safetensors",
    ],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def _download(rel: str, force: bool = False) -> Path:
    for attempt in range(5):
        try:
            return Path(hf_hub_download(REPO_ID, rel, local_dir=WEIGHTS, force_download=force))
        except Exception as exc:
            if attempt == 4:
                raise
            print(f"Download error for {rel} ({exc}); retrying ({attempt + 2}/5)...", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", choices=list(DATASET_FILES), help="default: both cityscapes and kubric")
    args = parser.parse_args()

    selected = args.datasets or list(DATASET_FILES)
    files = list(SHARED_FILES)
    for ds in selected:
        files.extend(DATASET_FILES[ds])

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    checksums_path = _download("checksums.csv")
    with open(checksums_path) as f:
        expected = {r["file"]: r["sha256"] for r in csv.DictReader(f)}

    bad = 0
    for i, rel in enumerate(files, 1):
        dst = WEIGHTS / rel
        if not dst.exists():
            _download(rel)
        if sha256(dst) != expected[rel]:
            print(f"[{i}/{len(files)}] checksum mismatch for {rel}, re-downloading...", flush=True)
            dst.unlink(missing_ok=True)
            _download(rel, force=True)
        if sha256(dst) != expected[rel]:
            print(f"[{i}/{len(files)}] FAILED checksum: {rel}", flush=True)
            bad += 1
        else:
            print(f"[{i}/{len(files)}] OK: {rel}", flush=True)

    print(f"Verified {len(files) - bad}/{len(files)} weight files in {WEIGHTS}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
