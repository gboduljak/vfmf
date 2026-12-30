#!/usr/bin/env python3
"""Download, verify and unpack the Kubric datasets from Gabrijel/vfmf-kubric on Hugging Face.

Usage:
    python scripts/download_data.py                  # same as "kubric"
    python scripts/download_data.py kubric           # evaluation only (42.8 GB)
    python scripts/download_data.py kubric-all       # training + evaluation (192.5 GB)

Every archive is checked against the SHA256 in checksums.csv before it is unpacked. Archives that are
already unpacked are skipped, so an interrupted download can be re-run.

Note: Cityscapes cannot be redistributed due to licensing; prepare it following DINO-Foresight
(https://github.com/Sta8is/DINO-Foresight).
"""
import argparse
import csv
import hashlib
import os
import sys
import tarfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from common import DATA

REPO_ID = "Gabrijel/vfmf-kubric"

# archives of each subset, by path prefix in checksums.csv
DATASETS = {
    "kubric": ("kubric_multi_gt_benchmark/", "google_kubric_movi_a_256x256_validation.tar"),
    "kubric-all": (
        "kubric_multi_gt_benchmark/",
        "google_kubric_movi_a_256x256_validation.tar",
        "google_kubric_movi_a_256x256_train/",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def _download(filename: str, local_dir: Path) -> Path:
    for attempt in range(5):
        try:
            return Path(hf_hub_download(REPO_ID, filename, repo_type="dataset", local_dir=local_dir))
        except Exception as exc:
            if attempt == 4:
                raise
            print(f"Download error for {filename} ({exc}); retrying ({attempt + 2}/5)...", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", choices=list(DATASETS), help="default: kubric")
    parser.add_argument("--keep-tars", action="store_true", help="keep tar archives after unpacking")
    args = parser.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    tars_dir = DATA / ".tars" / "kubric"
    done_dir = DATA / ".unpacked" / "kubric"
    done_dir.mkdir(parents=True, exist_ok=True)
    with open(_download("checksums.csv", tars_dir)) as f:
        checksums = list(csv.DictReader(f))

    for name in args.names or ["kubric"]:
        rows = [r for r in checksums if r["file"].startswith(DATASETS[name])]
        for i, r in enumerate(rows, 1):
            marker = done_dir / (r["file"].replace("/", "__") + "." + r["sha256"][:16])
            if marker.exists():
                continue
            tar_path = _download(r["file"], tars_dir)
            if sha256(tar_path) != r["sha256"]:
                tar_path.unlink(missing_ok=True)
                sys.exit(f"{r['file']}: checksum mismatch, please re-run.")
            with tarfile.open(tar_path) as tf:
                tf.extractall(DATA, filter="data")
            marker.touch()
            if not args.keep_tars:
                tar_path.unlink(missing_ok=True)
            print(f"{name} [{i}/{len(rows)}] {r['file']} ({r['files']} files)", flush=True)
        print(f"{name}: complete in {DATA}", flush=True)


if __name__ == "__main__":
    main()
