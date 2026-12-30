"""Shared paths, weight loading, and vendored DINOv2 loading for VFMF."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get("VFMF_WEIGHTS", ROOT / "weights"))
DATA = Path(os.environ.get("VFMF_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("VFMF_RESULTS", ROOT / "results"))

DINOV2_COMMIT = "7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c"
DINOV2_CODE = ROOT / "third_party" / "dinov2"
DINOV2_CODE_SHA256 = "751ad90d8a3717958e3c4e1714999a6e96e28857656b1df274f44caf2bfef8fc"
DINOV2_WEIGHTS_SHA256 = "51edb0f568edfabb3c985bc230b66935cf039fcbf3d6b3ee70efde506e9e6d16"


def weights_path(name: str) -> Path:
    p = WEIGHTS / name
    if not p.exists():
        raise FileNotFoundError(
            f"Missing weight file {p}. Run: python scripts/download_weights.py"
        )
    return p


def load_weights(name: str, device: str = "cpu") -> dict[str, torch.Tensor]:
    return load_file(str(weights_path(name)), device=device)


def load_stats(path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load {'mean', 'std'} tensors from either .safetensors or .npz."""
    p = Path(path)
    if p.suffix == ".safetensors":
        d = load_file(str(p), device="cpu")
        return d["mean"], d["std"]
    d = np.load(p)
    return torch.from_numpy(d["mean"]), torch.from_numpy(d["std"])


def _dinov2_code_sha256() -> str:
    h = hashlib.sha256()
    for p in sorted(
        DINOV2_CODE.rglob("*.py"),
        key=lambda x: x.relative_to(DINOV2_CODE).as_posix(),
    ):
        h.update(p.relative_to(DINOV2_CODE).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def _tensors_sha256(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(
            k.encode()
            + str(tuple(sd[k].shape)).encode()
            + str(sd[k].dtype).encode()
            + sd[k].contiguous().numpy().tobytes()
        )
    return h.hexdigest()


def load_dinov2(name: str = "dinov2_vitb14_reg", pretrained: bool = True):
    """Load the vendored DINOv2 backbone from third_party/dinov2."""
    if _dinov2_code_sha256() != DINOV2_CODE_SHA256:
        raise RuntimeError(f"{DINOV2_CODE} checksum mismatch (expected DINOv2 {DINOV2_COMMIT[:12]}).")
    if pretrained and name != "dinov2_vitb14_reg":
        raise ValueError(f"No bundled weights for DINOv2 variant {name!r}.")
    model = torch.hub.load(str(DINOV2_CODE), name, source="local", pretrained=False)
    if pretrained:
        sd = load_weights("dinov2/dinov2_vitb14_reg4.safetensors")
        if _tensors_sha256(sd) != DINOV2_WEIGHTS_SHA256:
            raise RuntimeError("dinov2/dinov2_vitb14_reg4.safetensors checksum mismatch.")
        model.load_state_dict(sd)
    return model
