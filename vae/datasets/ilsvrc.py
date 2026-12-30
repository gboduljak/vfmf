import os
from pathlib import Path
from typing import Literal

from torch.utils.data import Dataset

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


class ILSVRC(Dataset):
    """ImageNet dataset preprocessed as in ReDi (<dataset_root>/<split>/images/**/*.png)."""

    def __init__(self, dataset_root: str, split: Literal["train", "val", "test"], transform=None):
        self.dataset_root = Path(dataset_root) / split / "images"
        self.transform = transform

        self.images = []
        for root, _, files in os.walk(self.dataset_root):
            for f in files:
                if f.lower().endswith(IMAGE_EXTS):
                    self.images.append(Path(root) / f)
        self.images.sort()
        print(f"Loaded {len(self.images)} samples from {self.dataset_root}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        if self.transform:
            return self.transform([img_path]), img_path.stem
        return [img_path], img_path.stem
