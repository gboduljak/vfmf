import os
import random
from pathlib import Path
from typing import List, TypeVar

from PIL import Image
from torch.utils.data import Dataset

A = TypeVar("A")


def deterministic_shuffle(lst: List[A], seed: int = 42) -> List[A]:
    shuffled = lst.copy()
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    return shuffled


class CityscapesFrameDataset(Dataset):
    def __init__(self, dataset_root, split="train", transform=None, benchmark=False, size_limit=None):
        self.root = dataset_root
        self.split = split
        self.transform = transform
        seq_dir = "leftImg8bit" if benchmark else "leftImg8bit_sequence"
        base_dir = os.path.join(dataset_root, seq_dir, split)
        self.frames = []

        for city in sorted(os.listdir(base_dir)):
            city_dir = os.path.join(base_dir, city)
            if not os.path.isdir(city_dir):
                continue
            for frame_name in sorted(os.listdir(city_dir)):
                if frame_name.endswith(".png"):
                    self.frames.append(os.path.join(city_dir, frame_name))

        self.frames.sort()
        if size_limit is not None:
            self.frames = deterministic_shuffle(self.frames)[:size_limit]
        print(f"Loaded {len(self.frames)} frames from split '{split}'")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        img_path = self.frames[idx]
        if self.transform:
            return self.transform([img_path]), Path(img_path).stem
        return Image.open(img_path), Path(img_path).stem
