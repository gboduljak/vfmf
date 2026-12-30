from pathlib import Path
from typing import List

import numpy as np
from PIL import Image


def sample_frame():
    def sample(frames_path: List[Path]) -> List[Path]:
        frame_idx = np.random.randint(0, len(frames_path))
        return [frames_path[frame_idx]]

    return sample


def load_frames():
    def load(frames_path: List[Path]) -> List[Image.Image]:
        return [Image.open(p).convert("RGB") for p in frames_path]

    return load
