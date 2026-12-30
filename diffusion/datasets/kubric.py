import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, TypeVar

import torch
from torch.utils.data import Dataset

A = TypeVar("A")


def deterministic_shuffle(items: List[A], seed: int = 42) -> List[A]:
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    return shuffled


class KubricDataset(Dataset):
    def __init__(
        self,
        dataset_root: str,
        split: str = "train",
        suite: str = "movi_a",
        original_resolution: int = 256,
        transform: Callable[[List[str]], torch.Tensor] = lambda x: x,  # type: ignore
    ):
        super().__init__()
        self.data_path = dataset_root
        self.transform = transform
        self.sequences = []
        self.sequence_to_frames = {}
        seqs_dir = os.path.join(
            dataset_root,
            suite,
            f"{original_resolution}x{original_resolution}",
            split,
        )
        self.num_frames = 0
        for seq in os.listdir(seqs_dir):
            seq_dir = os.path.join(seqs_dir, seq)
            if not os.path.isdir(seq_dir):
                continue
            frames = sorted(
                os.path.join(seq_dir, f)
                for f in os.listdir(seq_dir)
                if f.endswith("_rgb.png")
            )
            self.sequences.append(seq)
            self.sequence_to_frames[seq] = frames
            self.num_frames += len(frames)
        self.sequences.sort()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence_name = self.sequences[idx]
        frames_paths = self.sequence_to_frames[sequence_name]
        if self.transform:
            return self.transform(frames_paths), sequence_name
        return frames_paths, sequence_name


class KubricMultiDatasetFramesOnly(Dataset):
    """Kubric multi-GT benchmark dataset (RGB frames only)."""

    def __init__(
        self,
        dataset_root: str,
        context_length: int,
        transform: Callable[[List[Path]], torch.Tensor] = lambda x: x,  # type: ignore
        max_size: Optional[int] = None,
    ):
        super().__init__()
        root_dir = Path(dataset_root)
        self.scene_rollouts: Dict[Path, List[Path]] = {}
        for seed_dir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
            for scene_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
                self.scene_rollouts[scene_dir] = sorted(p for p in scene_dir.iterdir() if p.is_dir())

        if context_length != 1:
            scene_rollouts: Dict[Path, List[Path]] = {}
            for _, rollouts in sorted(self.scene_rollouts.items()):
                for rollout in rollouts:
                    scene_rollouts[rollout] = [rollout]
            self.scene_rollouts = scene_rollouts

        self.scenes = sorted(self.scene_rollouts.keys())
        if max_size is not None and len(self.scenes) > max_size:
            self.scenes = deterministic_shuffle(self.scenes)
            self.scenes = self.scenes[:max_size]
        self.context_length = context_length
        self.transform = transform

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, idx):
        scene_path = self.scenes[idx]
        rollout, *_ = self.scene_rollouts[scene_path]
        frames_paths = sorted(p for p in rollout.iterdir() if "rgba" in p.name)
        sequence_name = (
            scene_path.stem
            if self.context_length == 1
            else f"{scene_path.parent.stem}_{scene_path.stem}"
        )
        if self.transform:
            return self.transform(frames_paths), sequence_name
        return frames_paths, sequence_name
