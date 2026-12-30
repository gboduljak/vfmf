from typing import List, Tuple

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F
from PIL import Image


def normalize_dino():
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return T.Normalize(mean=mean, std=std)


def denormalize_dino():
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return T.Normalize(mean=[-m / s for m, s in zip(mean, std)], std=[1.0 / s for s in std])


def transform_train(
    resize_size: Tuple[int, int],
    random_horizontal_flip: bool = True,
    random_crop: bool = True,
    dinov2: bool = True,
):
    def identity(x):
        return x

    if random_crop:
        def maybe_random_crop(frames: List[Image.Image]) -> List[Image.Image]:
            if np.random.rand() > 0.5:
                H, W = frames[0].height, frames[0].width
                s_f = np.random.rand() / 2 + 0.5
                crop_h, crop_w = int(H * s_f), int(W * s_f)
                i, j, h, w = T.RandomCrop.get_params(frames[0], output_size=(crop_h, crop_w))
                return [F.crop(f, i, j, h, w) for f in frames]
            return frames
    else:
        maybe_random_crop = identity

    if random_horizontal_flip:
        def maybe_horizontal_flip(frames: List[Image.Image]) -> List[Image.Image]:
            if np.random.rand() > 0.5:
                return [F.hflip(f) for f in frames]
            return frames
    else:
        maybe_horizontal_flip = identity

    base_transform = T.Compose([
        T.Resize(resize_size, antialias=True),
        T.ToTensor(),
        normalize_dino() if dinov2 else identity,
    ])

    def transform(frames: List[Image.Image]) -> torch.Tensor:
        x = maybe_random_crop(frames)
        x = maybe_horizontal_flip(x)
        x = [base_transform(f) for f in x]
        return torch.stack(x, dim=0).contiguous()

    return transform


def transform_validation(
    resize_size: Tuple[int, int],
    dinov2: bool = True,
    convert_to_rgb: bool = False,
):
    def identity(x):
        return x

    def to_rgb(image: Image.Image) -> Image.Image:
        return image.convert("RGB")

    frame_tfm = T.Compose([
        to_rgb if convert_to_rgb else identity,
        T.Resize(resize_size),
        T.ToTensor(),
        normalize_dino() if dinov2 else identity,
    ])

    def transform(frames: List[Image.Image]) -> torch.Tensor:
        return torch.stack([frame_tfm(f) for f in frames])

    return transform
