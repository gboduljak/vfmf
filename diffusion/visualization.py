from typing import Dict, List, Optional

import cv2
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw, ImageFont
from sklearn.decomposition import PCA

from transforms import denormalize_dino

CITYSCAPES_PALETTE = {
    0: (128, 64, 128),   # Road
    1: (244, 35, 232),   # Sidewalk
    2: (70, 70, 70),     # Building
    3: (102, 102, 156),  # Wall
    4: (190, 153, 153),  # Fence
    5: (153, 153, 153),  # Pole
    6: (250, 170, 30),   # Traffic Light
    7: (220, 220, 0),    # Traffic Sign
    8: (107, 142, 35),   # Vegetation
    9: (152, 251, 152),  # Terrain
    10: (70, 130, 180),  # Sky
    11: (220, 20, 60),   # Person
    12: (255, 0, 0),     # Rider
    13: (0, 0, 142),     # Car
    14: (0, 0, 70),      # Truck
    15: (0, 60, 100),    # Bus
    16: (0, 80, 100),    # Train
    17: (0, 0, 230),     # Motorcycle
    18: (119, 11, 32),   # Bicycle
}


def visualize_dino_features_pca_single_pil(
    x_ctx,
    x_tgt,
    x_mean_pred,
    x_preds,
    output_size=(256, 256),
):
    """Project DINO features to 3D via PCA and render a tiled PIL image."""
    B, C_ctx, H, W, D = x_ctx.shape
    C_preds = x_preds.shape[1]

    col_titles = (
        [f"Context {i}" for i in range(C_ctx)]
        + ["Target"]
        + ["Mean Pred"]
        + [f"Pred {i}" for i in range(C_preds)]
    )
    num_cols = len(col_titles)
    title_height = 20
    total_width = num_cols * output_size[0]
    total_height = B * (output_size[1] + title_height)

    final_image = Image.new("RGB", (total_width, total_height), "white")
    draw = ImageDraw.Draw(final_image)

    try:
        font = ImageFont.truetype("arial.ttf", 10)
    except IOError:
        font = ImageFont.load_default()

    for batch_idx in range(B):
        ctx_flat = x_ctx[batch_idx].reshape(-1, D)
        tgt_flat = x_tgt[batch_idx].reshape(-1, D)
        mean_pred_flat = x_mean_pred[batch_idx].reshape(-1, D)
        preds_flat = x_preds[batch_idx].reshape(-1, D)

        all_features = torch.cat(
            [ctx_flat, tgt_flat, mean_pred_flat, preds_flat], dim=0
        ).detach().cpu().numpy()

        pca = PCA(n_components=3)
        pca.fit(all_features)

        ctx_pca = pca.transform(ctx_flat).reshape(C_ctx, H, W, 3)
        tgt_pca = pca.transform(tgt_flat).reshape(1, H, W, 3)
        mean_pred_pca = pca.transform(mean_pred_flat).reshape(1, H, W, 3)
        preds_pca = pca.transform(preds_flat).reshape(C_preds, H, W, 3)

        def normalize_pca(data):
            min_val = data.min()
            max_val = data.max()
            denom = max(float(max_val - min_val), 1e-8)
            normalized = (data - min_val) / denom
            return (normalized * 255).astype(np.uint8)

        all_images_np = (
            list(normalize_pca(ctx_pca))
            + list(normalize_pca(tgt_pca))
            + list(normalize_pca(mean_pred_pca))
            + list(normalize_pca(preds_pca))
        )

        for i, img_np in enumerate(all_images_np):
            img_upsampled = Image.fromarray(img_np).resize(output_size)
            x_offset = i * output_size[0]
            y_offset = batch_idx * (output_size[1] + title_height)
            final_image.paste(img_upsampled, (x_offset, y_offset + title_height))

            title_text = col_titles[i]
            bbox = draw.textbbox((0, 0), title_text, font=font)
            title_x = x_offset + (output_size[0] - (bbox[2] - bbox[0])) / 2
            title_y = y_offset + (title_height - (bbox[3] - bbox[1])) / 2
            draw.text((title_x, title_y), title_text, fill="black", font=font)

    return final_image


@torch.no_grad()
def decode_rgb(decoder: nn.Module, f: torch.Tensor, device: torch.device) -> List[Image.Image]:
    """Decode sequence of DINO features [T, 1, H, W, C] into PIL RGB images."""
    rgb = decoder.decode(f.to(device), normalize=True)
    denorm = denormalize_dino()
    images: List[Image.Image] = []
    for idx in range(rgb.shape[0]):
        img = denorm(rgb[idx, 0]).clamp(0.0, 1.0)
        img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        images.append(TF.to_pil_image(img_np))
    return images


def segs_to_image(
    segmentation: torch.Tensor,
    colormap_name: str = "viridis",
    color_map: Optional[Dict[int, tuple]] = None,
) -> Image.Image:
    """Convert a 2D segmentation label tensor (H, W) into a colorized PIL Image."""
    if segmentation.ndim != 2:
        raise ValueError(f"Segmentation tensor must be 2D (H, W), got {tuple(segmentation.shape)}")

    seg_np = segmentation.cpu().numpy()
    h, w = seg_np.shape

    if color_map is not None:
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        for label, color in color_map.items():
            rgb[seg_np == label] = color
    elif colormap_name.lower() == "cityscapes":
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        for label, color in CITYSCAPES_PALETTE.items():
            rgb[seg_np == label] = color
    elif colormap_name in ("bw", "binary", "black_white"):
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[seg_np > 0] = [255, 255, 255]
    else:
        cmap = cm.get_cmap(colormap_name)
        max_val = seg_np.max()
        normalized = seg_np.astype(float) / max_val if max_val > 0 else seg_np.astype(float)
        rgb = (cmap(normalized)[..., :3] * 255).astype(np.uint8)

    return Image.fromarray(rgb)


def depth_to_image(depth: torch.Tensor, colormap: bool = True) -> Image.Image:
    """Convert a 2D uint8 depth tensor (H, W) into a PIL Image."""
    depth_np = depth.cpu().numpy().astype(np.uint8)
    if colormap:
        depth_color = cv2.applyColorMap(depth_np, cv2.COLORMAP_TURBO)
        depth_color = cv2.cvtColor(depth_color, cv2.COLOR_BGR2RGB)
        return Image.fromarray(depth_color)
    return Image.fromarray(depth_np)


def normals_to_image(normals: torch.Tensor) -> Image.Image:
    """Convert a 3D surface normals tensor (3, H, W) into a PIL Image."""
    if normals.ndim != 3 or normals.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W) normals, got {tuple(normals.shape)}")
    normals_rgb = F.normalize(normals.permute(1, 2, 0).float(), dim=-1, p=2)
    normals_np = ((normals_rgb + 1.0) * 0.5 * 255.0).clamp(0, 255).byte().cpu().numpy()
    return Image.fromarray(normals_np)
