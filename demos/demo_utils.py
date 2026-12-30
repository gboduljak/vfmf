"""Shared pipeline loading, sampling, decoding, and visualization utilities for VFMF demos."""
from __future__ import annotations

import base64
import io
import json
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import einops
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchdiffeq import odeint
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "eval"), str(REPO_ROOT / "diffusion")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import load_weights, weights_path
from decoder import ModalitiesDecoder
from models.autoregressive_dino_foresight_latent import AutoregressiveDINOForesightLatent
from models.dino_rgb_decoder import DINORGBDecoder
from seed import seed_everything
from selection import dino_foresight_eval_selection
from transforms import transform_validation
from visualization import decode_rgb, depth_to_image, normals_to_image, segs_to_image

DATASET_SPECS = {
    "cityscapes": dict(
        image_size=(224, 448),
        resize_size=(224, 448),
        shape=[16, 32],
        num_segm_classes=19,
        seg_colormap="cityscapes",
        vae_name="raw_convnext_isotropic_large",
        vae_depth=36,
        vae_dim=1024,
        base_rollouts=9,
        default_scene=5,
        default_fps=15,
        cell_width=448,
        cell_height=224,
        grid_scale=0.5,
    ),
    "kubric": dict(
        image_size=(224, 224),
        resize_size=(256, 256),
        shape=[16, 16],
        num_segm_classes=2,
        seg_colormap="bw",
        vae_name="raw_convnext_isotropic_base",
        vae_depth=18,
        vae_dim=768,
        base_rollouts=11,
        default_scene=2,
        default_fps=12,
        cell_width=224,
        cell_height=224,
        grid_scale=1.0,
    ),
}


def load_pipeline(
    dataset: str,
    device: str | torch.device = "cuda:0",
) -> Tuple[AutoregressiveDINOForesightLatent, ModalitiesDecoder, DINORGBDecoder]:
    """Load the pretrained VFMF denoiser, DPT modality heads, and RGB decoder."""
    if dataset not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset {dataset!r}; expected one of {list(DATASET_SPECS)}")
    spec = DATASET_SPECS[dataset]
    device = torch.device(device)

    vae_cfg = dict(
        model=dict(
            name=spec["vae_name"],
            dinov2_variant="vitb14_reg",
            intermediate_layers=[2, 5, 8, 11],
            patch_size=14,
            feature_stats=str(weights_path(f"stats/{dataset}/dino_features.safetensors")),
            pretrained_dinov2=False,
            input_dim=3072,
            depth=spec["vae_depth"],
            dim=spec["vae_dim"],
            latent_channels=16,
            drop_path_rate=0,
            layer_scale_init_value=0,
            shape=spec["shape"],
            beta=0.01,
        ),
        ckpt_path=None,
        latent_dist_stats_path=None,
    )
    denoiser = AutoregressiveDINOForesightLatent(
        sequence_length=5,
        img_size=spec["image_size"],
        patch_size=14,
        separable_attention=True,
        separable_window_size=1,
        hidden_dim=1152,
        heads=8,
        layers=12,
        dropout=0.1,
        vae=vae_cfg,
    )
    denoiser.load_state_dict(load_weights(f"vfmf/{dataset}/vae.safetensors"), strict=True)
    denoiser = denoiser.to(device).eval()

    modalities_decoder = ModalitiesDecoder(
        segm_ckpt=weights_path(f"heads/{dataset}/vae/segmentation.safetensors"),
        depth_ckpt=weights_path(f"heads/{dataset}/vae/depth.safetensors"),
        normals_ckpt=weights_path(f"heads/{dataset}/vae/normals.safetensors"),
        image_size=spec["image_size"],
        resize_size=spec["resize_size"],
        embed_dim=768,
        dpt_num_features=256,
        dpt_use_bn=True,
        dpt_out_channels=[128, 256, 512, 512],
        dpt_use_clstoken=False,
        dpt_layers=[2, 5, 8, 11],
        num_segm_classes=spec["num_segm_classes"],
    ).to(device).eval()

    rgb_decoder = DINORGBDecoder(
        decoder_intermediate_layers=[2, 5, 8, 11],
        resolution=spec["image_size"],
        patch_size=14,
        num_layers=12,
        heads=12,
        input_dim=3072,
        hidden_dim=768,
        mlp_dim=3072,
        dropout=0.1,
        use_qk_norm=True,
        shape=spec["shape"],
        num_registers=4,
        feature_stats=weights_path(f"stats/{dataset}/dino_features.safetensors"),
    )
    rgb_decoder.load_state_dict(load_weights(f"rgb/{dataset}/vae.safetensors"), strict=True)
    rgb_decoder = rgb_decoder.to(device).eval()

    return denoiser, modalities_decoder, rgb_decoder


def _load_mp4_as_pil(path: Path) -> List[Image.Image]:
    cap = cv2.VideoCapture(str(path))
    frames: List[Image.Image] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def load_demo_scenes(
    dataset: str,
    context_length: int = 2,
    demo_root: Optional[Path] = None,
) -> List[Dict[str, object]]:
    """Load bundled demo scenes from demos/<dataset>/ as PIL image sequences."""
    if context_length not in (1, 2, 3, 4):
        raise ValueError(f"context_length must be in {{1, 2, 3, 4}}, got {context_length}")
    root = Path(demo_root) if demo_root is not None else (REPO_ROOT / "demos" / dataset)
    scenes: List[Dict[str, object]] = []

    if dataset == "cityscapes":
        for scene_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            scenes.append(
                dict(
                    name=scene_dir.name,
                    rgb=_load_mp4_as_pil(scene_dir / "f_ctx.mp4")[:context_length],
                    seg=_load_mp4_as_pil(scene_dir / "f_ctx_segmentation.mp4")[:context_length],
                    depth=_load_mp4_as_pil(scene_dir / "f_ctx_depth.mp4")[:context_length],
                    normals=_load_mp4_as_pil(scene_dir / "f_ctx_surface_normals.mp4")[:context_length],
                )
            )
        return scenes

    select = dino_foresight_eval_selection(context_length, "uncertain", "kubric")
    size = DATASET_SPECS["kubric"]["image_size"]
    for seed_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for scene_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
            rollouts = sorted(p for p in scene_dir.iterdir() if p.is_dir())
            if not rollouts:
                continue
            rollout = rollouts[0]
            with open(rollout / "data_ranges.json", "rb") as fs:
                data_ranges = json.load(fs)

            rgba_paths = sorted(p for p in rollout.iterdir() if "rgba" in p.name)
            seg_paths = [rollout / f"segmentation_{k:05d}.png" for k in range(24)]
            dep_paths = [rollout / f"depth_{k:05d}.png" for k in range(24)]
            nor_paths = [rollout / f"normal_{k:05d}.png" for k in range(24)]

            ctx_rgb = [
                Image.open(p).convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
                for p in select(rgba_paths).context
            ]
            ctx_seg = [
                segs_to_image(
                    torch.from_numpy((np.array(Image.open(p)) > 0).astype(np.uint8)),
                    colormap_name="bw",
                ).resize((size[1], size[0]), Image.NEAREST)
                for p in select(seg_paths).context
            ]

            lo, hi = data_ranges["depth"]["min"], data_ranges["depth"]["max"]
            ctx_depth = []
            for p in select(dep_paths).context:
                d = np.array(Image.open(p)).astype(np.float32) / 65535.0
                d_norm = np.clip(((lo + d * (hi - lo)) - lo) / (hi - lo), 0.0, 1.0)
                ctx_depth.append(
                    depth_to_image(torch.from_numpy((d_norm * 255).astype(np.uint8))).resize(
                        (size[1], size[0]), Image.BILINEAR
                    )
                )

            ctx_normals = []
            for p in select(nor_paths).context:
                n = torch.from_numpy(np.array(Image.open(p))).permute(2, 0, 1).float() / 65535.0
                ctx_normals.append(normals_to_image(n).resize((size[1], size[0]), Image.BILINEAR))

            scenes.append(
                dict(
                    name=f"{scene_dir.name}_{rollout.name}",
                    rgb=ctx_rgb,
                    seg=ctx_seg,
                    depth=ctx_depth,
                    normals=ctx_normals,
                )
            )
    return scenes


@torch.no_grad()
def _sample_one_step(
    denoiser: AutoregressiveDINOForesightLatent,
    z_ctx: torch.Tensor,
    steps: int,
    method: str,
    rng: torch.Generator,
) -> torch.Tensor:
    b, _, h, w, d = z_ctx.shape
    z0 = torch.randn((b, 1, h, w, d), device=z_ctx.device, generator=rng)
    t_grid = torch.linspace(0.0, 1.0, steps, device=z_ctx.device)
    traj = odeint(lambda t, z_t: denoiser.forward(z_ctx, z_t, t.expand(b)), z0, t_grid, method=method)
    return traj[-1]


@torch.no_grad()
def sample_futures(
    denoiser: AutoregressiveDINOForesightLatent,
    dataset: str,
    context_rgbs: Sequence[Image.Image],
    seeds: Sequence[int] = (0, 1, 7),
    sampling_steps: int = 10,
    sampling_method: str = "euler",
    num_rollouts: Optional[int] = None,
    device: str | torch.device = "cuda:0",
) -> List[torch.Tensor]:
    """Autoregressively sample future DINOv2 feature sequences for each seed."""
    spec = DATASET_SPECS[dataset]
    device = torch.device(device)
    preprocess = transform_validation(spec["image_size"], dinov2=True, convert_to_rgb=True)
    rgb_ctx = preprocess(list(context_rgbs))[None].to(device)
    context_length = rgb_ctx.shape[1]

    if num_rollouts is None:
        num_rollouts = spec["base_rollouts"] - (context_length - 1)

    f_ctx_init = denoiser.vae.postprocess(denoiser.vae.preprocess(rgb_ctx))
    max_context_length = 4
    f_preds: List[torch.Tensor] = []

    for seed in tqdm(list(seeds), desc=f"Sampling {dataset}"):
        seed_everything(seed)
        rng = torch.Generator(device=device).manual_seed(seed)
        f_ctx = f_ctx_init.clone()
        rollout_steps: List[torch.Tensor] = []
        for _ in range(num_rollouts):
            z_ctx = denoiser.encode_latents(f_ctx)
            z_next = _sample_one_step(denoiser, z_ctx, sampling_steps, sampling_method, rng)
            f_next = denoiser.decode(z_next)
            rollout_steps.append(f_next)
            f_ctx = torch.cat([f_ctx, f_next], dim=1)[:, -max_context_length:, ...]
        f_preds.append(torch.cat(rollout_steps, dim=1))

    return f_preds


@torch.no_grad()
def decode_modalities(
    modalities_decoder: ModalitiesDecoder,
    rgb_decoder: DINORGBDecoder,
    f_preds: Sequence[torch.Tensor],
    dataset: str,
    device: str | torch.device = "cuda:0",
) -> Dict[str, List[List[Image.Image]]]:
    """Decode predicted DINOv2 feature sequences into RGB, segmentation, depth, and surface normals."""
    spec = DATASET_SPECS[dataset]
    device = torch.device(device)
    sample_rgbs: List[List[Image.Image]] = []
    sample_segs: List[List[Image.Image]] = []
    sample_depths: List[List[Image.Image]] = []
    sample_normals: List[List[Image.Image]] = []

    for f_pred in f_preds:
        out = modalities_decoder(f_pred)
        sample_segs.append(
            [segs_to_image(s, colormap_name=spec["seg_colormap"]) for s in out["segm"]["labels"][0]]
        )
        sample_depths.append([depth_to_image(d) for d in out["depth"]["labels"][0]])
        sample_normals.append([normals_to_image(n) for n in out["surface_normals"]["preds"][0]])
        sample_rgbs.append(
            decode_rgb(rgb_decoder, einops.rearrange(f_pred, "b t h w c -> t b h w c"), device)
        )

    return dict(rgb=sample_rgbs, seg=sample_segs, depth=sample_depths, normals=sample_normals)


def _render_grid_frame(
    seeds: Sequence[int],
    rows: Sequence[Tuple[str, List[Image.Image], List[List[Image.Image]]]],
    step_idx: int,
    cell_w: int,
    cell_h: int,
) -> Image.Image:
    label_w, header_h, pad = 92, 28, 4
    n_cols = 1 + len(seeds)
    total_w = label_w + n_cols * (cell_w + pad) + pad
    total_h = header_h + len(rows) * (cell_h + pad) + pad
    canvas = Image.new("RGB", (total_w, total_h), (34, 34, 34))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    col_titles = ["Context"] + [f"seed={s}" for s in seeds]
    for c_idx, title in enumerate(col_titles):
        x0 = label_w + pad + c_idx * (cell_w + pad)
        bbox = draw.textbbox((0, 0), title, font=font)
        tx = x0 + (cell_w - (bbox[2] - bbox[0])) // 2
        ty = (header_h - (bbox[3] - bbox[1])) // 2
        draw.text((tx, ty), title, fill=(77, 184, 255) if c_idx == 0 else (255, 255, 255), font=font)

    for r_idx, (row_label, ctx_frames, sample_lists) in enumerate(rows):
        y0 = header_h + pad + r_idx * (cell_h + pad)
        bbox = draw.textbbox((0, 0), row_label, font=font)
        tx = (label_w - (bbox[2] - bbox[0])) // 2
        ty = y0 + (cell_h - (bbox[3] - bbox[1])) // 2
        draw.text((tx, ty), row_label, fill=(255, 255, 255), font=font)

        ctx_img = ctx_frames[step_idx % len(ctx_frames)].convert("RGB").resize((cell_w, cell_h))
        canvas.paste(ctx_img, (label_w + pad, y0))
        for s_idx, frames in enumerate(sample_lists):
            x0 = label_w + pad + (s_idx + 1) * (cell_w + pad)
            pred_img = frames[step_idx % len(frames)].convert("RGB").resize((cell_w, cell_h))
            canvas.paste(pred_img, (x0, y0))

    return canvas


def save_demo_outputs(
    out_dir: Path,
    dataset: str,
    scene_name: str,
    context_length: int,
    seeds: Sequence[int],
    context: Dict[str, object],
    samples: Dict[str, List[List[Image.Image]]],
    fps: Optional[int] = None,
) -> Tuple[Path, Path]:
    """Save an animated 4-modality grid GIF and final-frame comparison PNG."""
    spec = DATASET_SPECS[dataset]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = fps or spec["default_fps"]
    cell_w = int(spec["cell_width"] * spec["grid_scale"])
    cell_h = int(spec["cell_height"] * spec["grid_scale"])

    rows = [
        ("RGB", context["rgb"], samples["rgb"]),
        ("Seg", context["seg"], samples["seg"]),
        ("Depth", context["depth"], samples["depth"]),
        ("Normals", context["normals"], samples["normals"]),
    ]
    n_frames = len(samples["rgb"][0])
    grid_frames = [_render_grid_frame(seeds, rows, t, cell_w, cell_h) for t in range(n_frames)]

    stem = f"{scene_name}_ctx{context_length}"
    gif_path = out_dir / f"{stem}_grid.gif"
    png_path = out_dir / f"{stem}_lastframe.png"
    grid_frames[0].save(
        gif_path,
        save_all=True,
        append_images=grid_frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )
    grid_frames[-1].save(png_path)
    return gif_path, png_path


def display_context_animations(
    sequences: Sequence[Sequence[Image.Image]],
    max_frames: int = 4,
    fps: int = 6,
    scale: float = 1.0,
):
    """Display interactive context clip previews inside a Jupyter notebook."""
    from IPython.display import HTML, display

    unique_id = uuid.uuid4().hex
    animation_data = {}
    for i, seq in enumerate(sequences):
        encoded = []
        for img in list(seq)[:max_frames]:
            if scale != 1.0:
                img = img.resize((int(img.width * scale), int(img.height * scale)))
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=85)
            encoded.append(f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}")
        animation_data[f"seq_{unique_id}_{i}"] = {"frames": encoded, "index": i}

    cards = "".join(
        f"""
        <div style="display:flex; flex-direction:column; border:1px solid #333; font-family:monospace;">
            <div style="height:36px; background:#111; color:#fff; display:flex; align-items:center;
                        justify-content:center; font-size:14px;">scene {val['index']}</div>
            <img id="{key}" src="{val['frames'][0]}" style="display:block;" />
        </div>
        """
        for key, val in animation_data.items()
    )
    html = f'<div style="display:flex; gap:8px; flex-wrap:wrap; align-items:flex-start;">{cards}</div>'
    js = f"""
    <script>
    (function() {{
        const data = {json.dumps(animation_data)};
        let frame = 0;
        setInterval(() => {{
            frame++;
            for (const [id, obj] of Object.entries(data)) {{
                const img = document.getElementById(id);
                if (img && obj.frames.length) img.src = obj.frames[frame % obj.frames.length];
            }}
        }}, {int(1000 / fps)});
    }})();
    </script>
    """
    display(HTML(html + js))


def display_controllable_grid(
    seeds: Sequence[int],
    sample_rgbs,
    sample_segs,
    sample_depths,
    sample_normals,
    context_rgbs,
    context_segs,
    context_depths,
    context_normals,
    base_duration: int = 83,
    scale: float = 1.0,
    cell_width: Optional[int] = None,
    cell_height: Optional[int] = None,
):
    """Display interactive 4-modality context vs. sampled-future grid with speed/scale controls."""
    from IPython.display import HTML, display

    unique_id = uuid.uuid4().hex
    container_id = f"container_{unique_id}"
    ref_w, ref_h = (context_rgbs[0].width, context_rgbs[0].height) if context_rgbs else (256, 256)
    base_px_w = int((cell_width or ref_w) * scale)
    base_px_h = int((cell_height or ref_h) * scale)

    animation_data = {}

    def encode_cell(frames, is_mask: bool = False) -> str:
        if not frames:
            return ""
        cell_id = f"anim_{unique_id}_{uuid.uuid4().hex}"
        fmt = "PNG" if is_mask else "JPEG"
        encoded = []
        for img in frames:
            if img.width != base_px_w or img.height != base_px_h:
                img = img.resize((base_px_w, base_px_h))
            buf = io.BytesIO()
            if fmt == "JPEG":
                img.convert("RGB").save(buf, format="JPEG", quality=85)
            else:
                img.save(buf, format="PNG")
            encoded.append(f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}")
        animation_data[cell_id] = encoded
        return (
            f'<img id="{cell_id}" src="{encoded[0]}" '
            f'style="width:var(--grid-w-{unique_id}); height:var(--grid-h-{unique_id}); '
            f'object-fit:contain; display:block;" />'
        )

    fn_speed, fn_scale = f"setSpeed_{unique_id}", f"setScale_{unique_id}"

    def make_btn(fn: str, grp: str, val: float, label: str, active: bool = False) -> str:
        w = "bold" if active else "normal"
        bg = "#666" if active else "#444"
        return (
            f'<button class="btn-{grp}-{unique_id}" onclick="{fn}({val}, this)" '
            f'style="cursor:pointer; padding:2px 8px; font-weight:{w}; background:{bg}; '
            f'color:#fff; border:1px solid #555; margin-right:2px;">{label}</button>'
        )

    rows_config = [
        ("RGB", context_rgbs, sample_rgbs, False),
        ("Seg", context_segs, sample_segs, True),
        ("Depth", context_depths, sample_depths, False),
        ("Normals", context_normals, sample_normals, False),
    ]
    seed_headers = "".join(
        f'<th style="padding:5px 0; color:#fff; font-size:12px; font-weight:normal; '
        f'background:#333; border:1px solid #444; width:var(--grid-w-{unique_id}); text-align:center;">seed={s}</th>'
        for s in seeds
    )
    body_rows = []
    for label, ctx_frames, sample_list, is_mask in rows_config:
        sample_cells = "".join(
            f'<td style="padding:0; border:1px solid #444; line-height:0;">'
            f'{encode_cell(sample_list[i] if i < len(sample_list) else [], is_mask)}</td>'
            for i in range(len(seeds))
        )
        body_rows.append(
            f'<tr>'
            f'<td style="padding:10px; font-weight:bold; text-align:center; color:#fff; '
            f'background:#333; border:1px solid #444;">{label}</td>'
            f'<td style="padding:0; border:1px solid #444; line-height:0;">{encode_cell(ctx_frames, is_mask)}</td>'
            f'{sample_cells}</tr>'
        )

    html = f"""
    <div id="{container_id}" style="font-family:sans-serif; background:#333; padding:10px;
         border:1px solid #444; width:fit-content; --grid-w-{unique_id}:{base_px_w}px; --grid-h-{unique_id}:{base_px_h}px;">
      <div style="margin-bottom:10px; display:flex; align-items:center; gap:15px; color:#fff; font-size:13px;">
        <div><span style="font-weight:bold; color:#4db8ff;">SPEED:</span>
          {make_btn(fn_speed, "speed", 4.0, "0.25x")}
          {make_btn(fn_speed, "speed", 1.0, "1x", True)}
          {make_btn(fn_speed, "speed", 0.5, "2x")}
        </div>
        <div style="padding-left:10px; border-left:1px solid #555;"><span style="font-weight:bold; color:#4db8ff;">SCALE:</span>
          {make_btn(fn_scale, "scale", 0.5, "0.5x")}
          {make_btn(fn_scale, "scale", 1.0, "1x", True)}
          {make_btn(fn_scale, "scale", 1.5, "1.5x")}
        </div>
        <span id="fps_display_{unique_id}" style="margin-left:auto; color:#888; font-size:12px;">{int(1000 / base_duration)} FPS</span>
      </div>
      <div style="overflow-x:auto;">
        <table style="border-collapse:collapse; background:#333; border:1px solid #444;">
          <thead>
            <tr>
              <th style="background:#333; border:1px solid #444;"></th>
              <th style="padding:8px 0; color:#4db8ff; background:#333; border:1px solid #444; text-align:center;">CONTEXT</th>
              <th colspan="{len(seeds)}" style="padding:8px; color:#4db8ff; background:#333; border:1px solid #444; text-align:center;">SAMPLED FUTURES</th>
            </tr>
            <tr>
              <th style="background:#333; border:1px solid #444;"></th>
              <th style="background:#333; border:1px solid #444;"></th>
              {seed_headers}
            </tr>
          </thead>
          <tbody>{''.join(body_rows)}</tbody>
        </table>
      </div>
    </div>
    <script>
    (function() {{
        const animData = {json.dumps(animation_data)};
        const baseDuration = {base_duration}, baseW = {base_px_w}, baseH = {base_px_h};
        let timer = null, frameIdx = 0;
        function startLoop(mult) {{
            if (timer) clearInterval(timer);
            const interval = baseDuration * mult;
            const disp = document.getElementById('fps_display_{unique_id}');
            if (disp) disp.innerText = (Math.round(1000 / interval * 10) / 10) + " FPS";
            timer = setInterval(() => {{
                frameIdx++;
                for (const [id, frames] of Object.entries(animData)) {{
                    const el = document.getElementById(id);
                    if (el && frames.length) el.src = frames[frameIdx % frames.length];
                }}
            }}, interval);
        }}
        function setActive(btn, cls) {{
            for (const b of document.getElementsByClassName(cls)) {{
                b.style.fontWeight = "normal"; b.style.background = "#444";
            }}
            if (btn) {{ btn.style.fontWeight = "bold"; btn.style.background = "#666"; }}
        }}
        window["{fn_speed}"] = (m, b) => {{ startLoop(m); setActive(b, "btn-speed-{unique_id}"); }};
        window["{fn_scale}"] = (s, b) => {{
            const c = document.getElementById("{container_id}");
            c.style.setProperty("--grid-w-{unique_id}", Math.floor(baseW * s) + "px");
            c.style.setProperty("--grid-h-{unique_id}", Math.floor(baseH * s) + "px");
            setActive(b, "btn-scale-{unique_id}");
        }};
        startLoop(1.0);
    }})();
    </script>
    """
    display(HTML(html))
