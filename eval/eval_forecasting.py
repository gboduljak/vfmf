#!/usr/bin/env python3
"""Evaluate VFMF (Mean / Best) dense forecasting on Cityscapes and Kubric.

Usage:
    python eval/eval_forecasting.py --dataset cityscapes --context 1,2,3,4
    python eval/eval_forecasting.py --dataset kubric --context 1,2,3,4
    python eval/eval_forecasting.py --dataset cityscapes --context 1,2,3,4 --claim       # multi-GPU shared dir
    python eval/eval_forecasting.py --dataset cityscapes --context 1 --shard 0/8         # multi-GPU/node shard
    python eval/eval_forecasting.py --dataset cityscapes --report-only                   # print summary table
"""
import argparse
import csv
import json
import os
import signal
import socket
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torchdiffeq import odeint

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "diffusion")]

from common import DATA, RESULTS, load_weights, weights_path
from datasets.cityscapes import CityscapesBenchmarkDataset
from datasets.kubric import KubricMultiDatasetFramesOnly
from decoder import ModalitiesDecoder
from models.autoregressive_dino_foresight_latent import AutoregressiveDINOForesightLatent
from recipe import load_frames
from selection import dino_foresight_eval_selection
from transforms import transform_train

KS = [1, 2, 4, 8, 16, 32, 64]
SCALARS = ["d1", "abs_rel", "a3", "mean_ae"]

MODEL_ARGS = dict(
    sequence_length=5,
    patch_size=14,
    separable_attention=True,
    separable_window_size=1,
    layers=12,
    heads=8,
    hidden_dim=1152,
    dropout=0.1,
)

DATASETS = {
    "cityscapes": dict(
        data="cityscapes/leftImg8bit_sequence",
        scenes=500,
        image_size=(224, 448),
        label_size=(1024, 2048),
        classes=19,
        first_frame=1,
        rollouts=9,
        vae=dict(
            name="raw_convnext_isotropic_large",
            dinov2_variant="vitb14_reg",
            intermediate_layers=[2, 5, 8, 11],
            patch_size=14,
            input_dim=3072,
            depth=36,
            dim=1024,
            latent_channels=16,
            drop_path_rate=0,
            layer_scale_init_value=0,
            shape=[16, 32],
            beta=0.01,
        ),
        weights="vfmf/cityscapes/vae.safetensors",
        stats="stats/cityscapes/dino_features.safetensors",
        heads="heads/cityscapes/vae",
        seeds=[
            0, 1, 7, 17, 42, 86, 210, 420, 503, 683, 997, 1450, 1729, 2048,
            3141, 5003, 7420, 8192, 10007, 12345, 19603, 25013, 32768, 35615,
            55559, 65536, 79213, 88879, 100003, 150011, 200003, 217830,
        ],
    ),
    "kubric": dict(
        data="kubric_multi_gt_benchmark",
        scenes=128,
        image_size=(224, 224),
        label_size=(256, 256),
        classes=2,
        first_frame=0,
        rollouts=11,
        vae=dict(
            name="raw_convnext_isotropic_base",
            dinov2_variant="vitb14_reg",
            intermediate_layers=[2, 5, 8, 11],
            patch_size=14,
            input_dim=3072,
            depth=18,
            dim=768,
            latent_channels=16,
            drop_path_rate=0,
            layer_scale_init_value=0,
            shape=[16, 16],
            beta=0.01,
        ),
        weights="vfmf/kubric/vae.safetensors",
        stats="stats/kubric/dino_features.safetensors",
        heads="heads/kubric/vae",
        seeds=[
            0, 1, 7, 17, 42, 86, 210, 420, 503, 683, 997, 1450, 1729, 2048,
            3141, 5003, 7420, 8192, 10007, 12345, 19533, 19603, 20058, 25013,
            25241, 32768, 35615, 45212, 55559, 63767, 65536, 71088, 79213,
            81567, 84014, 86309, 88879, 100003, 106403, 107373, 107447,
            121420, 128086, 130073, 144216, 144481, 150011, 150457, 151328,
            157977, 163671, 166924, 176506, 177864, 180904, 195750, 196233,
            200003, 204217, 205251, 208215, 210116, 216443, 217830,
        ],
    ),
}


# ------------------------------------------------------------------ models
def load_model(cfg: dict, device: str = "cuda:0") -> AutoregressiveDINOForesightLatent:
    vae_cfg = dict(
        model=dict(
            **cfg["vae"],
            feature_stats=str(weights_path(cfg["stats"])),
            pretrained_dinov2=False,
        ),
        ckpt_path=None,
        latent_dist_stats_path=None,
    )
    model = AutoregressiveDINOForesightLatent(**MODEL_ARGS, img_size=cfg["image_size"], vae=vae_cfg)
    model.load_state_dict(load_weights(cfg["weights"]), strict=True)
    return model.to(device)


def load_heads(cfg: dict, device: str = "cuda:0") -> ModalitiesDecoder:
    folder = cfg["heads"]
    return ModalitiesDecoder(
        segm_ckpt=weights_path(f"{folder}/segmentation.safetensors"),
        depth_ckpt=weights_path(f"{folder}/depth.safetensors"),
        normals_ckpt=weights_path(f"{folder}/normals.safetensors"),
        image_size=tuple(cfg["image_size"]),
        resize_size=tuple(cfg["label_size"]),
        embed_dim=768,
        dpt_num_features=256,
        dpt_use_bn=True,
        dpt_out_channels=[128, 256, 512, 512],
        dpt_layers=[2, 5, 8, 11],
        dpt_use_clstoken=False,
        num_segm_classes=cfg["classes"],
    ).to(device)


# ------------------------------------------------------------------ sampler
@torch.no_grad()
def context_features(model: AutoregressiveDINOForesightLatent, rgb: torch.Tensor) -> torch.Tensor:
    return model.vae.postprocess(model.vae.preprocess(rgb))


@torch.no_grad()
def sample(
    model: AutoregressiveDINOForesightLatent,
    f_ctx: torch.Tensor,
    seed: int,
    rollouts: int,
    steps: int = 10,
    max_context: int = 4,
) -> torch.Tensor:
    """Autoregressive rectified flow rollout returning the final frame's DINOv2 features [h, w, 3072]."""
    device = f_ctx.device
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = torch.Generator(device).manual_seed(seed)
    t = torch.linspace(0.0, 1.0, steps, device=device)
    frames = []
    for _ in range(rollouts):
        ctx = model.encode_latents(f_ctx, deterministic=False)
        b, _, h, w, d = ctx.shape
        x0 = torch.randn((b, 1, h, w, d), device=device, generator=rng)
        x1 = odeint(lambda t_, x_: model(ctx, x_, t_.expand(b)), x0, t, method="euler")[-1]
        frames.append(model.decode(x1))
        f_ctx = torch.cat([f_ctx if f_ctx.shape[1] < max_context else f_ctx[:, 1:], frames[-1]], dim=1)
    return frames[-1][0, 0]


# ------------------------------------------------------------------ data
class BenchmarkScenes(torch.utils.data.Dataset):
    """Loads context RGB frames and native-resolution ground truth for forecasting evaluation."""

    def __init__(self, dataset: str, cfg: dict, context: int):
        self.dataset = dataset
        self.context = context
        root = str(DATA / cfg["data"])
        size = tuple(cfg["image_size"])
        prepare = transform_train(resize_size=size, random_horizontal_flip=False, random_crop=False)
        loader = load_frames(convert_to_rgb=(dataset == "kubric"))
        self.frame_transform = lambda paths: prepare(loader(paths[cfg["first_frame"] :: 2][:context]))

        if dataset == "kubric":
            self.src = KubricMultiDatasetFramesOnly(root, context, transform=None, max_size=cfg["scenes"])
            self.names = [
                p.stem if context == 1 else f"{p.parent.stem}_{p.stem}"
                for p in self.src.scenes
            ]
            self.select = dino_foresight_eval_selection(context, "uncertain", "kubric")
        else:
            self.src = CityscapesBenchmarkDataset(root, split="val", transform=None)
            self.names = list(self.src.sequences)
            self.select = dino_foresight_eval_selection(1, "uncertain", "cityscapes")

        if len(self.names) != cfg["scenes"]:
            raise SystemExit(
                f"{root}: found {len(self.names)} scenes, expected {cfg['scenes']}. "
                "Verify dataset download/preprocessing."
            )

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        if self.dataset == "cityscapes":
            sequence_name = self.src.sequences[i]
            splits = sequence_name.split("_")
            if len(splits) == 2:
                frame_paths = sorted(
                    str(p)
                    for p in (Path(self.src.data_path) / "val" / splits[0]).glob(f"{sequence_name}*.png")
                )
            else:
                frame_paths = [
                    str(
                        Path(self.src.data_path)
                        / "val"
                        / splits[0]
                        / f"{splits[0]}_{splits[1]}_{int(splits[2]) + k:06d}_leftImg8bit.png"
                    )
                    for k in range(30)
                ]
            rgb = self.frame_transform(frame_paths)
            gt_frame_path = self.select(frame_paths).future[-1]
            gt_segm = T.PILToTensor()(
                Image.open(
                    gt_frame_path.replace("leftImg8bit_sequence", "gtFine").replace(
                        "leftImg8bit", "gtFine_labelTrainIds"
                    )
                )
            )
            gt_depth = T.PILToTensor()(
                Image.open(
                    gt_frame_path.replace("leftImg8bit_sequence", "leftImg8bit_sequence_depthv2").replace(
                        "leftImg8bit.png", "leftImg8bit_depthv2.png"
                    )
                )
            )
            gt_normals = torch.from_numpy(
                np.load(gt_frame_path.replace("leftImg8bit_sequence", "leftImg8bit_normals").replace(".png", ".npy"))
            ).permute(2, 0, 1)
            return i, sequence_name, rgb, dict(
                seg=gt_segm.reshape(1, *gt_segm.shape[-2:]),
                dep=gt_depth.reshape(1, *gt_depth.shape[-2:]),
                nor=gt_normals[None],
            )

        scene_path = self.src.scenes[i]
        rollouts = self.src.scene_rollouts[scene_path]
        frame_paths = sorted(p for p in rollouts[0].iterdir() if "rgba" in p.name)
        rgb = self.frame_transform(frame_paths)
        all_seg, all_dep, all_nor = [], [], []
        for rollout in rollouts:
            with open(rollout / "data_ranges.json", "rb") as fs:
                data_ranges = json.load(fs)
            gt_seg_path = self.select([rollout / f"segmentation_{k:05d}.png" for k in range(24)]).future[-1]
            seg = np.array(Image.open(gt_seg_path)) > 0
            all_seg.append(T.PILToTensor()(Image.fromarray(seg, "L")))

            gt_dep_path = self.select([rollout / f"depth_{k:05d}.png" for k in range(24)]).future[-1]
            depth = np.array(Image.open(gt_dep_path))
            lo, hi = data_ranges["depth"]["min"], data_ranges["depth"]["max"]
            d_norm = np.clip((lo + (depth.astype(np.float32) / 65535.0) * (hi - lo) - lo) / (hi - lo), 0.0, 1.0)
            all_dep.append(T.PILToTensor()(Image.fromarray((d_norm * 255).astype(np.uint8), "L")))

            gt_nor_path = self.select([rollout / f"normal_{k:05d}.png" for k in range(24)]).future[-1]
            nor = torch.from_numpy(np.array(Image.open(gt_nor_path))).permute(2, 0, 1) / 65535.0
            all_nor.append(nor)

        return i, self.names[i], rgb, dict(
            seg=torch.stack(all_seg),
            dep=torch.stack(all_dep),
            nor=torch.stack(all_nor),
        )


# ------------------------------------------------------------------ metrics
def labels_to(gt: dict, device: str) -> dict:
    G = gt["nor"].shape[0]
    return dict(
        seg=gt["seg"].reshape(G, -1).to(device).long(),
        dep=gt["dep"].reshape(G, -1).to(device),
        nor=F.normalize(gt["nor"].to(device), p=2, dim=1),
    )


@torch.no_grad()
def score_prediction(seg: torch.Tensor, dep: torch.Tensor, raw_nor: torch.Tensor, gt: dict, C: int, ignore: int = 255):
    G = len(gt["seg"])
    p, g = seg.reshape(1, -1).long(), gt["seg"]
    idx = torch.arange(G, device=seg.device)[:, None] * C * C + g * C + p
    cm = torch.bincount(idx[g != ignore], minlength=G * C * C).reshape(G, C, C)

    gd = gt["dep"].float()
    pd = dep.reshape(1, -1).float().expand_as(gd)
    ok = gd > 0
    n = ok.sum(1).double()
    mean_ok = lambda x: torch.where(ok, x, 0).double().sum(1) / n
    th = torch.maximum(gd / pd, pd / gd)
    d1 = mean_ok((th < 1.25).float())
    abs_rel = mean_ok((gd - pd).abs() / gd)

    nor = F.normalize(raw_nor, dim=0, p=2)
    pn = F.normalize(nor[None], p=2, dim=1).expand_as(gt["nor"])
    ae = torch.acos(torch.cosine_similarity(pn, gt["nor"], dim=1).clamp(-1.0, 1.0)) * 180.0 / np.pi
    ae = ae.reshape(G, -1)
    mean_ae = ae.double().mean(1)
    a3 = 100.0 * (ae < 11.25).double().mean(1)
    return cm.cpu().numpy(), dict(
        d1=d1.double().cpu().numpy(),
        abs_rel=abs_rel.double().cpu().numpy(),
        a3=a3.double().cpu().numpy(),
        mean_ae=mean_ae.double().cpu().numpy(),
    )


@torch.no_grad()
def evaluate_features(heads: ModalitiesDecoder, feats: list[torch.Tensor], gt: dict, C: int):
    out = []
    for f in feats:
        f_bt = f[None, None]
        out.append(
            score_prediction(
                heads.segm_decoder(f_bt)[0, 0].argmax(0),
                heads.depth_decoder(f_bt)[0, 0].argmax(0),
                heads.normals_decoder(f_bt)[0, 0],
                gt,
                C,
            )
        )
    cm = np.stack([c for c, _ in out]).astype(np.int64)
    scalars = {k: np.stack([s[k] for _, s in out]) for k in SCALARS}
    return cm, scalars


# ------------------------------------------------------------------ workers / claims
def finished(path: Path, labels: list[str]) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            same = list(z["labels"]) == labels
    except Exception:
        return False
    if not same:
        raise SystemExit(f"{path} was written with different seeds; use a separate --out directory.")
    return True


class Claims:
    def __init__(self, folder: Path, stale_seconds: float):
        self.dir, self.stale, self.mine = folder, stale_seconds, set()
        self.owner = f"{socket.gethostname()}_{os.getpid()}"
        folder.mkdir(parents=True, exist_ok=True)

    def take(self, name: str) -> bool:
        f = self.dir / name
        try:
            fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if f.read_text() != self.owner and time.time() - f.stat().st_mtime < self.stale:
                    return False
                os.replace(f, self.dir / f".old_{name}_{self.owner}")
                fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except (FileNotFoundError, FileExistsError):
                return False
        with os.fdopen(fd, "w") as h:
            h.write(self.owner)
        self.mine.add(name)
        return True

    def done(self, name: str):
        self.mine.discard(name)
        for n in self.mine:
            (self.dir / n).touch()

    def release(self):
        for n in self.mine:
            (self.dir / n).unlink(missing_ok=True)


_SCENES = None


def _load_scene(i: int):
    torch.set_num_threads(1)
    return _SCENES[i]


def iter_loaded(scenes, order, take, workers: int, ahead: int = 2):
    global _SCENES
    _SCENES = scenes
    todo, queue = (i for i in order if take(i)), deque()
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        while True:
            while len(queue) < ahead and (i := next(todo, None)) is not None:
                queue.append(pool.submit(_load_scene, i))
            if not queue:
                return
            yield queue.popleft().result()


def run_context(args, dataset: str, cfg: dict, context: int, model, heads):
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg["seeds"]
    means = {f"mean_{k:02d}": list(range(k)) for k in KS if k <= len(seeds)}
    labels = [f"seed={s}" for s in seeds] + list(means)

    out_dir = Path(args.out) / dataset / f"ctx={context}"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = BenchmarkScenes(dataset, cfg, context)

    if args.scenes:
        order = [int(i) for i in args.scenes.split(",")]
    else:
        order = list(range(len(scenes)))
        if args.shard:
            idx, total = map(int, args.shard.split("/"))
            order = [i for i in order if i % total == idx]

    claims = Claims(out_dir / "_claims", args.claim_stale * 60) if args.claim else None

    def take(i: int) -> bool:
        name = scenes.names[i]
        if finished(out_dir / f"{name}.npz", labels):
            return False
        return claims is None or claims.take(name)

    gpu = torch.cuda.get_device_name(0)
    print(f"Forecasting | {dataset} ctx={context}: {len(order)} scenes x {len(seeds)} samples on {gpu}", flush=True)
    try:
        for i, name, rgb, gt in iter_loaded(scenes, order, take, args.workers):
            t0 = time.time()
            f_ctx = context_features(model, rgb[None].to("cuda:0"))
            feats = torch.stack([sample(model, f_ctx, s, cfg["rollouts"] - (context - 1)) for s in seeds])
            torch.cuda.synchronize()
            t_sample = time.time() - t0
            all_feats = [*feats, *(feats[v].mean(0) for v in means.values())]
            gt_gpu = labels_to(gt, "cuda:0")
            cm, scalars = evaluate_features(heads, all_feats, gt_gpu, cfg["classes"])
            tmp = out_dir / f".{name}.{socket.gethostname()}_{os.getpid()}.tmp.npz"
            np.savez(
                tmp,
                labels=np.array(labels),
                cm=cm,
                **scalars,
                seeds=np.array(seeds),
                context=context,
                scene_index=i,
                gpu=gpu,
                torch=torch.__version__,
                sample_seconds=t_sample,
            )
            os.replace(tmp, out_dir / f"{name}.npz")
            if claims:
                claims.done(name)
            print(f"{i:3d} {name}: sampling {t_sample:.1f}s, eval {time.time() - t0 - t_sample:.1f}s", flush=True)
    finally:
        if claims:
            claims.release()


# ------------------------------------------------------------------ aggregation & report
def iou_from_cm(cm: np.ndarray) -> np.ndarray:
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1) + cm.sum(-2) - tp
    return np.divide(tp, den, out=np.zeros_like(tp), where=den != 0)


def aggregate_context(dataset: str, out_dir: Path, k: int) -> tuple[int, dict, dict] | None:
    files = sorted(p for p in out_dir.glob("*.npz") if not p.name.startswith("."))
    if not files:
        return None

    def rd(p: Path):
        with np.load(p, allow_pickle=False) as z:
            return {key: z[key] for key in ("labels", "cm", *SCALARS)}

    with ThreadPoolExecutor(16) as ex:
        scenes = list(ex.map(rd, files))

    mean_label = f"mean_{k:02d}"

    mean_cms, best_cms = [], []
    mean_sc = {m: [] for m in SCALARS}
    best_sc = {m: [] for m in SCALARS}

    for z in scenes:
        lab = [str(x) for x in z["labels"]]
        seed_idx = [idx for idx, l in enumerate(lab) if l.startswith("seed=")][:k]
        m_idx = lab.index(mean_label)

        mean_cms.append(z["cm"][m_idx].sum(axis=0))
        for m in SCALARS:
            mean_sc[m].append(float(np.mean(z[m][m_idx])))

        seg_idx = seed_idx + ([idx for idx, l in enumerate(lab) if l.startswith("mean_")] if dataset == "kubric" else [])
        flat_cm = z["cm"][seg_idx].reshape(-1, *z["cm"].shape[-2:])
        best_cms.append(flat_cm[int(np.argmax(iou_from_cm(flat_cm).mean(-1)))])
        for m in SCALARS:
            v = z[m][seed_idx]
            best_sc[m].append(float(v.max() if m in ("d1", "a3") else v.min()))

    def summarize(cms, sc):
        ious = iou_from_cm(np.stack(cms).sum(0))
        return dict(
            miou=float(100.0 * ious.mean()),
            mov=float(100.0 * ious[1:].mean()),
            d1=float(100.0 * np.mean(sc["d1"])),
            abs_rel=float(np.mean(sc["abs_rel"])),
            a3=float(np.mean(sc["a3"])),
            mean_ae=float(np.mean(sc["mean_ae"])),
        )

    return len(scenes), summarize(mean_cms, mean_sc), summarize(best_cms, best_sc)


def fmt_2dp(val: float) -> str:
    return str(Decimal(repr(float(val))).quantize(Decimal("0.01"), ROUND_HALF_UP))


def report(dataset: str, out_root: Path, contexts: list[int]):
    cfg = DATASETS[dataset]
    k = len(cfg["seeds"])
    metrics = ["miou", "mov", "d1", "abs_rel", "a3", "mean_ae"]
    headers = ["mIoU", "Mov.", "d1", "AbsRel", "a3", "MeanAE"]

    lines = [
        f"# Forecasting — {dataset} (VFMF Mean / Best, k={k})",
        "",
        "| |C| | Method | Scenes | " + " | ".join(headers) + " |",
        "|---:|---|---:|" + "---:|" * len(headers),
    ]
    csv_rows = []
    for ctx in contexts:
        res = aggregate_context(dataset, out_root / dataset / f"ctx={ctx}", k)
        if res is None:
            continue
        n_scenes, mean_row, best_row = res
        for proto, label, row in (("mean", "VFMF (Mean)", mean_row), ("best", "VFMF (Best)", best_row)):
            cells = [fmt_2dp(row[m]) for m in metrics]
            lines.append(f"| {ctx} | {label} | {n_scenes}/{cfg['scenes']} | " + " | ".join(cells) + " |")
            csv_rows.append(
                dict(
                    dataset=dataset,
                    context=ctx,
                    protocol=proto,
                    scenes=n_scenes,
                    **{m: round(row[m], 4) for m in metrics},
                )
            )

    text = "\n".join(lines) + "\n"
    report_dir = out_root / dataset
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "table_forecasting.md").write_text(text)
    if csv_rows:
        with open(report_dir / "table_forecasting.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    print("\n" + text, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=list(DATASETS), required=True)
    p.add_argument("--context", default="1,2,3,4", help="comma-separated context lengths (default: 1,2,3,4)")
    p.add_argument("--seeds", help="override comma-separated seeds")
    p.add_argument("--scenes", help="override comma-separated scene indices")
    p.add_argument("--shard", help="split scenes across workers without shared FS, e.g. 0/8")
    p.add_argument("--claim", action="store_true", help="share scenes across GPUs on a shared filesystem")
    p.add_argument("--claim-stale", type=float, default=60.0, help="stale claim timeout in minutes")
    p.add_argument("--workers", type=int, default=2, help="background data loader workers")
    p.add_argument("--out", default=str(RESULTS / "forecasting"), help="output directory")
    p.add_argument("--report-only", action="store_true", help="only aggregate existing results and print table")
    args = p.parse_args()

    contexts = [int(c) for c in args.context.split(",")]
    cfg = DATASETS[args.dataset]

    if not args.report_only:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        model = load_model(cfg)
        heads = load_heads(cfg)
        for ctx in contexts:
            run_context(args, args.dataset, cfg, ctx, model, heads)

    if args.report_only or not (args.seeds or args.scenes or args.shard or args.claim):
        report(args.dataset, Path(args.out), contexts)


if __name__ == "__main__":
    main()
