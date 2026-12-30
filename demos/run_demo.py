#!/usr/bin/env python3
"""Run a VFMF multi-modal forecasting demo on bundled Cityscapes or Kubric scenes.

Usage:
    python demos/run_demo.py --dataset cityscapes --scene 5 --context 2 --seeds 0,1,7
    python demos/run_demo.py --dataset kubric --scene 2 --context 2 --seeds 0,1,7
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_utils import (
    DATASET_SPECS,
    REPO_ROOT,
    decode_modalities,
    load_demo_scenes,
    load_pipeline,
    sample_futures,
    save_demo_outputs,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASET_SPECS), required=True)
    parser.add_argument("--scene", type=int, default=None, help="scene index in bundled demo set")
    parser.add_argument("--context", type=int, default=2, choices=[1, 2, 3, 4], help="number of context frames")
    parser.add_argument("--seeds", default="0,1,7", help="comma-separated sampling seeds")
    parser.add_argument("--steps", type=int, default=10, help="ODE Euler integration steps")
    parser.add_argument("--rollouts", type=int, default=None, help="override number of autoregressive future steps")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: results/demos/<dataset>)")
    args = parser.parse_args()

    spec = DATASET_SPECS[args.dataset]
    seeds = [int(s) for s in args.seeds.split(",")]
    scene_idx = spec["default_scene"] if args.scene is None else args.scene

    scenes = load_demo_scenes(args.dataset, context_length=args.context)
    if not (0 <= scene_idx < len(scenes)):
        raise SystemExit(f"--scene must be in [0, {len(scenes) - 1}], got {scene_idx}")
    scene = scenes[scene_idx]

    denoiser, modalities_decoder, rgb_decoder = load_pipeline(args.dataset, device=args.device)
    f_preds = sample_futures(
        denoiser,
        dataset=args.dataset,
        context_rgbs=scene["rgb"],
        seeds=seeds,
        sampling_steps=args.steps,
        num_rollouts=args.rollouts,
        device=args.device,
    )
    samples = decode_modalities(modalities_decoder, rgb_decoder, f_preds, args.dataset, device=args.device)

    out_dir = args.out or (REPO_ROOT / "results" / "demos" / args.dataset)
    gif_path, png_path = save_demo_outputs(
        out_dir=out_dir,
        dataset=args.dataset,
        scene_name=str(scene["name"]),
        context_length=args.context,
        seeds=seeds,
        context=scene,
        samples=samples,
    )
    print(f"Saved animated grid: {gif_path}")
    print(f"Saved last-frame sheet: {png_path}")


if __name__ == "__main__":
    main()
