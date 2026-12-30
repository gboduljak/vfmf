# Changelog

## v2.0.0 (2026-12-30)

Cleaned up code and checkpoints, added evaluation code, released benchmark data, and added training instructions.

### Added
- Evaluation code to reproduce the VFMF reconstruction and forecasting results on Cityscapes and Kubric (`eval/`).
- Kubric data on Hugging Face ([`Gabrijel/vfmf-kubric`](https://huggingface.co/datasets/Gabrijel/vfmf-kubric)): the forecasting benchmark with 64 futures per scene, and MOVi-A train and validation.
- Scripts that download and verify checkpoints and data (`scripts/`).
- Command-line demo (`demos/run_demo.py`). The demos no longer need path edits.
- Training instructions for the diffusion models and the VAE.
- Locked environment, MIT license and third-party notices.

### Changed
- Smaller checkpoints: the download is now about 12 GB instead of 46.8 GB. We removed optimizer state, training metadata and unused modality heads, and converted the files to `.safetensors` for safe loading.
- `world-model/` is now `diffusion/`, and the demos are in `demos/`.
- DINOv2 is included in `third_party/`.

### Fixed
- Fixes [#3](https://github.com/gboduljak/vfmf/issues/3).

### Removed
- Unused code and configs.

## v1.0.0

Initial version: demo notebooks, model code, VAE training code, and Cityscapes and Kubric checkpoints.
