# VFMF: Dense Forecasting by Generating Vision Foundation Model Features

<h2 align="center">ICML 2026</h2>

<p align="center">
  <a href="https://gabrijel-boduljak.com/" target="_blank" rel="noopener noreferrer">Gabrijel Boduljak</a> |
  <a href="https://nirvanalan.github.io/" target="_blank" rel="noopener noreferrer">Yushi Lan</a> |
  <a href="https://chrirupp.github.io/" target="_blank" rel="noopener noreferrer">Christian Rupprecht</a> |
  <a href="https://www.robots.ox.ac.uk/~vedaldi/" target="_blank" rel="noopener noreferrer">Andrea Vedaldi</a>
</p>

<div align="center">
  <span><a href="https://www.robots.ox.ac.uk/~vgg/">VGG, University of Oxford</a></span>
</div>

<div align="center">
  New in v2.0.0: see the <a href="./CHANGELOG.md">changelog</a>
</div>

<br/>

<div align="center">
  <img src="./figure1.png" alt="An overview of VFMF" width="100%" />
</div>

**An overview of our method.** Our scene forecasting method, **VFMF**, autoregressively generates diverse futures in the latent space of a foundation model, translatable into downstream modalities, such as segmentation, depth, surface normals and even RGB.

<br/>

<div align="center">
  <strong>Abstract</strong>
  <p align="left">
    Forecasting by generating RGB videos is computationally expensive, often physically implausible, and not directly actionable, since it requires translation into decision-making signals. Direct modality forecasting (e.g., predicting future segmentation) produces directly actionable outputs but fails to scale due to the need for labels. Vision Foundation Model (VFM) features offer the best of both worlds: they contain actionable semantic and geometric information that can be easily decoded from the predicted features, while requiring no labels on the downstream task for training. However, almost all existing VFM feature forecasting methods regress future features from fixed number of input frames, with evaluation predominantly on short horizons matching the training setup. We firstly show that existing regression methods struggle with forecasting from partial observations because they average over multiple plausible futures, failing to capture uncertainty in the future given the past. Interestingly, naively replacing deterministic forecasting with generative flow matching does not match the sample quality of the regression model, despite being a mathematically appropriate formulation of the forecasting task. In this work, we explain why this is the case, and we show how to optimally generate foundation model features. Our key insight is that generative modeling of VFM features requires (auto)encoding into a compact latent space suitable for diffusion. We show that this latent space preserves information more effectively than previously used alternatives, such as uncompressed feature diffusion or PCA-based compression, both for forecasting and other applications, such as image generation. Our results suggest that conditional generation of (compressed) VFM features offers a promising and scalable foundation for future scene forecasters.
  </p>
</div>

## Method

We design a model that generates future states of a scene represented in the latent space of vision foundation models (VFMs). Unlike prior works, we generate future VFM features conditioned on a *variable-length* context of past observations.

<div align="center">
  <img src="./teaser.svg" alt="VFMF architecture overview" width="100%" />
</div>

**An overview of our method VFMF.** Given RGB context frames $`\mathbf{I}_1,\dots,\mathbf{I}_t`$, we extract DINO features $`\mathbf{f}_1,\dots,\mathbf{f}_t`$ and predict the next state feature $`\mathbf{f}_{t+1}`$. Context features are compressed with a VAE along the channel dimension to produce context latents $`\mathbf{z}_1,\dots,\mathbf{z}_t`$. Those context latents are concatenated with noisy future latents $`\mathbf{z}_{t+1}`$ and passed to a conditional denoiser that denoises only the future latents $`\mathbf{z}_{t+1}`$ while leaving the context latents unchanged. This process repeats autoregressively, with a window of fixed length. Specifically, each time a new latent $`\mathbf{z}_{t+1}`$ is generated, it is appended to the context while the oldest context latent is popped. The denoised future latents are decoded back to DINO feature space by the VAE decoder. Finally, the reconstructed features can be routed to task-specific modality decoders for downstream tasks or interpretation.

---

## 1. Environment Setup

A single shared environment (`Python 3.13.5`, `PyTorch 2.8.0+cu126`, `xformers 0.0.32.post2`) is used for demos, evaluation, and training.

**Using `uv` (recommended):**
```bash
uv venv --python 3.13.5 .venv && source .venv/bin/activate
uv pip install --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu126 \
  -r environment/requirements.lock.txt
```

**Using Conda / Mamba:**
```bash
conda env create -f environment.yml
conda activate vfmf
```

Optional environment variables for download and evaluation scripts: `VFMF_WEIGHTS` (default: `weights/`), `VFMF_DATA` (default: `data/`), `VFMF_RESULTS` (default: `results/`), and `HF_HOME`.

---

## 2. Checkpoints & Datasets

### Checkpoints

Download the pretrained `.safetensors` checkpoints from [`Gabrijel/vfmf`](https://huggingface.co/Gabrijel/vfmf) (17 files, 11.9 GB: Cityscapes and Kubric VAEs, VFMF diffusion models, DPT modality heads, RGB decoders, feature/latent statistics, and DINOv2 ViT-B/14):
```bash
python scripts/download_weights.py
```

### Datasets

*(The interactive demos in `demos/` bundle sample Cityscapes and Kubric clips and do not require downloading the full benchmark datasets.)*

- **Kubric** ([`Gabrijel/vfmf-kubric`](https://huggingface.co/datasets/Gabrijel/vfmf-kubric)):
  ```bash
  # Evaluation only (42.8 GB)
  python scripts/download_data.py kubric

  # Training + evaluation (192.5 GB)
  python scripts/download_data.py kubric-all
  ```
  Each archive is checked against its SHA256 in `checksums.csv` before it is unpacked. Interrupted downloads can be re-run; finished archives are skipped.
- **Cityscapes:** Because Cityscapes is gated and cannot be redistributed publicly, obtain Cityscapes directly and follow the dataset preprocessing instructions in [DINO-Foresight](https://github.com/Sta8is/DINO-Foresight) to prepare the RGB sequences, `gtFine` train IDs, Depth Anything V2 disparity maps, and Lotus surface normals under `data/cityscapes/`.
- **ImageNet (VAE training / ReDi generation):** Clone and preprocess ImageNet exactly as in [ReDi](https://github.com/zelaki/ReDi) under `data/imagenet/`.

### Expected Directory Layout

Download, evaluation, and training scripts assume the following layout under the repository root (or `$VFMF_DATA` / `$VFMF_WEIGHTS`):

```text
data/
├── cityscapes/
│   ├── leftImg8bit_sequence/{train,test,val}/<city>/*_leftImg8bit.png  # RGB sequences (train/test for training, val for eval)
│   ├── gtFine/val/<city>/*_gtFine_labelTrainIds.png                  # 500 val labels (1024x2048 uint8, 0..18, 255=ignore)
│   ├── leftImg8bit_sequence_depthv2/val/<city>/*_leftImg8bit_depthv2.png  # 500 depth maps (1024x2048 uint8)
│   └── leftImg8bit_normals/val/<city>/*_leftImg8bit.npy              # 500 normals (1024x2048x3 float32 in [0,1])
├── kubric_multi_gt_benchmark/                                        # Multi-GT Kubric forecasting benchmark
│   └── master_seed={42,7919}/scene=*/rollout=*/                      # 128 scenes x 64 rollouts (rgba/seg/depth/normal + data_ranges.json)
├── google_kubric/movi_a/256x256/                                     # Kubric MOVi-A (24 frames/video)
│   ├── train/<video>/                                                # 9,703 videos (training)
│   └── validation/<video>/                                           # 250 videos (reconstruction, training validation)
│       └── {000..023}_{rgb.png,segmentation.npy,depth.npy,normals.npy} + metadata.yaml
└── imagenet/                                                         # ReDi-preprocessed ImageNet (VAE training only)
    └── {train,test}/images/<shard>/img*.png

weights/
├── dinov2/dinov2_vitb14_reg4.safetensors
├── vae/{cityscapes/convnext_l_beta0.01,kubric/convnext_b_beta0.01}.safetensors
├── vfmf/{cityscapes,kubric}/vae.safetensors
├── heads/{cityscapes,kubric}/vae/{segmentation,depth,normals}.safetensors
├── rgb/{cityscapes,kubric}/vae.safetensors
└── stats/{cityscapes,kubric}/{dino_features,vae_latents}.safetensors
```

---

## 3. Demos

After downloading checkpoints (`python scripts/download_weights.py`), sample multi-modal futures (RGB, semantic segmentation, depth, and surface normals) directly on the bundled Cityscapes and Kubric clips.

**Command-line script** (saves an animated grid `.gif` and last-frame comparison `.png` under `results/demos/`):
```bash
python demos/run_demo.py --dataset cityscapes --scene 5 --context 2 --seeds 0,1,7
python demos/run_demo.py --dataset kubric --scene 2 --context 2 --seeds 0,1,7
```

**Interactive Jupyter notebooks** (no path edits required):
- `demos/cityscapes_demo.ipynb`
- `demos/kubric_demo.ipynb`

---

## 4. Evaluation (Forecasting & Reconstruction)

All code uses the vendored DINOv2 implementation in `third_party/dinov2`. Evaluation metrics were measured on **NVIDIA H100** GPUs; minor numerical differences may occur on other GPU architectures due to CUDA RNG differences.

### Reconstruction

Runs on a single GPU (~30 s Cityscapes, ~30 s Kubric on H100):
```bash
python eval/eval_reconstruction.py --dataset cityscapes
python eval/eval_reconstruction.py --dataset kubric
```

### Dense Forecasting

Runs across initial context lengths $|C| \in \{1, 2, 3, 4\}$ (`500` scenes $\times$ `32` samples on Cityscapes; `128` scenes $\times$ `64` samples on Kubric):
```bash
# Single GPU (resumable if interrupted)
python eval/eval_forecasting.py --dataset cityscapes --context 1,2,3,4
python eval/eval_forecasting.py --dataset kubric --context 1,2,3,4
```

To parallelize across an 8×H100 node (shared filesystem):
```bash
for gpu in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$gpu python eval/eval_forecasting.py --dataset cityscapes --context 1,2,3,4 --claim &
done
wait
python eval/eval_forecasting.py --dataset cityscapes --context 1,2,3,4 --report-only

for gpu in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$gpu python eval/eval_forecasting.py --dataset kubric --context 1,2,3,4 --claim &
done
wait
python eval/eval_forecasting.py --dataset kubric --context 1,2,3,4 --report-only
```

To shard across multiple nodes without a shared filesystem, pass `--shard <i>/<N>` to each worker, collect the scene `.npz` files into `results/forecasting/<dataset>/ctx=<c>/`, and run `--report-only`.

---

## 5. Training

Training scripts and Hydra configs are provided under `vae/` and `diffusion/`. Both Cityscapes and Kubric use two-stage training (VAE followed by latent flow-matching diffusion); ImageNet uses the VAE stage only as a drop-in replacement for PCA in [ReDi](https://github.com/zelaki/ReDi).

### Cityscapes & Kubric

Kubric training needs the full Kubric data (`python scripts/download_data.py kubric-all`) and the downloaded weights (`python scripts/download_weights.py kubric`).

#### Stage 1: VAE

DINOv2 feature statistics are included with `scripts/download_weights.py` (or compute them from your training split with `cd vae && python compute_stats.py --dataset <cityscapes|kubric> --mode dino`).

```bash
cd vae

# Cityscapes (ConvNeXt-L, 16-ch latent, beta=0.01)
CONFIG_NAME=cityscapes.yaml torchrun --standalone --nproc_per_node=8 train.py

# Kubric MOVi-A (ConvNeXt-B, 16-ch latent, beta=0.01)
CONFIG_NAME=kubric.yaml torchrun --standalone --nproc_per_node=8 train.py
```

#### Stage 2: VFMF Latent Flow-Matching Diffusion

If training diffusion with your own Stage 1 VAE checkpoint instead of the downloaded weights, first compute its latent statistics:
```bash
cd vae
python compute_stats.py --dataset <cityscapes|kubric> --mode latent \
  --vae-ckpt ../outputs/vae/<cityscapes|kubric>/<run>/checkpoints/best.pt
```

Then train the autoregressive latent flow-matching model:
```bash
cd diffusion

# Cityscapes (variable-length context, ConvNeXt-L VAE)
CONFIG_PATH=$(pwd)/configs/cityscapes CONFIG_NAME=vfmf_vae.yaml \
  torchrun --standalone --nproc_per_node=8 train.py

# Kubric (variable-length context, ConvNeXt-B VAE)
CONFIG_PATH=$(pwd)/configs/kubric CONFIG_NAME=vfmf_vae.yaml \
  torchrun --standalone --nproc_per_node=8 train.py
```

Override dataset paths, VAE checkpoints, or logging via Hydra CLI arguments, e.g.:
`data.dataset_root=/path/to/data vae.ckpt_path=/path/to/best.pt training.wandb=true`.

### ImageNet (VAE Only, for ReDi)

To reproduce ImageNet 256×256 generation, clone and preprocess ImageNet exactly as in [ReDi](https://github.com/zelaki/ReDi), train our 8-channel DINOv2 VAE below, and replace ReDi's PCA features with the precomputed VAE latents:

```bash
cd vae

# 1. Compute DINOv2 ViT-B/14 feature statistics on ReDi-preprocessed ImageNet
python compute_stats.py --dataset imagenet --mode dino

# 2. Train ConvNeXt-B VAE (8-ch latent, beta=0.01; override model.beta=0.001 as needed)
CONFIG_NAME=imagenet.yaml torchrun --standalone --nproc_per_node=8 train.py

# 3. Precompute VAE latents per ReDi shard (drop-in replacement for PCA features in ReDi)
CONFIG_NAME=imagenet.yaml python precompute_latents.py \
  +input_dir=../data/imagenet/train/images/<shard> \
  +ckpt_path=../outputs/vae/imagenet/raw_convnext_isotropic_base_VAE_beta0.01/checkpoints/best.pt \
  +batch_size=256 +device=cuda:0
```

---

## Acknowledgements

This repository is based on:
- [DINO-Foresight](https://github.com/Sta8is/DINO-Foresight)
- [VGGT](https://github.com/facebookresearch/vggt)

---

## License

Our code is released under the [MIT License](LICENSE). Some files are adapted from other projects and keep their original licenses, which are not all MIT. In particular, `diffusion/models/rgb/dpt_head.py` is under the [VGGT License](licenses/VGGT_LICENSE.txt), and two small classes in `diffusion/models/dino_foresight_dit.py` come from DiT, which is [CC BY-NC 4.0](licenses/DiT_LICENSE.txt) (non-commercial). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the full list.

---

## Citation

If you find this work useful, please cite:

```bibtex
@InProceedings{pmlr-v306-boduljak26a,
  title =      {{VFMF}: Dense Forecasting by Generating Vision Foundation Model Features},
  author =       {Boduljak, Gabrijel and Lan, Yushi and Rupprecht, Christian and Vedaldi, Andrea},
  booktitle =      {Proceedings of the 43rd International Conference on Machine Learning},
  pages =      {8732--8759},
  year =      {2026},
  editor =      {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume =      {306},
  series =      {Proceedings of Machine Learning Research},
  month =      {06--11 Jul},
  publisher =    {PMLR},
  pdf =      {https://raw.githubusercontent.com/mlresearch/v306/main/assets/boduljak26a/boduljak26a.pdf},
  url =      {https://proceedings.mlr.press/v306/boduljak26a.html}
}
```
