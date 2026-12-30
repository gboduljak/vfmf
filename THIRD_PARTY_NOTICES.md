# Third-party notices

The [MIT License](LICENSE) covers the code written for VFMF. The files below contain code adapted from other projects. That code stays under its original license, and copies of the licenses are in [`licenses/`](licenses/). All listed files were modified for VFMF, except `third_party/dinov2`.

| Files | Adapted from | License |
|---|---|---|
| `diffusion/models/rgb/dpt_head.py` | [VGGT](https://github.com/facebookresearch/vggt), itself based on Depth Anything V2 | [VGGT License](licenses/VGGT_LICENSE.txt) |
| `diffusion/models/dpt.py` | [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), via DINO-Foresight | [Apache 2.0](licenses/Depth-Anything-V2_LICENSE.txt) |
| `vae/models/convnext.py`, `diffusion/models/vae/convnext.py` | [ConvNeXt](https://github.com/facebookresearch/ConvNeXt) | [MIT](licenses/ConvNeXt_LICENSE.txt) |
| `diffusion/models/dino_foresight_dit.py`, `diffusion/models/rgb/attention_masked.py`, `diffusion/recipe.py`, `diffusion/selection.py`, and the dataset loaders in `diffusion/datasets/` and `vae/datasets/` | [DINO-Foresight](https://github.com/Sta8is/DINO-Foresight) | [MIT](licenses/DINO-Foresight_LICENSE.txt) |
| `TimestepEmbedder` and `FinalLayer` in `diffusion/models/dino_foresight_dit.py` | [DiT](https://github.com/facebookresearch/DiT) | [CC BY-NC 4.0](licenses/DiT_LICENSE.txt) (non-commercial) |
| `timestep_embedding` in `diffusion/models/dino_foresight_dit.py` | [GLIDE](https://github.com/openai/glide-text2im) | [MIT](licenses/GLIDE_LICENSE.txt) |
| `vae/models/diagonal_gaussian.py`, `diffusion/models/vae/diagonal_gaussian.py` | [Latent Diffusion](https://github.com/CompVis/latent-diffusion) | [MIT](licenses/latent-diffusion_LICENSE.txt) |
| `third_party/dinov2/` | [DINOv2](https://github.com/facebookresearch/dinov2) (unmodified copy) | [Apache 2.0](third_party/dinov2/LICENSE); its Cell-DINO and XRay-DINO parts, which VFMF does not use, have their own license files in that folder |
