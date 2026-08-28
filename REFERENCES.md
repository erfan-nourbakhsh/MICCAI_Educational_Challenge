# Paper-to-decision trail

This tutorial is intentionally not a broad cancer-segmentation survey. Each source owns one decision.

## Frontier method guides

- **Ulrich et al. VoxTell: Free-Text Promptable Universal 3D Medical Image Segmentation.** arXiv:2511.11450, 2025. [Paper](https://arxiv.org/abs/2511.11450) · [Code](https://github.com/MIC-DKFZ/VoxTell)
- **Zhu et al. MedSAM2: Segment Anything in 3D Medical Images and Videos.** arXiv:2504.03600, 2025. [Paper](https://arxiv.org/abs/2504.03600) · [Code](https://github.com/bowang-lab/MedSAM2) · [Project](https://medsam2.github.io/)
- **Shen et al. R²-Seg: Training-Free OOD Medical Tumor Segmentation via Anatomical Reasoning and Statistical Rejection.** arXiv:2511.12691, 2025. [Paper](https://arxiv.org/abs/2511.12691) · [Code](https://github.com/Eurekashen/R2Seg)

## Tutorial foundations

1. **Ronneberger O, Fischer P, Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.** <https://arxiv.org/abs/1505.04597>  
   Decision: use a plain encoder-decoder with skip connections as the architecture teaching baseline; emphasize augmentation under limited annotations.

2. **Isensee F, Jaeger PF, Kohl SAA, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods. 2021;18:203–211.** <https://doi.org/10.1038/s41592-020-01008-z>  
   Decision: treat preprocessing, topology, patch size, training, and post-processing as a dataset-dependent system rather than architecture trivia; use nnU-Net as the strong reference baseline.

3. **Antonelli M, Reinke A, Bakas S, et al. The Medical Segmentation Decathlon. Nature Communications. 2022;13:4128.** <https://doi.org/10.1038/s41467-022-30695-9>  
   Decision: use Task03 Liver as the real-data extension because it exposes severe organ/tumor class imbalance on public 3D CT under a permissive license.

4. **Maier-Hein L, Reinke A, Godau P, et al. Metrics Reloaded: recommendations for image analysis validation. Nature Methods. 2024;21:195–212.** <https://doi.org/10.1038/s41592-023-02151-z>  
   Decision: select complementary metrics from the problem fingerprint. The tutorial separates voxel overlap, object detection, false positives, and boundary distance.

## Implementation companion

The official [MONAI tutorial repository](https://github.com/Project-MONAI/tutorials) provides full 3D training examples, deterministic setup, patch sampling, sliding-window inference, and Medical Segmentation Decathlon loaders. This repository does not duplicate that large training tutorial; it focuses on evaluation failure modes that remain easy to miss after training works.
