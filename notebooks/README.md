# Notebook curriculum

Run notebooks in numerical order. Each notebook has one job and ends with a checkpoint.

1. `00_images_labels_and_splits.ipynb`, geometry, labels, fingerprints, and patient-level splitting.
2. `01_failure_lab.ipynb`, overlap, detection, false positives, and boundary failures.
3. `02_preprocessing_and_patch_sampling.ipynb`, CT windowing, normalization, paired augmentation, and foreground-aware patches.
4. `03_losses_and_unet.ipynb`, BCE, soft Dice, Tversky, thresholds, and a readable optional PyTorch U-Net.
5. `04_training_and_sliding_window.ipynb`, deterministic cohort, baseline training, validation, and overlapping inference.
6. `05_evaluation_and_reporting.ipynb`, empty cases, subgroup reports, threshold selection, and minimum reporting standard.

Core notebooks use NumPy and Matplotlib. Notebook 03 detects whether PyTorch is installed and skips the model cell when it is absent.

```bash
python3 -m pip install -r requirements.txt
jupyter lab notebooks/
```

For PyTorch and MONAI:

```bash
python3 -m pip install -r requirements-training.txt
```

Rebuild generated notebooks after editing `scripts/build_notebooks.py`:

```bash
python3 scripts/build_notebooks.py
```
