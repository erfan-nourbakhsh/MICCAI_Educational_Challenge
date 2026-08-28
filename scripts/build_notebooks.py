"""Generate the tutorial notebooks from readable cell definitions."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
NOTEBOOKS = ROOT / "notebooks"


def markdown(cell_id: str, source: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": source.splitlines(keepends=True)}


def code(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def write(name: str, cells: list[dict]) -> None:
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (NOTEBOOKS / name).write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


COMMON_IMPORTS = """from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
rng = np.random.default_rng(2026)
print(f"Repository root: {ROOT}")"""


write(
    "00_images_labels_and_splits.ipynb",
    [
        markdown("goal", """# 00, Images, labels, and patient splits

Segmentation fails long before a model sees a tensor. This notebook teaches how to inspect image geometry, label meaning, lesion prevalence, and patient identity before preprocessing.

**Learning outcome:** build a small data fingerprint and a leakage-safe split. No patient data is required."""),
        code("imports", COMMON_IMPORTS + "\nfrom splits import assert_disjoint, grouped_kfold"),
        markdown("geometry", """## 1. An array is not yet a medical image

A NumPy shape gives voxel counts. It does not tell us which way the patient faces, how large a voxel is, or where the volume sits in physical space. NIfTI stores those facts in an affine and header; DICOM stores them across tags and files. Losing geometry can make a numerically valid mask anatomically wrong."""),
        code("affine", """shape = (128, 128, 64)
spacing_mm = np.array([0.8, 0.8, 3.0])
affine = np.diag([*spacing_mm, 1.0])
physical_extent_mm = np.array(shape) * spacing_mm

print("shape:", shape)
print("spacing (mm):", spacing_mm)
print("physical extent (mm):", physical_extent_mm)
print("affine:\\n", affine)"""),
        markdown("labels", """## 2. Audit label values instead of guessing

Challenge labels are conventions, not universal truths. In MSD Task03, `1` is liver and `2` is tumor. In another dataset, `1` may mean tumor. First inspect unique values and class volumes, then record the mapping beside the experiment."""),
        code("label-audit", """mask = np.zeros((64, 64, 32), dtype=np.uint8)
mask[12:52, 10:54, 8:25] = 1
mask[28:36, 30:39, 14:19] = 2

voxel_volume_mm3 = float(np.prod(spacing_mm))
for label in np.unique(mask):
    voxels = int(np.sum(mask == label))
    print({"label": int(label), "voxels": voxels, "volume_ml": voxels * voxel_volume_mm3 / 1000})"""),
        markdown("fingerprint", """## 3. Create a data fingerprint

Useful fingerprints are short and actionable. They should reveal spacing variation, image size, label prevalence, lesion count, empty tumor cases, and acquisition source. A fingerprint is not a substitute for visual inspection; it tells you which cases to inspect."""),
        code("fingerprint-code", """def fingerprint(case_id, image, label, spacing):
    tumor = label == 2
    return {
        "case_id": case_id,
        "shape": tuple(image.shape),
        "spacing_mm": tuple(float(v) for v in spacing),
        "intensity_min": float(image.min()),
        "intensity_max": float(image.max()),
        "tumor_fraction": float(tumor.mean()),
        "tumor_empty": not bool(tumor.any()),
    }

image = rng.normal(70, 25, mask.shape).astype(np.float32)
fingerprint("training_001", image, mask, spacing_mm)"""),
        markdown("split", """## 4. Split patients, not slices

Two neighboring slices from one scan share anatomy and acquisition artifacts. If they land in train and validation, performance looks better without measuring generalization. Assign complete patient IDs before making crops or patches."""),
        code("split-code", """slice_rows = [
    {"patient": f"patient_{patient:02d}", "slice": z}
    for patient in range(12) for z in range(8)
]
patient_ids = [row["patient"] for row in slice_rows]
folds = grouped_kfold(patient_ids, folds=3, seed=2026)
assert_disjoint(*folds)
for index, fold in enumerate(folds):
    print(f"fold {index}:", fold)"""),
        markdown("real-loader", """## 5. Optional NIfTI loader

Run this only after downloading a dataset under its terms. The function checks that image and label grids agree. Matching array shape alone is insufficient; affine matrices must also match."""),
        code("loader", """def load_nifti_pair(image_path, label_path):
    import nibabel as nib

    image_nifti = nib.load(str(image_path))
    label_nifti = nib.load(str(label_path))
    if image_nifti.shape != label_nifti.shape:
        raise ValueError("image and label shapes differ")
    if not np.allclose(image_nifti.affine, label_nifti.affine):
        raise ValueError("image and label affines differ")
    return (
        np.asarray(image_nifti.dataobj, dtype=np.float32),
        np.asarray(label_nifti.dataobj),
        image_nifti.header.get_zooms()[:3],
    )

print("Loader defined. Add local paths when licensed data is available.")"""),
        markdown("checkpoint", """## Checkpoint

Before moving on, answer three questions for your chosen dataset:

1. What does each label value mean?
2. Which metadata defines physical geometry?
3. What is the highest independent unit that must stay inside one split?"""),
    ],
)


write(
    "02_preprocessing_and_patch_sampling.ipynb",
    [
        markdown("goal", """# 02, Preprocessing and patch sampling

Preprocessing should remove irrelevant variation without erasing the lesion. This notebook makes each decision visible: intensity window, normalization region, paired augmentation, and foreground-aware sampling."""),
        code("imports", COMMON_IMPORTS + "\nfrom patches import extract_patch, sample_centers\nfrom preprocessing import ct_window, random_flip, zscore"),
        code("synthetic-ct", """size = 128
yy, xx = np.mgrid[:size, :size]
body = ((xx - 64) / 50) ** 2 + ((yy - 64) / 44) ** 2 < 1
liver = ((xx - 72) / 31) ** 2 + ((yy - 63) / 23) ** 2 < 1
tumor = ((xx - 79) ** 2 + (yy - 57) ** 2) < 8 ** 2
image = np.full((size, size), -1000.0, dtype=np.float32)
image[body] = rng.normal(20, 20, body.sum())
image[liver] = rng.normal(75, 12, liver.sum())
image[tumor] = rng.normal(35, 8, tumor.sum())

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(image, cmap="gray"); axes[0].set_title("simulated HU-like image")
axes[1].imshow(tumor, cmap="Reds"); axes[1].set_title("tumor mask")
for axis in axes: axis.axis("off")"""),
        markdown("window", """## 1. Window for a reason

CT values have physical meaning, but a model rarely needs the entire scanner range. A window clips extreme values and allocates contrast to the tissue of interest. Record the chosen level and width; do not tune them on the test set."""),
        code("window-code", """windows = {"soft tissue": (50, 400), "liver-focused": (70, 180)}
fig, axes = plt.subplots(1, len(windows), figsize=(8, 4))
for axis, (name, (level, width)) in zip(axes, windows.items()):
    axis.imshow(ct_window(image, level, width), cmap="gray", vmin=0, vmax=1)
    axis.set_title(f"{name}\\nL={level}, W={width}")
    axis.axis("off")"""),
        markdown("normalize", """## 2. Define where statistics come from

MRI has no fixed Hounsfield scale, so z-score normalization is common. Background air or padding can dominate statistics. Compute mean and standard deviation inside a meaningful foreground, and apply the resulting transform consistently."""),
        code("normalize-code", """normalized = zscore(image, mask=body)
print("foreground mean:", normalized[body].mean().round(5))
print("foreground standard deviation:", normalized[body].std().round(5))
print("background remains outside that distribution:", normalized[~body].mean().round(2))"""),
        markdown("patches", """## 3. Random patches can learn “always background”

Small tumors occupy few voxels. Uniform patch sampling therefore returns mostly negative examples. A positive/negative sampler improves learning exposure, but the validation distribution must remain natural and include empty cases."""),
        code("patch-code", """centers = sample_centers(tumor, 8, positive_fraction=0.5, rng=rng)
fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for axis, center in zip(axes.ravel(), centers):
    patch_image = extract_patch(image, center, (32, 32))
    patch_mask = extract_patch(tumor, center, (32, 32))
    axis.imshow(patch_image, cmap="gray")
    axis.contour(patch_mask, levels=[0.5], colors=["#ef6a5b"])
    axis.set_title(f"center={center}", fontsize=8)
    axis.axis("off")
plt.tight_layout()"""),
        markdown("augment", """## 4. Spatial transforms must move image and mask together

Interpolation differs by data type: continuous images can use linear interpolation, while discrete labels need nearest-neighbor interpolation. A transform that creates fractional class IDs silently corrupts supervision."""),
        code("augment-code", """flipped_image, flipped_mask = random_flip(
    image, tumor, axis=1, probability=1.0, rng=rng
)
assert np.array_equal(flipped_mask, np.flip(tumor, axis=1))
print("paired flip preserved alignment and binary labels:", np.unique(flipped_mask))"""),
        markdown("spacing", """## 5. Resampling is a clinical tradeoff

Common spacing makes batches and receptive fields easier to reason about. It can also erase tiny lesions when thick slices are resampled. Compare lesion volumes and component counts before and after resampling. Keep original geometry so predictions can be restored for review."""),
        markdown("checkpoint", """## Checkpoint

Write down one sentence for every transform: what variation it removes, which information it might damage, and how you will test that damage."""),
    ],
)


write(
    "03_losses_and_unet.ipynb",
    [
        markdown("goal", """# 03, Losses and a small U-Net

A loss is a training signal, not a clinical objective. This notebook compares BCE, soft Dice, and Tversky losses, then defines a readable 2D U-Net in PyTorch when the optional training environment is installed."""),
        code("imports", COMMON_IMPORTS + "\nfrom losses import binary_cross_entropy_with_logits, sigmoid, soft_dice_loss, tversky_loss"),
        markdown("imbalance", """## 1. Background accuracy can be meaningless

If tumor occupies 1% of pixels, predicting background everywhere gives 99% accuracy and zero tumor utility. Overlap-aware losses increase foreground influence, but their empty-mask behavior and batch aggregation still need explicit decisions."""),
        code("loss-compare", """target = np.zeros((64, 64), dtype=float)
target[27:35, 28:36] = 1
predictions = {
    "all background": np.full_like(target, -6.0),
    "weak foreground": np.where(target, 0.5, -3.0),
    "strong foreground": np.where(target, 4.0, -4.0),
}
for name, logits in predictions.items():
    print(name, {
        "BCE": round(binary_cross_entropy_with_logits(logits, target), 4),
        "soft Dice": round(soft_dice_loss(logits, target), 4),
        "Tversky beta=.7": round(tversky_loss(logits, target, beta=.7), 4),
    })"""),
        markdown("threshold", """## 2. Training probabilities become masks through a threshold

The default threshold of 0.5 is not sacred. Select it on validation data for the intended error tradeoff, freeze it, then evaluate once on the test set. Per-case tuning leaks answers."""),
        code("curve", """logits = predictions["weak foreground"]
probability = sigmoid(logits)
for threshold in [0.2, 0.5, 0.8]:
    binary = probability >= threshold
    tp = int(np.sum(binary & (target == 1)))
    fp = int(np.sum(binary & (target == 0)))
    fn = int(np.sum(~binary & (target == 1)))
    print({"threshold": threshold, "TP": tp, "FP": fp, "FN": fn})"""),
        markdown("unet", """## 3. U-Net: context down, localization up

Each encoder stage increases contextual field while reducing spatial resolution. Skip connections return high-resolution features to the decoder. This does not guarantee correct small-lesion detection; patch sampling, spacing, loss, and evaluation remain part of the method."""),
        code("unet-code", """try:
    import torch
    from torch import nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Optional PyTorch environment not installed. Run: pip install -r requirements-training.txt")

if TORCH_AVAILABLE:
    class DoubleConv(nn.Module):
        def __init__(self, input_channels, output_channels):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 3, padding=1),
                nn.InstanceNorm2d(output_channels), nn.LeakyReLU(inplace=True),
                nn.Conv2d(output_channels, output_channels, 3, padding=1),
                nn.InstanceNorm2d(output_channels), nn.LeakyReLU(inplace=True),
            )

        def forward(self, x):
            return self.layers(x)

    class SmallUNet(nn.Module):
        def __init__(self, input_channels=1, classes=1, features=16):
            super().__init__()
            self.encoder1 = DoubleConv(input_channels, features)
            self.encoder2 = DoubleConv(features, features * 2)
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = DoubleConv(features * 2, features * 4)
            self.up2 = nn.ConvTranspose2d(features * 4, features * 2, 2, stride=2)
            self.decoder2 = DoubleConv(features * 4, features * 2)
            self.up1 = nn.ConvTranspose2d(features * 2, features, 2, stride=2)
            self.decoder1 = DoubleConv(features * 2, features)
            self.head = nn.Conv2d(features, classes, 1)

        def forward(self, x):
            skip1 = self.encoder1(x)
            skip2 = self.encoder2(self.pool(skip1))
            x = self.bottleneck(self.pool(skip2))
            x = self.decoder2(torch.cat([self.up2(x), skip2], dim=1))
            x = self.decoder1(torch.cat([self.up1(x), skip1], dim=1))
            return self.head(x)

    model = SmallUNet()
    sample = torch.zeros(2, 1, 96, 96)
    output = model(sample)
    parameters = sum(value.numel() for value in model.parameters())
    print("input:", tuple(sample.shape), "output:", tuple(output.shape), "parameters:", parameters)"""),
        markdown("guardrails", """## 4. Architecture checks before training

- Output grid must align with target grid.
- Logits go into `BCEWithLogitsLoss`; do not apply sigmoid twice.
- Multi-class targets and multi-label targets need different heads and losses.
- Normalization must work with chosen batch size.
- Parameter count and activation memory must fit deployment hardware, not only training hardware."""),
    ],
)


write(
    "04_training_and_sliding_window.ipynb",
    [
        markdown("goal", """# 04, Training loop and sliding-window inference

This notebook connects model, optimizer, batches, validation, checkpoints, and full-volume inference. The core experiment uses NumPy so every learner can run it. An optional PyTorch template shows where each responsibility belongs."""),
        code("imports", COMMON_IMPORTS + "\nfrom losses import binary_cross_entropy_with_logits, sigmoid\nfrom splits import assert_disjoint, grouped_kfold"),
        markdown("toy", """## 1. Build a deterministic toy cohort

Toy data proves code paths, not medical performance. Each case has independent noise and a circular target. Patient IDs remain attached throughout the pipeline."""),
        code("toy-data", """def make_case(case_id, size=64):
    local_rng = np.random.default_rng(case_id)
    yy, xx = np.mgrid[:size, :size]
    center = local_rng.integers(20, 44, size=2)
    radius = int(local_rng.integers(4, 11))
    mask = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius ** 2
    image = local_rng.normal(0, .7, (size, size)) + mask * 2.2
    return image.astype(np.float32), mask.astype(np.float32)

cohort = {f"patient_{i:02d}": make_case(i) for i in range(20)}
train_ids, validation_ids = grouped_kfold(list(cohort), folds=2, seed=2026)
assert_disjoint(train_ids, validation_ids)
print(len(train_ids), "training patients;", len(validation_ids), "validation patients")"""),
        markdown("baseline", """## 2. Train the smallest useful baseline

This pixel classifier uses intensity plus spatial coordinates. It cannot reason about texture or shape, which makes it a useful pipeline check. If a complex network cannot beat it under the same split and metrics, inspect the pipeline before adding architecture."""),
        code("numpy-train", """def features(image):
    height, width = image.shape
    yy, xx = np.mgrid[:height, :width]
    return np.stack([image, xx / width, yy / height, np.ones_like(image)], axis=-1)

weights = np.zeros(4)
learning_rate = 0.8
history = []
for epoch in range(60):
    gradients = np.zeros_like(weights)
    losses = []
    for patient_id in train_ids:
        image, target = cohort[patient_id]
        x = features(image)
        logits = x @ weights
        probability = sigmoid(logits)
        gradients += np.mean((probability - target)[..., None] * x, axis=(0, 1))
        losses.append(binary_cross_entropy_with_logits(logits, target))
    weights -= learning_rate * gradients / len(train_ids)
    history.append(np.mean(losses))

plt.plot(history); plt.xlabel("epoch"); plt.ylabel("training BCE"); plt.grid(alpha=.2)
print("learned weights:", weights.round(3))"""),
        markdown("validation", """## 3. Validation changes no weights

Use validation to select checkpoints, thresholds, and fixed post-processing. Log every case, not only a mean. Test data remains untouched until choices are frozen."""),
        code("validate", """validation_scores = []
for patient_id in validation_ids:
    image, target = cohort[patient_id]
    prediction = sigmoid(features(image) @ weights) >= 0.5
    intersection = np.sum(prediction & target.astype(bool))
    score = 2 * intersection / (prediction.sum() + target.sum())
    validation_scores.append((patient_id, float(score)))
print("median validation Dice:", np.median([score for _, score in validation_scores]).round(3))
print("worst cases:", sorted(validation_scores, key=lambda item: item[1])[:3])"""),
        markdown("sliding", """## 4. Sliding-window inference needs overlap blending

3D volumes often exceed GPU memory. Overlapping windows reduce seam artifacts. Accumulate probabilities and a weight map, divide once, then threshold the reconstructed volume. Restore original geometry before saving."""),
        code("sliding-code", """def sliding_window_2d(image, predictor, patch_size=32, overlap=0.5):
    stride = max(1, round(patch_size * (1 - overlap)))
    probability_sum = np.zeros_like(image, dtype=float)
    weight_sum = np.zeros_like(image, dtype=float)
    starts_y = list(range(0, max(1, image.shape[0] - patch_size + 1), stride))
    starts_x = list(range(0, max(1, image.shape[1] - patch_size + 1), stride))
    starts_y.append(max(0, image.shape[0] - patch_size))
    starts_x.append(max(0, image.shape[1] - patch_size))
    for y in sorted(set(starts_y)):
        for x in sorted(set(starts_x)):
            patch = image[y:y + patch_size, x:x + patch_size]
            probability = predictor(patch)
            probability_sum[y:y + patch_size, x:x + patch_size] += probability
            weight_sum[y:y + patch_size, x:x + patch_size] += 1
    return probability_sum / np.maximum(weight_sum, 1)

image, _ = next(iter(cohort.values()))
probability = sliding_window_2d(image, lambda patch: sigmoid(features(patch) @ weights))
print("reconstructed shape:", probability.shape, "coverage complete:", np.isfinite(probability).all())"""),
        markdown("torch-template", """## 5. Optional PyTorch ownership map

The model returns logits. The loss owns differentiable supervision. The optimizer updates only during training. Validation runs under `torch.no_grad()`. A checkpoint stores model, optimizer, epoch, split, threshold, and configuration, not only weights.

```python
for image, target in train_loader:
    optimizer.zero_grad(set_to_none=True)
    logits = model(image)
    loss = criterion(logits, target)
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    for image, target in validation_loader:
        probability = torch.sigmoid(model(image))
```
"""),
        markdown("stop", """## Stop condition

Do not add a larger model until the split is leakage-safe, one batch can overfit, inference restores geometry, every case has a metric record, and failed cases can be reopened visually."""),
    ],
)


write(
    "05_evaluation_and_reporting.ipynb",
    [
        markdown("goal", """# 05, Evaluation and honest reporting

Evaluation starts with intended use, not a leaderboard column. This notebook makes empty-case policy, threshold selection, subgroup analysis, and failure reporting explicit."""),
        code("imports", COMMON_IMPORTS + "\nfrom metrics import dice, false_positive_count, hd95, lesion_recall\nfrom reporting import summarize_cases"),
        markdown("cases", """## 1. Keep case-level records

Aggregates should be rebuildable from one row per patient. Include lesion burden and acquisition source so failures can be stratified without reopening every volume."""),
        code("case-records", """def disk(shape, center, radius):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius ** 2

records = []
for index, radius in enumerate([2, 3, 4, 6, 8, 10, 12, 14]):
    reference = disk((64, 64), (32, 32), radius)
    prediction = disk((64, 64), (33 + index % 3, 32), max(1, radius - index % 2))
    records.append({
        "case_id": f"case_{index:02d}",
        "size_group": "small" if radius <= 4 else "medium" if radius <= 8 else "large",
        "site": "A" if index < 4 else "B",
        "dice": dice(reference, prediction),
        "lesion_recall": lesion_recall(reference, prediction),
        "false_positive_px": false_positive_count(reference, prediction),
        "hd95_px": hd95(reference, prediction),
    })
records[:2]"""),
        markdown("empty", """## 2. Empty cases are part of the task

When reference and prediction are both empty, Dice is mathematically undefined. Some software returns 1, some returns NaN, and some excludes the case. None is universally correct. State the policy and report false-positive behavior on tumor-negative scans separately."""),
        code("empty-policy", """empty = np.zeros((32, 32), dtype=bool)
false_alarm = empty.copy(); false_alarm[10:14, 10:14] = True
print("both empty, perfect-policy Dice:", dice(empty, empty, empty_value=1.0))
print("both empty, excluded-policy Dice:", dice(empty, empty, empty_value=np.nan))
print("negative case with false alarm Dice:", dice(empty, false_alarm))
print("false-positive pixels:", false_positive_count(empty, false_alarm))"""),
        markdown("groups", """## 3. Stratify properties that can hide harm

Overall medians can hide poor results on small lesions or one site. Choose subgroups before inspecting test outcomes. Show counts so tiny strata are not mistaken for stable evidence."""),
        code("group-report", """for group, values in summarize_cases(records, "dice", "size_group").items():
    print(group, values)"""),
        markdown("thresholds", """## 4. Freeze the threshold on validation data

Threshold selection is a model choice. Optimize it only on validation cases and report the chosen rule. For lesion detection, also define component connectivity, minimum size, and matching criterion."""),
        code("threshold-code", """reference = disk((64, 64), (32, 32), 7)
distance = np.sqrt((np.indices(reference.shape)[1] - 34) ** 2 + (np.indices(reference.shape)[0] - 32) ** 2)
probability = np.exp(-(distance / 8) ** 2)
for threshold in np.linspace(.2, .8, 7):
    prediction = probability >= threshold
    print(round(float(threshold), 2), round(dice(reference, prediction), 3), false_positive_count(reference, prediction))"""),
        markdown("report", """## 5. Minimum report

A useful segmentation report contains:

- intended use and target definition;
- dataset provenance, inclusion criteria, and split IDs;
- preprocessing, augmentation, architecture, loss, and post-processing;
- metric definitions, spacing units, aggregation, and empty-case policy;
- median, interquartile range, per-case distribution, and planned strata;
- representative best, middle, and worst cases;
- annotation uncertainty, external-validation limits, compute, and runtime;
- a table of changes made after validation inspection.

Do not call a metric “clinical performance” without a clinical study and qualified interpretation."""),
        code("report-object", """report = {
    "intended_use": "educational algorithm evaluation only",
    "split_seed": 2026,
    "threshold": 0.5,
    "empty_case_policy": "report negative cases separately",
    "case_records": records,
    "dice_by_size": summarize_cases(records, "dice", "size_group"),
}
print("report keys:", list(report))
# Save only after replacing simulated records with verified experiment outputs:
# import json
# (ROOT / "outputs" / "evaluation.json").write_text(json.dumps(report, indent=2))"""),
        markdown("reflection", """## Reflection

Pick the worst case from each lesion-size group. Is the failure caused by detection, contour placement, unsupported prediction, or annotation ambiguity? Which additional evidence would change your conclusion?"""),
    ],
)

print("Generated 5 notebooks:")
for path in sorted(NOTEBOOKS.glob("*.ipynb")):
    print(" -", path.relative_to(ROOT))
