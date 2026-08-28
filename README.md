<p align="center">
  <a href="https://conferences.miccai.org/2026/">
    <img src="assets/miccai2026-logo.png" width="300" alt="MICCAI 2026 conference logo">
  </a>
</p>

<h1 align="center">Pixels to Patients</h1>

<p align="center">
  <strong>An interactive course for learning what cancer-segmentation scores hide.</strong>
</p>

<p align="center">
  MICCAI Educational Challenge 2026<br>
  <strong>Erfan Nourbakhsh</strong><br>
  University of Texas at San Antonio
</p>

<p align="center">
  <a href="https://erfan-nourbakhsh.github.io/MICCAI_Educational_Challenge/"><strong>Open interactive course</strong></a>
  ·
  <a href="datasets.html"><strong>Explore datasets</strong></a>
  ·
  <a href="papers.html"><strong>Read frontier-paper guides</strong></a>
  ·
  <a href="slides.pdf"><strong>View presentation slides</strong></a>
  ·
  <a href="notebooks/"><strong>Run notebooks</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter Notebook">
  <img src="https://img.shields.io/badge/NumPy-2.1-013243?logo=numpy&logoColor=white" alt="NumPy 2.1">
  <img src="https://img.shields.io/badge/PyTorch-optional-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch optional">
  <img src="https://img.shields.io/badge/MONAI-optional-65B9E8" alt="MONAI optional">
  <a href="slides.pdf"><img src="https://img.shields.io/badge/Presentation-13%20slides-EF6A5B?logo=adobeacrobatreader&logoColor=white" alt="13-slide presentation"></a>
  <img src="https://img.shields.io/badge/Tests-15%20passing-1F6B55" alt="15 tests passing">
  <img src="https://img.shields.io/badge/License-MIT-B9F4D4" alt="MIT license">
</p>

<p align="center">
  <img src="assets/readme-preview.png" width="100%" alt="Pixels to Patients interactive website showing a simulated CT scan and cancer-segmentation lesson">
</p>

## One high Dice score. One missed cancer.

A segmentation model can overlap a large tumor almost perfectly, miss a small satellite lesion entirely, and still receive an impressive global Dice score. That is the failure this course makes visible.

Instead of presenting segmentation as a sequence of formulas, **Pixels to Patients** lets learners break predictions deliberately, watch complementary metrics disagree, inspect the responsible code, and connect each observation to a modeling or reporting decision.

By the end, learners can move from a NIfTI volume to a defensible evaluation report without confusing numerical performance with clinical suitability.

## What makes this course different?

| Experience | What the learner does | Why it matters |
|---|---|---|
| **Interactive failure lab** | Shifts boundaries, removes a lesion, and adds false positives | Shows why Dice alone cannot describe clinical error |
| **Six runnable notebooks** | Builds the workflow from image geometry to reporting | Connects every lesson to inspectable Python code |
| **Ten-dataset atlas** | Compares CT, MRI, PET/CT, dermoscopy, and pathology data | Prevents choosing data by popularity alone |
| **Three frontier-paper guides** | Studies VoxTell, MedSAM2, and R²-Seg with figures and equations | Connects fundamentals to current research directions |
| **Presentation deck** | Follows the course narrative in 13 focused slides | Supports classroom teaching and competition presentation |
| **Failure-first evaluation** | Reports overlap, lesion detection, false positives, and boundaries | Keeps patient-relevant failures visible beside averages |

## Choose your path

### 20-minute visual path

Open the [interactive website](https://erfan-nourbakhsh.github.io/MICCAI_Educational_Challenge/), try all four failure presets, compare five metrics, and complete the clinical-decision checkpoint.

### 90-minute practical path

Run notebooks 00–05 in order. Each notebook is independent, CPU-friendly, and ends with a decision checkpoint.

### Research path

Choose a dataset from the [dataset atlas](datasets.html), replace simulated arrays with licensed local data, reproduce the baseline, and audit performance by lesion size, site, empty cases, and boundary quality.

## Presentation slides

The repository includes a 13-slide companion deck for presenting the central lesson, interactive workflow, datasets, and evaluation strategy.

<p align="center">
  <a href="slides.pdf"><strong>Open presentation slides (PDF)</strong></a>
</p>

## Course map

```text
Medical image
    │
    ├── inspect geometry, labels, prevalence, and provenance
    ├── split by patient before creating slices or patches
    ├── preprocess images and labels as a synchronized pair
    ├── sample informative patches without changing test prevalence
    ├── train a transparent U-Net baseline
    ├── reconstruct volumes with sliding-window inference
    └── report overlap, lesions, false positives, boundaries, and failures
```

## Notebook curriculum

| # | Notebook | Main question | Open |
|---:|---|---|---|
| 00 | **Images, labels, and splits** | What does a medical image contain beyond its pixel array? | [GitHub](notebooks/00_images_labels_and_splits.ipynb) · [Colab](https://colab.research.google.com/github/erfan-nourbakhsh/MICCAI_Educational_Challenge/blob/main/notebooks/00_images_labels_and_splits.ipynb) |
| 01 | **Failure lab** | How can high overlap hide a missed lesion? | [GitHub](notebooks/01_failure_lab.ipynb) · [Colab](https://colab.research.google.com/github/erfan-nourbakhsh/MICCAI_Educational_Challenge/blob/main/notebooks/01_failure_lab.ipynb) |
| 02 | **Preprocessing and patch sampling** | Which transforms preserve meaning, and which can destroy it? | [GitHub](notebooks/02_preprocessing_and_patch_sampling.ipynb) · [Colab](https://colab.research.google.com/github/erfan-nourbakhsh/MICCAI_Educational_Challenge/blob/main/notebooks/02_preprocessing_and_patch_sampling.ipynb) |
| 03 | **Losses and U-Net** | How do BCE, Dice, and Tversky respond to imbalance? | [GitHub](notebooks/03_losses_and_unet.ipynb) · [Colab](https://colab.research.google.com/github/erfan-nourbakhsh/MICCAI_Educational_Challenge/blob/main/notebooks/03_losses_and_unet.ipynb) |
| 04 | **Training and sliding-window inference** | Who owns validation, checkpoints, and reconstructed probabilities? | [GitHub](notebooks/04_training_and_sliding_window.ipynb) · [Colab](https://colab.research.google.com/github/erfan-nourbakhsh/MICCAI_Educational_Challenge/blob/main/notebooks/04_training_and_sliding_window.ipynb) |
| 05 | **Evaluation and reporting** | What evidence belongs beside an average score? | [GitHub](notebooks/05_evaluation_and_reporting.ipynb) · [Colab](https://colab.research.google.com/github/erfan-nourbakhsh/MICCAI_Educational_Challenge/blob/main/notebooks/05_evaluation_and_reporting.ipynb) |

See the [notebook guide](notebooks/README.md) for execution order and commands.

## Technology used

| Tool | Role in the course |
|---|---|
| **Python 3.11** | Reference runtime for notebooks, utilities, and tests |
| **NumPy** | Transparent array operations, simulated masks, losses, and baseline code |
| **Matplotlib** | Notebook figures and failure visualizations |
| **NiBabel** | Optional NIfTI loading and physical-geometry inspection |
| **JupyterLab** | Executable lesson environment |
| **PyTorch** | Optional U-Net training extension |
| **MONAI** | Optional medical-imaging pipeline extension |
| **HTML, CSS, JavaScript** | Dependency-free interactive website and live metric calculations |
| **GitHub Pages** | Static deployment without a server-side application |
| **Python unittest** | Regression tests for metrics and learning utilities |

## Run locally

### Website

No build step or JavaScript package is required.

```bash
git clone https://github.com/erfan-nourbakhsh/MICCAI_Educational_Challenge.git
cd MICCAI_Educational_Challenge
python3 -m http.server 8000
```

Open <http://localhost:8000>.

### Notebooks

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
jupyter lab notebooks/
```

Core lessons use deterministic simulated arrays and run on CPU. Simulation keeps mechanics visible and repository small; it does not count as medical evidence.

Optional PyTorch and MONAI environment:

```bash
python3 -m pip install -r requirements-training.txt
```

### Tests

```bash
python3 -m unittest discover -s tests -v
```

## Five metrics, five questions

| Metric | Question answered | Important blind spot |
|---|---|---|
| **Dice** | How much do prediction and reference overlap? | Large structures can dominate small missed lesions |
| **IoU** | How strict is total overlap? | Still aggregates all foreground voxels |
| **Lesion recall** | How many separate lesions were detected? | Does not measure contour quality |
| **False-positive burden** | How much unsupported foreground was predicted? | Needs physical-volume reporting for real scans |
| **HD95** | How far apart are most boundary points? | Depends on spacing and empty-case policy |

No single row chooses deployment. Intended use, error cost, subgroup behavior, calibration, and expert review remain necessary.

## Ten-dataset atlas

The [interactive dataset atlas](datasets.html) compares official access, modality, target, format, scale, licensing, and teaching value.

| Volumetric radiology | Other imaging scales |
|---|---|
| Medical Segmentation Decathlon | ISIC 2018 Task 1 |
| KiTS23 | MoNuSeg 2018 |
| BraTS 2023 | CAMELYON16 |
| LiTS | NSCLC-Radiomics |
| HECKTOR 2022 |  |
| autoPET |  |

These datasets are a curated learning set, not an objective ranking. Read [data access and provenance notes](data/README.md) before downloading or combining data.

## Frontier methods

Three detailed pages connect course fundamentals to current segmentation research:

- **[VoxTell](papers/voxtell.html):** free-text-prompted 3D segmentation with repeated multi-scale vision–language fusion.
- **[MedSAM2](papers/medsam2.html):** prompt propagation through 3D images and videos using streaming memory.
- **[R²-Seg](papers/r2seg.html):** training-free OOD tumor segmentation using anatomical reasoning and statistical rejection.

Each guide includes architecture figures, equations, implementation details, failure modes, and a reproduction audit. See the [side-by-side comparison](papers.html) and [paper-to-decision trail](REFERENCES.md).

## Real-data extension

Task03 Liver from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) is the recommended first 3D extension. It contains portal-venous CT scans with liver and tumor labels and exposes severe organ–tumor size imbalance.

```text
data/Task03_Liver/
├── imagesTr/
│   └── liver_0.nii.gz
└── labelsTr/
    └── liver_0.nii.gz
```

Keep medical datasets outside Git. Follow each dataset's license, provenance, privacy, and ethical-use terms.

## Repository structure

```text
.
├── index.html                 # interactive failure lab and learning path
├── datasets.html              # ten-dataset atlas
├── papers.html                # frontier-method comparison
├── papers/                    # VoxTell, MedSAM2, and R²-Seg guides
├── slides.pdf                 # 13-slide companion presentation
├── notebooks/                 # six-part executable curriculum
├── src/                       # metrics and learning utilities
├── tests/                     # 15 regression tests
├── assets/                    # MICCAI logo, preview, and attributed figures
├── data/README.md             # access, licensing, and provenance notes
├── REFERENCES.md              # paper-to-decision trail
└── .github/workflows/         # GitHub Pages deployment
```

## Scope and responsible use

This repository is educational. It makes no clinical-performance claim, contains no patient data, and produces no output suitable for diagnosis or treatment. Any real-data experiment must preserve patient-level separation, dataset licensing, provenance, and an explicit evaluation protocol.

## License

Source code is available under the MIT License. Tutorial text and original visuals are available under CC BY 4.0. See [LICENSE.md](LICENSE.md).
