# Data boundary

No medical images belong in Git. This directory contains instructions only and is ignored except for this file.

## Ten useful cancer-segmentation datasets

This list is curated for learning breadth rather than presented as an objective ranking. Always review the current official terms before use.

### 1. Medical Segmentation Decathlon

- **Targets:** ten 3D tasks, including brain tumors, liver/tumor, lung tumor, and colon cancer.
- **Format:** NIfTI.
- **License:** CC BY-SA 4.0.
- **Download:** <http://medicaldecathlon.com/>.
- **Paper:** <https://doi.org/10.1038/s41467-022-30695-9>.

### 2. KiTS23

- **Targets:** kidney, renal tumor, renal cyst.
- **Modality:** contrast-enhanced CT; 489 training cases and 110 held-out test cases.
- **License:** CC BY-NC-SA 4.0.
- **Download command:** clone and install the official repository, then run `kits23_download_data`.
- **Instructions:** <https://github.com/neheller/kits23>.

### 3. BraTS 2023

- **Targets:** glioma subregions and related brain-tumor challenge tracks.
- **Modality:** co-registered multiparametric MRI.
- **Access:** registered Synapse users must accept the dataset terms.
- **Download:** <https://www.synapse.org/Synapse:syn51514105>.
- **Challenge overview:** <https://www.med.upenn.edu/cbica/brats/>.

### 4. LiTS

- **Targets:** liver and primary or secondary liver tumors.
- **Modality:** contrast-enhanced abdominal CT from seven institutions.
- **License:** CC BY-NC-SA.
- **Access:** archived challenge page; MSD Task03 contains a related subset and is often easier to obtain.
- **Download:** <https://competitions.codalab.org/competitions/17094>.
- **Paper:** <https://doi.org/10.1016/j.media.2022.102680>.

### 5. HECKTOR 2022

- **Targets:** primary head-and-neck tumors and involved lymph nodes.
- **Modality:** paired FDG-PET and CT.
- **Access:** approval required; the legacy page currently warns that access may be paused while agreements are renewed.
- **Access page:** <https://hecktor.grand-challenge.org/Data/>.

### 6. autoPET

- **Targets:** metabolically active tumor lesions across whole-body FDG-PET/CT.
- **Scale:** 1,014 studies in the original public FDG cohort.
- **Access:** public through The Cancer Imaging Archive; TCIA terms and citation apply.
- **Download:** <https://doi.org/10.7937/gkr0-xv29>.
- **Challenge datasets:** <https://autopet-v.grand-challenge.org/datasets/>.

### 7. ISIC 2018 Task 1

- **Target:** primary skin-lesion boundary.
- **Modality:** 2D dermoscopic photographs with PNG masks.
- **Access:** direct archives; licenses are listed per challenge set.
- **Download:** <https://challenge.isic-archive.com/data/>.

### 8. MoNuSeg 2018

- **Target:** nucleus instances in H&E-stained tumor tissue across organs and hospitals.
- **Scale:** 30 training images with roughly 22,000 annotated nuclear boundaries, plus test data.
- **License:** CC BY-NC-SA 4.0.
- **Download:** <https://monuseg.grand-challenge.org/Data/>.

### 9. CAMELYON16

- **Target:** breast-cancer metastases in sentinel lymph-node whole-slide images.
- **Format:** multi-resolution TIFF slides and XML lesion contours.
- **Scale:** hundreds of gigabytes; plan storage and patch extraction before downloading.
- **Download:** <https://camelyon16.grand-challenge.org/Data/>.

### 10. NSCLC-Radiomics

- **Target:** primary gross tumor volume with selected radiotherapy structures.
- **Modality:** lung CT with DICOM SEG and RTSTRUCT.
- **Scale:** 422 subjects, approximately 35.8 GB.
- **License:** CC BY-NC 3.0.
- **Download:** <https://www.cancerimagingarchive.net/collection/nsclc-radiomics/>.

## Recommended first real run

Start with Medical Segmentation Decathlon Task03 Liver:

- labels: background `0`, liver `1`, tumor `2`;
- manageable standard layout for MONAI and nnU-Net;
- direct connection to the tutorial’s small-lesion and class-imbalance lessons.

After reviewing the terms, download the archive from the official project and extract it as `data/Task03_Liver/`. The `.gitignore` rule prevents accidental commits.

## Data selection checklist

Before download, record:

- intended learning or research question;
- patient count and independent split unit;
- modality, acquisition phase, and site count;
- label ontology and annotation purpose;
- empty-case and small-lesion prevalence;
- image format and physical geometry metadata;
- archive size and decompressed storage estimate;
- access agreement, license, citation, and redistribution limits;
- known overlap with other datasets in the experiment.

## Safety and privacy

Use only properly de-identified public data under its license. Do not place clinical exports, DICOM headers, access tokens, or institutional paths in this repository. A public dataset license does not turn an educational model into a clinical device.
