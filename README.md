# Microstructure2Process

**Automated Microstructure Analysis and Process History Prediction Using Deep Learning: A Case Study on Bainitic Steel**

This repository contains the code and data used to produce the analyses and
figures in the manuscript of the same title (submitted to *Integrating
Materials and Manufacturing Innovation*, IMMI). It implements an end-to-end
pipeline that segments martensite–austenite (M–A) constituents in bainitic
steel SEM micrographs, extracts quantitative morphological descriptors, and
classifies the heat-treatment condition of each specimen.

---

## Purpose

Quantitative characterization of M–A constituents is essential for
understanding microstructure–processing–property relationships in bainitic
steels, but manual analysis is slow and poorly reproducible. This project
provides an automated deep-learning framework that:

1. Segments M–A islands with a lightweight **YOLOv11n-seg** instance
   segmentation model.
2. Consolidates overlapping instance masks into clean semantic masks via a
   morphological **post-processing** step.
3. Extracts **morphological descriptors** (aspect ratio, compactness, polygon
   size, orientation angle, area fraction) per island/image and, optionally,
   combines them with deep texture features (VGG16 + PCA).
4. Trains **machine-learning classifiers** (SVM, XGBoost, TabPFN) to predict
   the processing/heat-treatment group.

## Connection to the manuscript

The notebook reproduces the segmentation evaluation and the group-wise feature
analysis reported in the **Methods** and **Results** sections of the
manuscript, including:

- Precision–recall, F1–confidence, and IoU–confidence curves comparing the raw
  YOLO output against the post-processed pipeline (manuscript §
  *Post-processing Refinement of Segmentation Masks*).
- Group-wise box plots of morphological descriptors for Datasets I, II, and III.
- 5-fold cross-validated classification accuracy by model and feature set
  (manuscript § *Classification of Microstructure Groups Using Combined
  Features*).

## Workflow

```
SEM image patches (test set)
        │
        ▼
YOLOv11n-seg instance segmentation  (bestmodel.pt)
        │
        ▼
Instance-to-semantic mask consolidation + morphological post-processing
        │
        ├──► IoU / precision / recall / F1 evaluation vs. confidence
        │
        ▼
Per-island morphological descriptors  (aspect ratio, compactness, size, angle)
        │
        ├──► Group-wise feature box plots
        │
        ▼
(Optional) Combine with VGG16+PCA texture features
        │
        ▼
SVM / XGBoost / TabPFN classification of heat-treatment group
```

## Repository structure

```
Microstructure2Process/
├── Evaluation_Code.ipynb     # Main notebook (segmentation, post-processing,
│                             #   evaluation, feature extraction, classification)
├── poly_complexity.py        # Minimum-area bounding-rectangle utility
│                             #   (adapted from D. Butterworth, 2013; BSD license)
├── requirements.txt          # Python dependencies
├── .gitignore
├── README.md
└── data/
    ├── bestmodel.pt                       # Trained YOLOv11n-seg weights
    ├── revised_annotations.csv            # Refined ground-truth M–A polygons
    ├── confidence_metrics.csv             # Post-processed pipeline metrics vs. confidence
    ├── confidence_metrics_original.csv    # Raw YOLO metrics vs. confidence
    ├── group_feature_raw.csv              # Per-island/per-image feature values
    └── Figure-Arrangement.zip             # Small auxiliary image set for the
                                           #   small-region visualization
```

### Data not included in the repository

- **`Images_Yolov11.zip`** (the 36-image test set, ~121 MB) is **not** committed
  because it exceeds GitHub's 100 MB per-file limit. It is a Roboflow YOLOv11
  export (folders `test/images`, `test/labels`, and a `data.yaml`). Obtain it
  from the corresponding author and place it at `data/Images_Yolov11.zip`, or
  extract it to a directory and point the notebook at it via the `M2P_TEST_DIR`
  environment variable.
- **`total_feature_histograms_with_stats_vgg_pca32.csv`** — the combined
  morphological + VGG16/PCA feature table consumed by the final classification
  cells — is **not** included. The morphological half is reproducible from
  `group_feature_raw.csv` and the notebook; the VGG16/PCA texture features must
  be generated/provided separately. See *Limitations* below.

## Requirements

- Python 3.9+ (developed on Google Colab, Python 3.12)
- Packages listed in [`requirements.txt`](requirements.txt):
  `ultralytics`, `opencv-python`, `numpy`, `pandas`, `shapely`,
  `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `joblib`, `tqdm`.
- Optional (final classification comparison only): `tabpfn`, `torch`.

Install with:

```bash
pip install -r requirements.txt
```

## How to run

The pipeline lives in **`Evaluation_Code.ipynb`** and can be run on Google Colab
or locally with Jupyter.

1. **Configure paths.** Run the **Configuration** cell near the top of the
   notebook. By default it resolves all paths relative to the repository root
   (`BASE_DIR = os.getcwd()`), so launching Jupyter from the repository root is
   sufficient. To override:
   ```bash
   export M2P_BASE_DIR=/path/to/Microstructure2Process
   export M2P_TEST_DIR=/path/to/extracted/test/set   # optional
   ```
   On Google Colab, run the (optional) `drive.mount` cell and set `M2P_BASE_DIR`
   to the mounted data folder.

2. **Provide the test images.** Place `Images_Yolov11.zip` in `data/` (or set
   `M2P_TEST_DIR`). The extraction cell unzips it to `Test-1/`.

3. **Run the cells top to bottom.** The notebook is organized into clearly
   labelled sections. Note that a few cells redefine `get_final_polygons` and
   are intended **only for comparison** (the markdown headers say so) — do not
   run them if you want the final post-processed pipeline.

## Expected inputs and outputs

**Inputs**
- `data/bestmodel.pt` — trained segmentation weights.
- `data/revised_annotations.csv` — refined ground-truth polygons (`image_url`,
  `polygon`, `point`).
- Extracted test images (`Test-1/test/images/*.jpg`) and `data.yaml`.
- Pre-computed metric/feature CSVs in `data/` (used by the plotting cells so
  the figures can be reproduced without re-running the full sweep).

**Outputs** (written to `BASE_DIR`, ignored by git)
- `confidence_metrics.csv` — precision/recall/F1/mean-IoU vs. confidence.
- `group_feature_raw.csv` — per-island/per-image descriptor values.
- Figure PNGs: `metrics_plot_highres.png`,
  `all_features_boxplot_bigfont_custom.png`,
  `cv_accuracy_by_model_and_features_v2.png`, etc.

## Limitations / reproducibility notes

- The final classification cells require a combined feature table
  (`total_feature_histograms_with_stats_vgg_pca32.csv`) that bundles the
  morphological descriptors with VGG16-derived, PCA-reduced texture features.
  The script that extracts the VGG16/PCA features is not part of this
  repository, so those cells will not run end-to-end without that file. The
  segmentation, post-processing, evaluation, and group-wise morphological
  analyses are fully reproducible from the included data.
- Stored notebook outputs reflect the authors' original Google Colab run.

## How to cite

If you use this code or data, please cite the manuscript:

> G. Lee, M. Kwon, and J. Kang, "Automated Microstructure Analysis and Process
> History Prediction Using Deep Learning: A Case Study on Bainitic Steel,"
> *Integrating Materials and Manufacturing Innovation* (under review).

BibTeX:

```bibtex
@article{Lee_Microstructure2Process,
  title   = {Automated Microstructure Analysis and Process History Prediction
             Using Deep Learning: A Case Study on Bainitic Steel},
  author  = {Lee, Gwonlim and Kwon, Min and Kang, Jiyun},
  journal = {Integrating Materials and Manufacturing Innovation},
  year    = {2025},
  note    = {Under review}
}
```

The bainitic-steel SEM dataset originates from Ackermann et al. (2022); please
cite their work as well when using the underlying images.

## License and attribution

- `poly_complexity.py` adapts a minimum-bounding-rectangle routine
  © 2013 David Butterworth (University of Queensland), distributed under the
  3-clause BSD license. The original copyright and license text are retained in
  the file header and must be preserved in any redistribution.
- Please contact the corresponding author (Jiyun Kang,
  `jykang@berkeley.edu`) regarding reuse of the remaining code and data.
