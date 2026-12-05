# Visual Defect Detection and Localisation Using Machine Learning

NCI BSc (Hons) Data Science – Final Year Project 2026/27 · Camron Njock (x23363263)

A reproducible comparison of three normal-only anomaly detection methods — **PaDiM**, **PatchCore** and
**STFPM** — for detecting and localising defects on printed circuit boards (VisA PCB1–PCB4), with a
local Streamlit inspection prototype.

> **Research question.** How effectively can models trained on normal images detect and localise visual
> defects in industrial inspection, using printed circuit boards as an initial case study?

## Repository layout

```
configs/default.yaml        all experiment settings (fixed before final testing)
splits/                     FIXED train / val / test CSVs (committed; generated from VisA 1cls.csv, seed 42)
src/fyp_ad/
  visa.py                   reads the official VisA split CSV
  data.py                   dataset + the single shared preprocessing function
  audit.py                  dataset checks (readability, masks, duplicates, defect types)
  splits.py                 seeded 80/20 normal train/val split, overlap checks
  features.py               ImageNet-pretrained ResNet feature extractor
  models/padim.py           PaDiM  (Defard et al., 2020)
  models/patchcore.py       PatchCore (Roth et al., 2022)
  models/stfpm.py           STFPM  (Wang et al., 2021)
  metrics.py                image AUROC/AP/P/R/F1/FPR/FNR, pixel AUROC/AP/AUPRO@30%
  experiment.py             fit -> threshold on val -> evaluate on test -> save everything
  inference.py              loads a saved run; used by the app and the consistency check
scripts/                    audit_dataset, check_near_duplicates, make_splits, run_experiment, summarise_results, check_consistency
app/streamlit_app.py        inspection app: Inspect / Compare methods / Set up a new product
src/fyp_ad/product.py       train a detector for a new product from a folder of good images
tests/                      unit tests + an end-to-end smoke test on synthetic VisA-format data
docs/                       run guide, project status and plan
```

## Quick start

See **[docs/RUN_GUIDE.md](docs/RUN_GUIDE.md)** for the full Windows walkthrough.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q                                            # 6 tests, ~30 s
python scripts/audit_dataset.py                                # -> audit/
python scripts/check_near_duplicates.py                        # are look-alike boards real copies?
python scripts/run_experiment.py --model padim --category pcb1 --tag pilot
python scripts/summarise_results.py --tag pilot
streamlit run app/streamlit_app.py
```

## The inspection app

```bash
streamlit run app/streamlit_app.py
```

* **Inspect** - upload photos, point at a folder, or take a webcam snapshot; each image gets OK / DEFECT,
  an anomaly heatmap and a score against the product's threshold; download a CSV inspection report.
* **Compare methods** - PaDiM vs PatchCore vs STFPM on the same product (accuracy, false alarms, missed
  defects, localisation, speed, memory) with example heatmaps. The best method is the app's default.
* **Set up a new product** - give it a folder of good images (and optionally defective ones to measure
  performance); it trains, sets its own threshold and saves a detector. No labelling.

Intended user: a quality inspector at a small manufacturer. Flags are suggestions for a human, not final decisions.

## Using another domain (broad first, specialise later)

The pipeline is domain-agnostic. `scripts/make_folder_split.py` converts an MVTec-style dataset
(train/good, test/<defect>, ground_truth) or any pair of normal / defect folders (e.g. SDNET2018
cracked vs uncracked concrete) into the same split CSV. Everything else runs unchanged:

```bash
python scripts/make_folder_split.py folders --root data/SDNET2018 --category decks --normal D/UD --defect D/CD
python scripts/make_splits.py data.root=data/SDNET2018 "data.categories=[decks]" data.splits_dir=splits_sdnet
python scripts/run_experiment.py --model padim --category decks data.root=data/SDNET2018 "data.categories=[decks]" data.splits_dir=splits_sdnet
```

Datasets without pixel masks give image-level metrics only (pixel metrics are reported as NaN).

## Experimental protocol

| Item | Setting | Why |
|---|---|---|
| Data | VisA PCB1–PCB4, official `1cls.csv` split | standard benchmark protocol |
| Train | normal images only (2,891) | one-class setting |
| Validation | 20% of each category's normal training pool (723), seed 42 | threshold calibration, STFPM early stopping |
| Test | official test split, untouched (402 normal, 400 defective) | unbiased final estimate |
| Input | RGB resized to 256×256, ImageNet normalisation, **no centre crop** | cropping could remove edge defects |
| Masks | nearest-neighbour resize, binarised (>0) | preserves labels |
| Anomaly maps | upsampled to 256×256, Gaussian σ=4 | standard post-processing |
| Image threshold | 95th percentile of normal validation scores (~5% target false alarms) | no test labels used |
| Image metrics | AUROC, AP, precision, recall, F1, false-alarm rate, missed-defect rate, confusion matrix | |
| Pixel metrics | AUROC, AP, AUPRO up to 30% FPR | AUPRO weights small defects fairly |
| Efficiency | fit time, ms/image (batched and single-image), peak RAM (RSS) | practical feasibility on a CPU laptop |

Model settings follow the original papers (see `configs/default.yaml`). Any change made for resource
reasons must be decided **without looking at test results** and recorded in `docs/PROJECT_STATUS_AND_PLAN.md`.

## Implementation notes

* All three methods are implemented directly in PyTorch (no anomaly-detection library), so preprocessing,
  thresholds and timing are identical across methods.
* PaDiM accumulates the per-patch mean and covariance batch by batch, so memory does not grow with the
  number of training images.
* PatchCore selects its coreset in a 128-d random projection and keeps the pre-coreset bank in float16.
* STFPM uses SGD (lr 0.4, momentum 0.9, wd 1e-4) and early-stops on the loss of **normal validation images**.
* `scripts/check_consistency.py` confirms that the demo app reproduces the evaluation scores.

## Data and licences

* **VisA** – Zou et al. (2022), *SPot-the-Difference Self-supervised Pre-training for Anomaly Detection and
  Segmentation*, ECCV. Licence: CC BY 4.0. Data is not redistributed in this repository.
* ImageNet-pretrained ResNet weights from torchvision (see torchvision's model documentation for terms).

## References

* Bergmann, P. et al. (2019) MVTec AD – a comprehensive real-world dataset for unsupervised anomaly detection. CVPR.
* Defard, T. et al. (2020) PaDiM: a patch distribution modeling framework for anomaly detection and localization. ICPR Workshops.
* Roth, K. et al. (2022) Towards total recall in industrial anomaly detection. CVPR.
* Wang, G. et al. (2021) Student-teacher feature pyramid matching for anomaly detection. BMVC.
* Zou, Y. et al. (2022) SPot-the-Difference self-supervised pre-training for anomaly detection and segmentation. ECCV.
