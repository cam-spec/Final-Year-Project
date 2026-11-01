# Run guide – ASUS Zenbook (Windows, CPU only)

Everything below is run in **PowerShell** from the repository folder. Estimated total hands-on time
for steps 1–5: about an hour, plus waiting for runs.

---

## 1. Set up the environment (once)

```powershell
cd C:\Users\<you>\Projects\fyp-visual-anomaly        # wherever you unzipped / cloned it
python -m venv .venv
.\.venv\Scripts\Activate.ps1                          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q                                    # expect: 6 passed
```

Put the project in a normal local folder, **not inside OneDrive** – OneDrive "files on demand" makes reading
thousands of images slow and can lock files mid-run. Then `git init` and commit (see step 7).

## 2. Put the data in place

You already have `VisA_20220922` extracted in OneDrive. Copy (don't move) the whole folder to
`data\VisA` inside the project so you have:

```
data\VisA\split_csv\1cls.csv
data\VisA\pcb1\Data\Images\Normal\*.JPG
data\VisA\pcb1\Data\Images\Anomaly\*.JPG
data\VisA\pcb1\Data\Masks\Anomaly\*.png
data\VisA\pcb1\image_anno.csv
... pcb2, pcb3, pcb4
```

(Only pcb1–pcb4 are needed. If `split_csv` is missing, download `1cls.csv` from
github.com/amazon-science/spot-diff → `split_csv/`.)
If you keep the data elsewhere, add `data.root=D:/path/to/VisA` to every command instead.

**Confirm the split file is the official one** (should print `A48557E6033318CB...`):

```powershell
(Get-FileHash data\VisA\split_csv\1cls.csv -Algorithm SHA256).Hash
```

The `splits\` folder in the repo was generated from that exact file. Re-running
`python scripts/make_splits.py` must reproduce it byte for byte – check with `git status` (no changes = reproducible).

The `mvtec_ad_2` download (30 GB) is outside the agreed scope; leave it out of the project folder.

## 3. Audit the dataset → evidence for the midpoint

```powershell
python scripts/audit_dataset.py
```

Outputs in `audit\`:

| File | Use |
|---|---|
| `audit_summary.csv` | counts per category/split/label, unreadable files, bad masks, image sizes, median defect area |
| `audit_findings.json` | duplicates (exact + near), duplicates crossing train/test, files not in CSV, defect types per category |
| `audit_per_image.csv` | one row per image (keep for reproducibility) |
| `examples.png` | normal vs defective examples with mask overlay – put in the midpoint report |

Expected: 4,416 images (4,016 normal, 400 anomalous), 0 unreadable, 0 bad masks.
**Near duplicates** are only *candidates* (aligned PCB photos look alike) – open a few and record what you
find. An *exact* duplicate crossing train and test is a leakage problem: record it and tell me.

## 4. Pilot: one category, one model

```powershell
python scripts/run_experiment.py --model padim --category pcb1 --tag pilot
```

The first run downloads the ImageNet weights (~45 MB for ResNet18, ~260 MB for WideResNet50).
Each run writes `results\pcb1\padim\<timestamp>_pilot\`:

* `metrics.json` – all metrics + fit time, ms/image, peak RAM, your hardware/software versions
* `scores.csv` – every test and validation image's score and flag
* `figures\` – detected defects, missed defects, false alarms (image | mask | heatmap), score histogram, ROC/PR
* `model.pt`, `config.yaml`

**Sanity check:** compare image and pixel AUROC with published VisA PCB results (Zou et al. 2022 tables;
the anomalib benchmark tables). Being in the same region is expected; being far below (e.g. image AUROC near 0.5)
means a bug – send me the `metrics.json` and figures.

## 5. Pilot the other two models

```powershell
python scripts/run_experiment.py --model patchcore --category pcb1 --tag pilot
python scripts/run_experiment.py --model stfpm --category pcb1 --tag pilot
```

What to watch:

* **PatchCore** (WideResNet50): heaviest on memory – expect a few GB. If it fails with out-of-memory, close
  other apps first; if it still fails, run with `models.patchcore.backbone=resnet18 models.patchcore.feature_dim=384`
  and record it as a resource-driven change.
* **STFPM** trains a network on CPU. It prints a line per epoch; early stopping usually ends it before 100 epochs.
  Expect roughly 30–60 s per epoch, so possibly around an hour. Leave the laptop plugged in and stop it from sleeping.
  If it's far too slow, use `models.stfpm.epochs=50` and record it.

Then:

```powershell
python scripts/summarise_results.py --tag pilot              # -> results\comparison.csv / .md / chart
python scripts/check_consistency.py results\pcb1\padim\<run>  # app = evaluation? expect PASS
streamlit run app\streamlit_app.py                           # demo in the browser
```

## 6. Decide scope, then the full run

The pilot answers "is the three-model comparison feasible on this laptop?" using **time and memory
only**. Do not change model settings because a test score looks low – that would be tuning on the
test set. Record the decision in `docs/PROJECT_STATUS_AND_PLAN.md` (Decision log), then:

```powershell
python scripts/run_experiment.py --model all --category all --tag final
python scripts/summarise_results.py --tag final
```

## 7. Version control (do this on day one)

```powershell
git init
git add .
git commit -m "Initial pipeline, fixed splits"
```

Create a **private** GitHub repo and push. `data\` and `model.pt` files are ignored by `.gitignore`.
Commit after each meaningful step; the commit history is process-portfolio evidence.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `RuntimeError ... DataLoader worker` on Windows | add `data.num_workers=0` |
| very slow image loading | data is inside OneDrive – copy it to a local folder |
| `FileNotFoundError: splits/...` | run from the repo root, or run `scripts/make_splits.py` |
| out of memory | close other apps; `data.batch_size=8`; see PatchCore note above |
| weights download fails | check internet; weights cache in `%USERPROFILE%\.cache\torch` |
