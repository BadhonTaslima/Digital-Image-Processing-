# SignGuard - Digital Signature Enhancement & Verification System

Classical Digital Image Processing (no deep learning) on the CEDAR offline signature dataset.
Every score, table and graph is computed from real dataset images. Nothing is hard-coded.

## 1. Setup (Windows PowerShell, inside the SignGuard folder, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.

## 2. Dataset
Copy your CEDAR images (do not rename or edit them) into
`data/raw/full_org/` (genuine: `original_<signer>_<sample>.png`) and
`data/raw/full_forg/` (forged: `forgeries_<signer>_<sample>.png`).
The loader reads signer and sample IDs from the filenames; it does not assume how many exist.

```powershell
python scripts/inspect_dataset.py
```
Check: image counts, sizes, formats, signers, files that did not match the naming pattern.

## 3. Run the experiments (creates everything the website displays)
```powershell
python -m experiments.compare_enhancement   # original vs enhanced, Otsu vs adaptive; picks best pipeline by VALIDATION EER
python -m experiments.compare_features      # 8 feature sets x Euclid/Cosine + SSIM; ROC, tables; calibrates the website
```
The first run computes features for every image (a few minutes) and caches them in `results/cache/`.
Outputs: `results/tables/*.csv`, `results/figures/*.png`.

## 4. Start the website
```powershell
streamlit run app.py
```

## 5. Evaluation protocol (no leakage)
1. Signers are split into two **disjoint** groups: validation signers and test signers (seed 42, 30% / 70%).
2. For each signer, 5 genuine samples are the **references**.
3. Queries = that signer's remaining genuine samples (positive) + all of that signer's skilled forgeries (negative).
   References are never queries; forgeries are never references.
4. Feature scaling and the decision threshold (EER point) are fitted on **validation signers only**.
5. Accuracy, FAR, FRR, AUC are reported on **test signers** with that fixed threshold. EER on the test set is the
   ranking quality of the score and is reported separately.
6. Score = mean distance to the 5 references divided by the signer's own reference spread
   (mean distance between his/her references). Only references are used for this normalisation.

Change `N_REFERENCES`, `VALIDATION_SIGNER_FRACTION`, kernel sizes, etc. in `src/config.py`.

## 6. Structure
| File | Job |
|---|---|
| `src/config.py` | all settings |
| `src/data_loader.py` | scan dataset, parse filenames, load images safely |
| `src/preprocessing.py` | grayscale, noise estimate, median/Gaussian, CLAHE, background removal, Otsu/adaptive, bbox |
| `src/enhancement.py` | enhancement pipeline, morphology, stroke-preservation analysis (SSIM, skeleton overlap...) |
| `src/normalization.py` | crop, resize, centre (centroid alignment) |
| `src/skeletonization.py` | skeleton, length, endpoints, junctions |
| `src/feature_extraction.py` | shape, HOG, texture (LBP+GLCM), stroke vectors |
| `src/similarity.py` | Euclidean, cosine, SSIM |
| `src/verification.py` | block scaling, aggregation, decision |
| `src/evaluation.py` | accuracy, FAR, FRR, EER, ROC, AUC |
| `src/protocol.py`, `src/feature_store.py`, `src/experiment_runner.py` | leak-free split, caching, experiments |

## 7. Adding ML later (SVM / KNN)
Feature blocks are produced by `extract_all()` and stored in `FeatureStore.blocks`. Build a new class that takes
`blocks` + labels (genuine = 1 / forged = 0 from training signers) and uses the same train/test signer split from
`protocol.py`. `verification.py` and `feature_extraction.py` do not need to change.

## 8. Demo checklist
1. `inspect_dataset.py`  2. Enhancement page: show every step + stroke metrics  3. Verification page: genuine query, then forged query
4. Experiment Results page: feature table, ROC, protocol  5. State limitations (similarity, not legal proof).
