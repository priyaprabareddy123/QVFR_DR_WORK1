[README.md](https://github.com/user-attachments/files/36200986/README.md)
# Objective 1: QVFN for diabetic retinopathy (Google Colab Pro pipeline)

**Quantum Variational Fusion Network (QVFN)** for multimodal (fundus + OCT + retinal biomarkers)
diabetic retinopathy grading and DME risk prediction. The code is split into five stages, and each stage
saves everything to Google Drive and picks up where it stopped after a disconnect.

## 1. Setup (one time, about 5 minutes)

1. Unzip the archive and upload the whole **`Priyanga_QVFN_DR`** folder to the root of **My Drive**,
   so that the path is `My Drive/Priyanga_QVFN_DR/code/qvfn_dr/...`.
2. In Drive, open `Priyanga_QVFN_DR/notebooks/00_run_all.ipynb` with **Google Colaboratory**.
3. Go to *Runtime > Change runtime type*, choose a **GPU** (T4 is enough, L4 or A100 is faster) and **High-RAM**.
4. Choose *Runtime > Run all*. Allow Drive access when Colab asks.

The dataset is downloaded automatically by stage 1 (a public GitHub repository of about 0.9 GB, cloned to the
Colab VM disk rather than Drive). Nothing else needs to be downloaded.

## 2. Run order

| Notebook | Stage | What it does | Runtime (approx.) | Runtime type |
|---|---|---|---|---|
| `01_preprocessing.ipynb` | 1 | Clone dataset, FOV crop + CLAHE (fundus), NLM denoising + intensity normalisation (OCT), paired eye cohort, patient-level stratified 5-fold split | 5-15 min | CPU or GPU |
| `02_segmentation.ipynb` | 2 | Vessels, optic disc, fovea, exudates, red lesions (fundus); ILM-RPE retina band, fluid, hyper-reflective foci (OCT); 22 biomarkers | 15-25 min | CPU or GPU |
| `03_feature_extraction_selection.ipynb` | 3 | EfficientNet-B0 / ResNet-18 fine-tuned per fold (training patients only), embeddings, feature selection (none / ANOVA / MI / mRMR / LASSO) | 30-60 min on T4 | **GPU** |
| `04_classification.ipynb` | 4 | QVFN, quantum-kernel SVM, classical fusion MLP, LR, SVM, RF, XGBoost, k-NN, plus all ablations | 1-2 h | CPU or GPU |
| `05_evaluation.ipynb` | 5 | Tables (mean ± SD, 95% CI), statistical tests, 300 dpi figures | 5-10 min | any |

`00_run_all.ipynb` runs all five in sequence. The stage notebooks are for running or inspecting one stage at a time.
Measured on the real dataset during testing (CPU only): stage 1 took 3 min, stage 2 took 3 min, and one QVFN fold
took about 18 s to train.

## 3. Resume after a disconnect

Reconnect and choose **Runtime > Run all** again. Colab cannot restart itself after a disconnect, so that one
click is the only manual step. Completed work is skipped as follows:

* **Finished stage**: `logs/state/<stage>.done` exists, so the stage is skipped in seconds.
* **Preprocessing and segmentation**: each image is written once (atomic write), so finished images are skipped.
* **Encoder training**: a checkpoint (`last.pt`, holding model, optimiser, scheduler, AMP scaler, RNG state and
  early-stopping state) is written after **every epoch**, and training continues from the last epoch.
* **Classification**: each (model, fold) result is one JSON file. QVFN and the classical fusion MLP also
  checkpoint every epoch.
* **Feature selection**: one file per (fold, task, method).

To redo a stage, run `U.reset_stage('03_features')` (for example) and delete that stage's output folder in Drive.

## 4. Drive folder layout

```
My Drive/Priyanga_QVFN_DR/
├── code/qvfn_dr/            pipeline source (config.py holds all settings)
├── notebooks/               00_run_all + 01 ... 05
├── 01_preprocessed/         manifest.csv, cohort.csv, folds.json, fundus/, fundus_fov/, oct/
├── 02_segmentation/         masks/{fundus,oct}/, per_image/*.json, biomarkers_image.csv, biomarkers_eye.csv
├── 03_features/             encoders/fold*/{fundus,oct}/ (last.pt, best.pt, history.csv),
│                            embeddings/*.npz, selected/fold*_{DR,DME}_{method}.npz, selection_indices.json
├── 04_classification/       runs/<config>/fold*.json (predictions), ckpt/, circuit_specs.json, experiments.json
├── 05_results/
│   ├── tables/              Table_*.csv + .tex, All_tables.xlsx
│   ├── figures/             Fig_*.png (300 dpi) + Fig_*.pdf (vector)
│   └── all_fold_metrics.csv
└── logs/                    pipeline.log, runtime.csv, environment.json (library versions + GPU), state/
```

## 5. Dataset and the assumptions made

* **Core dataset**: *OCT-AND-EYE-FUNDUS-DATASET* (Hughes-Cano et al., Computers in Biology and Medicine 170
  (2024) 107979, https://github.com/Traslational-Visual-Health-Laboratory/OCT-AND-EYE-FUNDUS-DATASET). It has
  1,548 fundus and 1,113 OCT images, with file names `patient_eye_modality_sample`.
* **Fusion unit = eye.** An eye is included when it has at least one fundus and one OCT image and a known DR
  label: **410 eyes from 217 patients** (No DR 293, NPDR 70, PDR 47; DME 50). DR labels agree between
  modalities for every paired eye. When an eye has several images, their embeddings are averaged.
* **DR grading is 3-class (No DR / NPDR / PDR)** because that is how the dataset is labelled; it is not the
  5-grade EyePACS scale. The second task is **DME detection** (sight-threatening risk). Two derived end
  points are also reported: *referable DR* (NPDR or PDR) and *PDR* (progression to the severe stage).
* **No clinical variables** (HbA1c, diabetes duration, ...) come with the dataset. The third modality is
  therefore made of 22 **quantitative biomarkers from the segmentation stage** (vessel density, fractal dimension,
  exudate and red-lesion burden, central retinal thickness, intraretinal fluid fraction, ...). If you obtain
  clinical data, save `clinical.csv` (column `patient_id` plus variables) in the project folder; it is picked up
  automatically as an extra modality.
* **Encoder training** also uses the unpaired images of the *training* patients (about 1,000 extra fundus and 650 extra OCT images). Test
  and validation patients are never seen by any trained component. A leakage check (`assert`) runs in stage 1.
* EyePACS, APTOS and IDRiD are **not** used, to keep the run within the deadline. They are good candidates for
  an external fundus-only validation in a revision.

## 6. Method summary (for the Methods section)

* **Validation**: 5-fold `StratifiedGroupKFold` at **patient level** (stratified on DR × DME, seed 42). In each
  fold, about 15% of the training patients form an inner validation set, used for early stopping,
  hyper-parameter selection and temperature scaling. Every model is fit on the same training eyes and tested on
  the same held-out eyes.
* **Encoders**: ImageNet EfficientNet-B0 (fundus, 384 px) and ResNet-18 (OCT, 256×512), multi-task heads
  (DR + DME), focal loss with class weights, balanced sampling, GPU augmentation (rotation, flips,
  brightness/contrast), AdamW with cosine schedule, AMP, 15 epochs with patience 5.
* **Feature selection** is fit on the training eyes only, per modality: fundus 64, OCT 64 and biomarkers 12
  features (mRMR by default). It is followed by PCA to the qubit budget (fundus 3 + OCT 3 + biomarkers 2 =
  8 qubits) and scaling to [0, π].
* **QVFN**: 8 qubits, angle encoding RY(x) re-uploaded in each of 3 layers, trainable Rot(φ,θ,ω) on every qubit,
  and a CNOT ring that couples fundus, OCT and biomarker qubits, read out as ⟨Z⟩ on every qubit (72 quantum
  parameters, depth 30, 72 gates). The quantum vector is concatenated with a classical residual branch and
  passed to an MLP head. Loss is class-weighted cross-entropy plus an ordinal expected-grade term (DR). Adam
  is used with learning rate 0.01 for quantum parameters and 1e-3 for classical ones, batch 32, up to 80
  epochs with patience 15. Simulation is exact (PennyLane `default.qubit`, backpropagation).
* **Classical fusion MLP**: the same network with the quantum layer replaced by Linear(8→8)+Tanh. It has
  **exactly the same number of trainable parameters** (1,115 for DR), so it isolates the effect of the quantum layer.
* **Quantum-kernel SVM**: IQP feature map with fidelity kernel |⟨ψ(x)|ψ(x′)⟩|². Bandwidth and C are tuned on
  validation.
* **Baselines**: LR, SVM-RBF, RF, XGBoost and k-NN on the same 8-D input. SVM and XGBoost are also run on all
  selected features (no PCA) as a high-dimensional reference.
* **Metrics**: accuracy, sensitivity, specificity, precision, F1 (macro), AUC (OvR macro), Cohen's κ,
  quadratic weighted κ, MCC, balanced accuracy, PR-AUC, Brier score, ECE, referable-DR sensitivity, specificity
  and AUC, and PDR AUC. Each is given as mean ± SD over folds and as pooled out-of-fold values with a
  **patient-level cluster bootstrap 95% CI** (2,000 resamples).
* **Statistics**: McNemar (paired predictions), DeLong (AUC), Wilcoxon over folds, Friedman across models.
* **Ablations**: (a) feature selection method, (b) modality combinations, (c) circuit size (1-4 layers; 4/6/8
  qubits; without the residual branch).

## 7. Which output goes where in the manuscript

| Manuscript item | File in `05_results/` |
|---|---|
| Dataset / split table | `tables/Table_dataset_splits.csv` |
| Pipeline figures | `figures/Fig_preprocessing_examples`, `Fig_segmentation_examples`, `Fig_QVFN_circuit` |
| Biomarkers by grade (Kruskal-Wallis) | `tables/Table_biomarkers_by_DR_grade.csv` |
| **Main results** | `tables/Table_main_DR.csv`, `Table_main_DME.csv` (mean ± SD) and `*_CI.csv` (95% CI) |
| Per-class performance | `tables/Table_per_class_DR.csv` |
| Significance tests | `tables/Table_stats_DR.csv`, `Table_stats_DME.csv` |
| Confusion matrices | `figures/Fig_confusion_<task>_<model>` |
| ROC curves | `figures/Fig_ROC_<task>_QVFN` (mean ± SD band), `Fig_ROC_compare_<task>` |
| Calibration and PR curves | `figures/Fig_calibration_PR_<task>` |
| Feature selection ablation | `tables/Table_fs_ablation_*.csv`, `figures/Fig_fs_ablation_*`, `Table_feature_selection_stability.csv`, `Table_selected_biomarkers.csv` |
| Modality ablation | `tables/Table_modality_ablation_*.csv`, `figures/Fig_modality_ablation_*` |
| Circuit size ablation | `tables/Table_depth_ablation_*.csv`, `figures/Fig_depth_ablation_*` |
| Runtime / complexity | `tables/Table_complexity.csv`, `logs/runtime.csv`, `04_classification/circuit_specs.json` |
| Training curves (supplementary) | `figures/Fig_training_curves_*` |
| Hardware / software versions | `logs/environment.json` |

Every table is also written as LaTeX (`.tex`) and collected in `All_tables.xlsx`.

## 8. Journal notes

Both **Biomedical Signal Processing and Control** (Elsevier) and **Discover Computing** (Springer) accept the
outputs as they are. Figures are 300 dpi PNG plus vector PDF; add `"tiff"` to `FIG_FORMATS` in `config.py` if
the submission system asks for TIFF. For either journal:

* State plainly that the quantum circuits were **simulated exactly on classical hardware** (PennyLane state
  vector). Do not claim a quantum speed-up. The fair claim is the matched-parameter comparison against the
  classical fusion MLP and the quantum-kernel SVM.
* Report patient-level splitting, the inner validation split and the fixed seed. Reviewers in this area check
  for leakage.
* Add *Data availability* (public dataset plus citation) and *Code availability* sections. Elsevier also needs
  3-5 Highlights. Discover Computing is open access with an APC, and its scope favours the computing and
  quantum-ML side, so put more weight on the circuit design and complexity table there.
* Limitations to state: single-centre dataset, no external validation, 3-class labels, biomarkers used in place
  of clinical variables, and a simulated quantum device.

## 9. Settings you may want to change (`code/qvfn_dr/config.py`)

| Setting | Default | Notes |
|---|---|---|
| `ENCODER_MODE` | `"finetune"` | `"frozen"` uses ImageNet features only (about 5 min instead of 45). Can be reported as an ablation |
| `N_QUBITS`, `Q_LAYERS`, `QUBIT_ALLOC` | 8, 3, {3,3,2} | circuit size and per-modality qubits |
| `FS_DEFAULT`, `FS_METHODS`, `FS_K` | mrmr | feature selection |
| `ENC_EPOCHS`, `Q_EPOCHS` | 15, 80 | training budget |
| `RUN_DEPTH_ABLATION` | True | set to False to save about 30 min |
| `SEED`, `N_FOLDS` | 42, 5 | |

To change a setting from a notebook without editing the file, add a cell after Setup, for example
`C.ENCODER_MODE = "frozen"`.

## 10. Troubleshooting

* *"Upload the Priyanga_QVFN_DR folder to My Drive first"*: the folder is not at `My Drive/Priyanga_QVFN_DR`.
  Move it there, or edit `PROJECT` in the first cell.
* *CUDA out of memory in stage 3*: lower `C.ENC_BATCH` to 16 or `C.FUNDUS_INPUT` to 320.
* *A stage failed halfway*: fix the cause and run again. Finished items are kept.
* A full log is kept in `logs/pipeline.log`.
