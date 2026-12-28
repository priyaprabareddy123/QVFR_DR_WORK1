"""
Central configuration for the QVFN diabetic-retinopathy pipeline (Objective 1).

Every notebook imports CFG from here. Change values in ONE place only.
All paths are relative to PROJECT_ROOT, which lives in Google Drive so that
every intermediate result survives a Colab disconnect.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------
# On Colab the project folder sits in "My Drive". It can be overridden with the
# environment variable QVFN_ROOT (used for local testing).
PROJECT_ROOT = Path(os.environ.get("QVFN_ROOT", "/content/drive/MyDrive/Priyanga_QVFN_DR"))

# Raw dataset is cloned to the fast local disk of the Colab VM (not Drive):
# it is only read by stage 1, whose outputs ARE written to Drive.
RAW_ROOT = Path(os.environ.get("QVFN_RAW", "/content/raw/OCT-AND-EYE-FUNDUS-DATASET"))
DATASET_GIT = "https://github.com/Traslational-Visual-Health-Laboratory/OCT-AND-EYE-FUNDUS-DATASET"

PATHS = {
    "pre":      PROJECT_ROOT / "01_preprocessed",
    "seg":      PROJECT_ROOT / "02_segmentation",
    "feat":     PROJECT_ROOT / "03_features",
    "cls":      PROJECT_ROOT / "04_classification",
    "res":      PROJECT_ROOT / "05_results",
    "fig":      PROJECT_ROOT / "05_results" / "figures",
    "tab":      PROJECT_ROOT / "05_results" / "tables",
    "logs":     PROJECT_ROOT / "logs",
    "state":    PROJECT_ROOT / "logs" / "state",
}
# cohort.csv / folds.json live here. Same as "pre" for the main run; the
# repeated-run module (robustness.py) points it to a per-seed folder.
PATHS["folds"] = PATHS["pre"]

# Optional clinical table (none is shipped with the dataset). If you obtain
# clinical variables, put a CSV here with a column "patient_id" (e.g. "0736")
# plus numeric / categorical columns. It will be used as the clinical modality.
CLINICAL_CSV = PROJECT_ROOT / "clinical.csv"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
N_FOLDS = 5              # patient-level stratified group k-fold (outer CV)
INNER_VAL_FRAC = 0.15    # fraction of training patients used for early stopping

# ---------------------------------------------------------------------------
# Labels / tasks
# ---------------------------------------------------------------------------
DR_CLASSES = ["No DR", "NPDR", "PDR"]          # ordinal 0 < 1 < 2
DR_MAP = {"0": 0, "NPDR": 1, "PDR": 2}
DME_CLASSES = ["No DME", "DME"]
TASKS = {
    "DR":  {"n_classes": 3, "class_names": DR_CLASSES},   # multi-class DR grading
    "DME": {"n_classes": 2, "class_names": DME_CLASSES},  # DME / sight-threatening risk
}

# ---------------------------------------------------------------------------
# Stage 1 - preprocessing
# ---------------------------------------------------------------------------
FUNDUS_SIZE = 512          # saved preprocessed fundus resolution
OCT_SIZE = (256, 512)      # saved OCT B-scan (H, W) after cropping the scan area
CLAHE_CLIP = 2.0
CLAHE_TILE = 8

# ---------------------------------------------------------------------------
# Stage 3 - encoders / features
# ---------------------------------------------------------------------------
ENCODER_MODE = "finetune"   # "finetune" (per fold, train patients only) or "frozen" (ImageNet only)
PRETRAINED = os.environ.get("QVFN_PRETRAINED", "1") == "1"   # ImageNet weights (keep True)
FUNDUS_BACKBONE = "efficientnet_b0"
OCT_BACKBONE = "resnet18"
FUNDUS_INPUT = 384
OCT_INPUT = 256
ENC_EPOCHS = 15
ENC_BATCH = 32
ENC_LR = 3e-4
ENC_PATIENCE = 5
USE_AMP = True

# Feature selection (fit on the training fold only)
FS_METHODS = ["none", "anova", "mi", "mrmr", "lasso"]   # ablation set
FS_DEFAULT = "mrmr"
FS_K = {"fundus": 64, "oct": 64, "bio": 12, "clin": 8}  # features kept per modality

# ---------------------------------------------------------------------------
# Stage 4 - quantum / classical classification
# ---------------------------------------------------------------------------
N_QUBITS = 8
Q_LAYERS = 3
# Qubit budget per modality for the main (all-modality) model. Must sum to N_QUBITS.
QUBIT_ALLOC = {"fundus": 3, "oct": 3, "bio": 2}
Q_EPOCHS = 80
Q_BATCH = 32
Q_LR_QUANTUM = 0.01
Q_LR_CLASSICAL = 1e-3
Q_PATIENCE = 15
Q_DEVICE = "default.qubit"   # exact state-vector simulator (PennyLane)

BASELINES = ["LR", "SVM", "RF", "XGB", "KNN", "MLP_fusion", "QSVM", "QVFN"]
MODALITY_SETS = {
    "fundus":            ["fundus"],
    "oct":               ["oct"],
    "fundus+bio":        ["fundus", "bio"],
    "fundus+oct":        ["fundus", "oct"],
    "fundus+oct+bio":    ["fundus", "oct", "bio"],
}
MAIN_MODALITIES = "fundus+oct+bio"
RUN_DEPTH_ABLATION = True      # QVFN layers 1..4 and 4 vs 8 qubits

# ---------------------------------------------------------------------------
# Stage 5 - figures
# ---------------------------------------------------------------------------
FIG_DPI = 300
FIG_FORMATS = ("png", "pdf")   # add "tiff" if the journal asks for it
N_BOOTSTRAP = 2000


# ---------------------------------------------------------------------------
# Stage 6-9 - validation studies (notebooks 06-09)
# ---------------------------------------------------------------------------
# 06 repeated runs: the whole learning pipeline (fold split, encoder fine-tuning,
# feature selection, all classifiers) is repeated with each seed. Seed 42 is the
# original run and is read from the main folders, not recomputed.
REPEAT_SEEDS = [42, 7, 123, 2024, 31415]
REPEAT_EXPERIMENTS = ["main", "fs_ablation"]       # what is rerun for every seed
REPEAT_ROOT = PROJECT_ROOT / "06_repeats"

# 07 noise robustness of the TRAINED QVFN (no retraining)
NOISE_P1 = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]   # 1-qubit depolarising probability
NOISE_P2_FACTOR = 10                              # 2-qubit error = 10 x 1-qubit error
NOISE_READOUT = [0.0, 0.01, 0.03]                 # readout bit-flip probability
NOISE_SHOTS = [None, 4096, 1024, 256]             # None = exact expectation values
NOISE_REPEATS = 5                                 # shot-noise repetitions
# IBM-like device profile (median Heron r2 calibration, order of magnitude)
IBM_LIKE = {"p1": 3e-4, "p2": 3e-3, "readout": 0.015}
FAKE_BACKENDS = ["FakeTorino"]    # qiskit_ibm_runtime.fake_provider; add "FakeSherbrooke", "FakeFez"
FAKE_EYES_PER_FOLD = 20           # stratified test eyes per fold for the (slow) fake-backend runs; None = all
NOISE_ROOT = PROJECT_ROOT / "07_noise"

# 08 IBM Quantum hardware
IBM_SHOTS = 1024
IBM_BACKEND = None              # None = least busy real device on your plan
IBM_PRIMITIVE = "sampler"       # "sampler" (cheapest) or "estimator" (readout-error mitigation)
IBM_FOLDS = [0, 1, 2, 3, 4]     # test eyes of these folds are sent (410 eyes in total)
IBM_EYES_PER_FOLD = None        # None = every test eye; e.g. 20 for a cheaper stratified subset
IBM_ROOT = PROJECT_ROOT / "08_ibm_hardware"

# 09 external / second cohort (fundus only)
EXTERNAL_ROOT = PROJECT_ROOT / "09_external"
EXTERNAL_DATASETS = {
    # name: dict(images=<folder in Drive>, labels=<csv in Drive>, format=<adapter>)
    "IDRiD": {"images": PROJECT_ROOT / "external_data" / "IDRiD" / "images",
              "labels": PROJECT_ROOT / "external_data" / "IDRiD" / "labels.csv", "format": "idrid"},
    "APTOS": {"images": PROJECT_ROOT / "external_data" / "APTOS" / "train_images",
              "labels": PROJECT_ROOT / "external_data" / "APTOS" / "train.csv", "format": "aptos"},
}
EXT_QUBIT_ALLOC = {"fundus": 5, "bio": 3}         # fundus-only QVFN (8 qubits)
EXT_MODELS = ["QVFN", "MLP_fusion", "QSVM", "SVM", "XGB", "LR", "RF", "KNN"]


def ensure_dirs():
    for p in PATHS.values():
        p.mkdir(parents=True, exist_ok=True)
