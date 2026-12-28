"""
STAGE 1 - Data acquisition, preprocessing and patient-level splitting.

Outputs (Drive: 01_preprocessed/)
  manifest.csv          one row per image (labels, patient, eye, paths)
  fundus/<name>.png     FOV-cropped, CLAHE-enhanced fundus, 512x512
  fundus_fov/<name>.png binary field-of-view mask
  oct/<name>.png        denoised, intensity-normalised B-scan, 256x512
  cohort.csv            one row per EYE (paired fundus + OCT, DR known)
  folds.json            outer 5-fold patient-level split + inner validation patients
  split_summary.csv     class counts per fold (Table 1 of the paper)
"""
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import utils as U

STAGE = "01_preprocessing"
log = U.get_logger()


# ---------------------------------------------------------------------------
# 1. Data acquisition
# ---------------------------------------------------------------------------
def get_dataset(raw_root=C.RAW_ROOT):
    """Clone the public OCT-AND-EYE-FUNDUS-DATASET to local VM disk (~0.9 GB)."""
    raw_root = Path(raw_root)
    if (raw_root / "OCT.csv").exists():
        log.info(f"dataset present at {raw_root}")
        return raw_root
    raw_root.parent.mkdir(parents=True, exist_ok=True)
    log.info("cloning dataset (takes 1-3 min) ...")
    subprocess.run(["git", "clone", "--depth", "1", C.DATASET_GIT, str(raw_root)], check=True)
    return raw_root


def _parse_name(name):
    parts = name.split("_")
    return {"patient_id": parts[0], "eye": parts[1].upper(),
            "mod_key": parts[2].lower() if len(parts) > 2 else "",
            "sample": parts[3] if len(parts) > 3 else "1"}


def build_manifest(raw_root=C.RAW_ROOT):
    raw_root = Path(raw_root)
    files = {}
    for p in raw_root.rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and ".git" not in p.parts:
            files.setdefault(p.stem.lower(), p)
    rows = []
    for csv_name, modality, key in [("EYE FUNDUS.csv", "fundus", "f"), ("OCT.csv", "oct", "o")]:
        df = pd.read_csv(raw_root / csv_name, dtype=str)
        for _, r in df.iterrows():
            name = r["Name"].strip()
            meta = _parse_name(name)
            if meta["mod_key"] != key:          # 4 rows of OCT.csv are actually fundus images
                continue
            p = files.get(name.lower())
            if p is None:
                continue
            dr_raw = str(r["DR"]).strip().upper()
            dr = C.DR_MAP.get("0" if dr_raw == "0" else dr_raw, -1)
            dme = int(r["DME"]) if str(r["DME"]).strip() in ("0", "1") else -1
            rows.append({"name": name, "modality": modality, **meta,
                         "eye_id": f'{meta["patient_id"]}_{meta["eye"]}',
                         "dr": dr, "dme": dme,
                         "raw_path": str(p.relative_to(raw_root)),
                         "pre_path": f"01_preprocessed/{modality}/{name}.png"})
    man = pd.DataFrame(rows).drop_duplicates(["name", "modality"]).reset_index(drop=True)
    U.save_csv(man, C.PATHS["pre"] / "manifest.csv")
    log.info(f"manifest: {len(man)} images "
             f"({(man.modality == 'fundus').sum()} fundus, {(man.modality == 'oct').sum()} OCT)")
    return man


# ---------------------------------------------------------------------------
# 2. Image preprocessing
# ---------------------------------------------------------------------------
def fundus_fov_crop(img, thr=15):
    """Crop to the circular retinal field of view and pad to a square."""
    red = img[:, :, 2]
    mask = (cv2.GaussianBlur(red, (5, 5), 0) > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 1:
        big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (lab == big).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(ys) < 100:                                    # fall back: whole image
        return img, np.ones(img.shape[:2], np.uint8) * 255
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    img, mask = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    h, w = mask.shape
    s = max(h, w)
    pad = ((s - h) // 2, s - h - (s - h) // 2), ((s - w) // 2, s - w - (s - w) // 2)
    img = np.pad(img, pad + ((0, 0),))
    mask = np.pad(mask, pad)
    return img, mask * 255


def preprocess_fundus(img, size=C.FUNDUS_SIZE):
    img, fov = fundus_fov_crop(img)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    fov = cv2.resize(fov, (size, size), interpolation=cv2.INTER_NEAREST)
    fov = cv2.erode(fov, np.ones((5, 5), np.uint8))              # drop the bright rim
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=(C.CLAHE_TILE, C.CLAHE_TILE))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    img[fov == 0] = 0
    return img, fov


def preprocess_oct(img, size=C.OCT_SIZE):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.medianBlur(g, 3)                                     # speckle
    g = cv2.fastNlMeansDenoising(g, None, h=10, templateWindowSize=7, searchWindowSize=21)
    lo, hi = np.percentile(g, (1, 99.5))                          # per-slice normalisation
    g = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    g = (g * 255).astype(np.uint8)
    return cv2.resize(g, (size[1], size[0]), interpolation=cv2.INTER_AREA)


def _process_one(row, raw_root):
    out = C.PROJECT_ROOT / row["pre_path"]
    if out.exists():
        return "skip"
    img = cv2.imread(str(Path(raw_root) / row["raw_path"]), cv2.IMREAD_COLOR)
    if img is None:
        return "fail"
    if row["modality"] == "fundus":
        im, fov = preprocess_fundus(img)
        U.save_image(C.PATHS["pre"] / "fundus_fov" / f'{row["name"]}.png', fov)
        U.save_image(out, im)
    else:
        U.save_image(out, preprocess_oct(img))
    return "done"


def run_image_preprocessing(man, raw_root=C.RAW_ROOT, workers=8):
    todo = [r for _, r in man.iterrows() if not (C.PROJECT_ROOT / r["pre_path"]).exists()]
    log.info(f"preprocessing: {len(man) - len(todo)} already done, {len(todo)} to do")
    stats = {"done": 0, "skip": 0, "fail": 0}
    with U.timer(STAGE, "images", n=len(todo)):
        with ThreadPoolExecutor(workers) as ex:
            for s in U.progress(ex.map(lambda r: _process_one(r, raw_root), todo),
                                total=len(todo), desc="preprocess"):
                stats[s] += 1
    log.info(f"preprocessing stats {stats}")
    if stats["fail"]:
        log.warning("some images could not be read - see manifest")
    return stats


# ---------------------------------------------------------------------------
# 3. Optional clinical variables
# ---------------------------------------------------------------------------
def load_clinical():
    """Returns a patient-level DataFrame or None. Encoding/scaling is done per
    fold in stage 3 (fit on training patients only)."""
    if not C.CLINICAL_CSV.exists():
        return None
    df = pd.read_csv(C.CLINICAL_CSV, dtype={"patient_id": str})
    df["patient_id"] = df["patient_id"].str.zfill(4)
    return df


# ---------------------------------------------------------------------------
# 4. Eye-level cohort + patient-level folds
# ---------------------------------------------------------------------------
def build_cohort_and_folds(man):
    from sklearn.model_selection import StratifiedGroupKFold

    g = man.groupby(["eye_id", "modality"]).agg(
        patient_id=("patient_id", "first"),
        dr=("dr", "max"), dme=("dme", "max"), n=("name", "size")).reset_index()
    f = g[g.modality == "fundus"].set_index("eye_id")
    o = g[g.modality == "oct"].set_index("eye_id")
    eyes = f.index.intersection(o.index)
    coh = pd.DataFrame({
        "eye_id": eyes,
        "patient_id": f.loc[eyes, "patient_id"].values,
        "dr_f": f.loc[eyes, "dr"].values, "dr_o": o.loc[eyes, "dr"].values,
        "dme_f": f.loc[eyes, "dme"].values, "dme_o": o.loc[eyes, "dme"].values,
        "n_fundus": f.loc[eyes, "n"].values, "n_oct": o.loc[eyes, "n"].values})
    coh["dr"] = coh[["dr_f", "dr_o"]].max(axis=1)
    coh["dme"] = coh[["dme_f", "dme_o"]].max(axis=1)
    n_conflict = int(((coh.dr_f >= 0) & (coh.dr_o >= 0) & (coh.dr_f != coh.dr_o)).sum())
    coh = coh[(coh.dr >= 0) & (coh.dme >= 0)].reset_index(drop=True)
    log.info(f"paired cohort: {len(coh)} eyes / {coh.patient_id.nunique()} patients; "
             f"DR label conflicts between modalities: {n_conflict}")

    clin = load_clinical()
    if clin is not None:
        coh = coh.merge(clin, on="patient_id", how="left")

    # outer folds (patients never cross folds), stratified on DR x DME
    strat = coh.dr * 2 + coh.dme
    sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    coh["fold"] = -1
    for k, (_, te) in enumerate(sgkf.split(coh, strat, coh.patient_id)):
        coh.loc[te, "fold"] = k

    folds = {}
    n_inner = max(2, int(round(1 / C.INNER_VAL_FRAC)))
    for k in range(C.N_FOLDS):
        tr = coh[coh.fold != k]
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=C.SEED + k)
        tr_i, va_i = next(inner.split(tr, tr.dr * 2 + tr.dme, tr.patient_id))
        folds[str(k)] = {
            "train_eyes": tr.iloc[tr_i].eye_id.tolist(),
            "val_eyes": tr.iloc[va_i].eye_id.tolist(),
            "test_eyes": coh[coh.fold == k].eye_id.tolist(),
            "test_patients": sorted(coh[coh.fold == k].patient_id.unique().tolist()),
            "val_patients": sorted(tr.iloc[va_i].patient_id.unique().tolist()),
        }
        assert not set(folds[str(k)]["test_patients"]) & set(tr.patient_id), "patient leakage"
    U.save_csv(coh, C.PATHS["folds"] / "cohort.csv")
    U.save_json(folds, C.PATHS["folds"] / "folds.json")

    rows = []
    for k in range(C.N_FOLDS):
        for part in ["train", "val", "test"]:
            sub = coh[coh.eye_id.isin(folds[str(k)][f"{part}_eyes"])]
            r = {"fold": k, "split": part, "eyes": len(sub), "patients": sub.patient_id.nunique()}
            for i, c in enumerate(C.DR_CLASSES):
                r[c] = int((sub.dr == i).sum())
            r["DME"] = int((sub.dme == 1).sum())
            rows.append(r)
    summ = pd.DataFrame(rows)
    U.save_csv(summ, C.PATHS["folds"] / "split_summary.csv")
    U.save_csv(summ, C.PATHS["tab"] / "Table_dataset_splits.csv")
    return coh, folds


# ---------------------------------------------------------------------------
# 5. Example figure
# ---------------------------------------------------------------------------
def preprocessing_figure(man, raw_root=C.RAW_ROOT):
    import matplotlib.pyplot as plt
    ex = []
    for mod in ["fundus", "oct"]:
        sub = man[(man.modality == mod) & (man.dr == 2)]
        if len(sub) == 0:
            sub = man[man.modality == mod]
        ex.append(sub.iloc[0])
    fig, ax = plt.subplots(2, 2, figsize=(8, 6))
    for i, r in enumerate(ex):
        raw = cv2.imread(str(Path(raw_root) / r["raw_path"]))
        pre = cv2.imread(str(C.PROJECT_ROOT / r["pre_path"]))
        ax[i, 0].imshow(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
        ax[i, 1].imshow(cv2.cvtColor(pre, cv2.COLOR_BGR2RGB))
        ax[i, 0].set_title(f"{r['modality'].upper()} - original", fontsize=9)
        ax[i, 1].set_title(f"{r['modality'].upper()} - preprocessed", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    U.save_figure(fig, "Fig_preprocessing_examples")
    plt.close(fig)


# ---------------------------------------------------------------------------
def run(force=False):
    U.mount_drive()
    U.seed_everything()
    if U.stage_done(STAGE) and not force:
        log.info(f"{STAGE} already complete - skipping (use force=True to redo)")
        return
    U.save_environment()
    raw = get_dataset()
    man = build_manifest(raw)
    run_image_preprocessing(man, raw)
    coh, folds = build_cohort_and_folds(man)
    try:
        preprocessing_figure(man, raw)
    except Exception as e:                      # figure is cosmetic
        log.warning(f"figure failed: {e}")
    U.mark_stage_done(STAGE, {"images": len(man), "cohort_eyes": len(coh)})
    log.info(f"{STAGE} complete")
