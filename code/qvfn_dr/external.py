"""
STAGE 9 - Second (external) cohort: fundus-only validation.

Public second cohorts have fundus photographs only (no paired OCT), so the
fundus branch of the framework is validated:
  8 qubits = 5 fundus-embedding PCA components + 3 fundus-biomarker components.

Two analyses per external dataset
  A. TRANSFER  (external validation in the strict sense)
     Everything is fitted on the internal cohort (OCT-AND-EYE-FUNDUS, all eyes
     with a fundus image and a known DR grade): a fundus encoder fine-tuned on
     all internal patients, feature selection, PCA and every classifier. The
     frozen models are then applied unchanged to every external image.
  B. REPLICATION  (does the QVFN-vs-classical comparison hold on new data?)
     5-fold stratified cross-validation INSIDE the external cohort, using the
     internal fundus encoder as a frozen feature extractor (it never sees the
     external labels). Selection, PCA and classifiers are fitted per fold.

Labels are mapped to the internal scheme:
  DR : ICDR 0 -> No DR, 1-3 -> NPDR, 4 -> PDR          (3 classes)
  DME: IDRiD "risk of macular edema" 0 -> 0, 1-2 -> 1  (if the dataset has it)

Supported label files (put the dataset in Drive, see the notebook):
  idrid  : "IDRiD_Disease Grading_*Labels.csv"  (Image name, Retinopathy grade, Risk of macular edema)
  aptos  : APTOS 2019 train.csv                  (id_code, diagnosis)
  messidor2 / generic : CSV with columns image, dr_grade[, dme][, patient_id]
                        (dr_grade on the 0-4 ICDR scale)

Outputs (09_external/<dataset>/)
  pre/<image>.png, fov/<image>.png    preprocessed images  (resume per image)
  biomarkers.csv                      fundus biomarkers    (resume per image)
  embeddings.npz                      internal-encoder embeddings
  runs/<scenario>/<task>/<model>/fold{k}.json
  Table_external_<scenario>_<task>.csv, Table_external_stats_<task>.csv
  Fig_external_<task>.png/pdf
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import utils as U
from .metrics import compute_metrics, delong_test, mcnemar

STAGE = "09_external"
log = U.get_logger()
FULL_FOLD = 99            # id used for the encoder trained on the whole internal cohort


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------
def _find_image(folder, stem):
    for ext in ("", ".jpg", ".JPG", ".jpeg", ".png", ".PNG", ".tif", ".tiff", ".tif"):
        p = Path(folder) / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def load_labels(name):
    cfg = C.EXTERNAL_DATASETS[name]
    df = pd.read_csv(cfg["labels"])
    df.columns = [c.strip() for c in df.columns]
    fmt = cfg["format"]
    if fmt == "idrid":
        df = pd.DataFrame({"image": df["Image name"].astype(str).str.strip(),
                           "dr_grade": df["Retinopathy grade"].astype(int),
                           "dme_risk": df["Risk of macular edema"].astype(int)})
        df["dme"] = (df.dme_risk > 0).astype(int)
    elif fmt == "aptos":
        df = pd.DataFrame({"image": df["id_code"].astype(str), "dr_grade": df["diagnosis"].astype(int)})
    else:
        df = df.rename(columns={c: c.lower() for c in df.columns})
        df["image"] = df["image"].astype(str)
        if "dr_grade" not in df:
            raise ValueError("generic label file needs columns image, dr_grade[, dme][, patient_id]")
    df["dr"] = df.dr_grade.map(lambda g: 0 if g == 0 else (2 if g == 4 else 1)).astype(int)
    if "dme" not in df:
        df["dme"] = -1
    if "patient_id" not in df:
        df["patient_id"] = df["image"]
    df["path"] = [_find_image(cfg["images"], s) for s in df["image"]]
    miss = df.path.isna().sum()
    if miss:
        log.warning(f"{name}: {miss} label rows have no image file - dropped")
    df = df[df.path.notna()].drop_duplicates("image").reset_index(drop=True)
    df["name"] = df["image"].map(lambda s: Path(s).stem)
    log.info(f"{name}: {len(df)} images | DR {df.dr.value_counts().sort_index().to_dict()} | "
             f"DME {df.dme.value_counts().sort_index().to_dict()}")
    return df


def tasks_for(df):
    return ["DR"] + (["DME"] if (df.dme >= 0).all() and df.dme.nunique() == 2 else [])


# ---------------------------------------------------------------------------
# preprocessing + biomarkers (same code as the internal cohort)
# ---------------------------------------------------------------------------
def _prep_one(args):
    from .preprocessing import preprocess_fundus
    from .segmentation import segment_fundus
    row, root = args
    pj = root / "bio" / f"{row['name']}.json"
    if pj.exists():
        return U.load_json(pj)
    pre = root / "pre" / f"{row['name']}.png"
    fovp = root / "fov" / f"{row['name']}.png"
    if pre.exists() and fovp.exists():
        im, fov = cv2.imread(str(pre)), cv2.imread(str(fovp), 0)
    else:
        img = cv2.imread(str(row["path"]), cv2.IMREAD_COLOR)
        if img is None:
            return None
        im, fov = preprocess_fundus(img)
        U.save_image(pre, im); U.save_image(fovp, fov)
    t0 = time.perf_counter()
    _, bio = segment_fundus(im, fov)
    rec = {"name": row["name"], **bio, "seg_ms": 1000 * (time.perf_counter() - t0)}
    U.save_json(rec, pj)
    return rec


def preprocess_external(name, df, workers=4):
    root = C.EXTERNAL_ROOT / name
    f = root / "biomarkers.csv"
    if f.exists() and len(pd.read_csv(f)) == len(df):
        return pd.read_csv(f)
    recs = []
    with ThreadPoolExecutor(workers) as ex:
        for r in U.progress(ex.map(_prep_one, [(r, root) for _, r in df.iterrows()]), total=len(df),
                            desc=f"{name} preprocess+segment"):
            if r is not None:
                recs.append(r)
    bio = pd.DataFrame(recs)
    U.save_csv(bio, f)
    return bio


# ---------------------------------------------------------------------------
# encoder trained on the whole internal cohort
# ---------------------------------------------------------------------------
def internal_fundus_table():
    """Internal eyes with a fundus image and known DR grade (not only the paired cohort)."""
    man = pd.read_csv(C.PATHS["pre"] / "manifest.csv", dtype={"patient_id": str})
    f = man[(man.modality == "fundus") & (man.dr >= 0)]
    eyes = f.groupby("eye_id").agg(patient_id=("patient_id", "first"), dr=("dr", "max"),
                                   dme=("dme", "max")).reset_index()
    return man, eyes


def full_encoder(device=None):
    import torch
    from sklearn.model_selection import StratifiedGroupKFold
    from . import features as F
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man, eyes = internal_fundus_table()
    sub, arr = F.load_image_array(man, "fundus")
    sgkf = StratifiedGroupKFold(n_splits=int(round(1 / C.INNER_VAL_FRAC)), shuffle=True, random_state=C.SEED)
    _, va = next(sgkf.split(eyes, eyes.dr, eyes.patient_id))
    folds = {str(FULL_FOLD): {"test_patients": [], "val_patients": sorted(eyes.iloc[va].patient_id.unique())}}
    best = F.train_encoder("fundus", FULL_FOLD, sub, arr, folds, None, device)
    model = F.build_encoder("fundus", pretrained=False).to(device)
    model.load_state_dict(torch.load(best, map_location=device))
    model.eval()
    f = C.EXTERNAL_ROOT / "internal_full_fundus_embeddings.npz"
    if not f.exists():
        emb = F.extract_embeddings(model, arr, device)
        U.save_npz(f, eye_id=sub.eye_id.values, name=sub.name.values, emb=emb)
    return model, device, folds[str(FULL_FOLD)]["val_patients"]


def external_embeddings(name, df, model, device):
    from . import features as F
    f = C.EXTERNAL_ROOT / name / "embeddings.npz"
    if f.exists():
        d = U.load_npz(f)
        if len(d["name"]) == len(df):
            return d["emb"]
    s = C.FUNDUS_INPUT
    out = []
    for i in U.progress(range(0, len(df), 256), desc=f"{name} embeddings"):
        chunk = df.iloc[i:i + 256]
        arr = np.zeros((len(chunk), s, s, 3), np.uint8)
        for j, n in enumerate(chunk.name):
            im = cv2.imread(str(C.EXTERNAL_ROOT / name / "pre" / f"{n}.png"), cv2.IMREAD_COLOR)
            arr[j] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (s, s), interpolation=cv2.INTER_AREA)
        out.append(F.extract_embeddings(model, arr, device))
    emb = np.concatenate(out)
    U.save_npz(f, name=df.name.values, emb=emb)
    return emb


# ---------------------------------------------------------------------------
# features -> 8 qubits
# ---------------------------------------------------------------------------
def _fit_transform(train, others, y, method, k):
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from .features import select_features
    imp = SimpleImputer(strategy="median").fit(train)
    vt = VarianceThreshold(1e-8).fit(imp.transform(train))
    sc = StandardScaler().fit(vt.transform(imp.transform(train)))
    tf = lambda X: sc.transform(vt.transform(imp.transform(X)))
    idx = select_features(tf(train), y, method, min(k, vt.get_support().sum()))
    return [tf(train)[:, idx]] + [tf(o)[:, idx] for o in others]


def build_inputs(parts, task, method=C.FS_DEFAULT):
    """parts: {"train": (emb, bio, y), "val": ..., "test": ...} -> data dict for classification.py."""
    from sklearn.decomposition import PCA
    ytr = parts["train"][2]
    names = ["train", "val", "test"]
    out = {f"y_{p}": parts[p][2].astype(int) for p in names}
    q, full = {p: [] for p in names}, {p: [] for p in names}
    for mi, (mod, k) in enumerate([("fundus", C.FS_K["fundus"]), ("bio", 8)]):
        Z = _fit_transform(parts["train"][mi], [parts["val"][mi], parts["test"][mi]], ytr, method, k)
        Z = dict(zip(names, Z))
        nc = min(C.EXT_QUBIT_ALLOC[mod], Z["train"].shape[1])
        pca = PCA(n_components=nc, random_state=C.SEED).fit(Z["train"])
        for p in names:
            q[p].append(pca.transform(Z[p])); full[p].append(Z[p])
    Ztr = np.concatenate(q["train"], 1)
    lo, hi = np.percentile(Ztr, 1, 0), np.percentile(Ztr, 99, 0)
    for p in names:
        Zp = np.concatenate(q[p], 1)
        out[f"Xq_{p}"] = (np.clip((Zp - lo) / (hi - lo + 1e-8), 0, 1) * np.pi).astype(np.float32)
        out[f"Xfull_{p}"] = np.concatenate(full[p], 1).astype(np.float32)
    out["alloc"] = {m: q["train"][i].shape[1] for i, m in enumerate(["fundus", "bio"])}
    return out


def _run_model(model, data, task, ckpt):
    from .classification import run_qsvm, run_sklearn, train_fusion_net
    nq = data["Xq_train"].shape[1]
    if model in ("QVFN", "MLP_fusion"):
        r = train_fusion_net(model, data, task, ckpt, nq, C.Q_LAYERS, True, seed=C.SEED)
    elif model == "QSVM":
        r = run_qsvm(data, task)
    else:
        r = run_sklearn(model, data, task)
    r.pop("prob_val", None)
    r.pop("history", None)
    return r


def _save_run(out, model, fold, data, r, ids, task):
    prob = np.asarray(r.pop("prob"))
    met = compute_metrics(data["y_test"], prob, task)
    rec = {"model": model, "fold": fold, "task": task, "y_true": data["y_test"].tolist(),
           "prob": prob.tolist(), "ids": list(map(str, ids)), "metrics": met, "alloc": data["alloc"], **r}
    U.save_json(rec, out)
    log.info(f"{out.parents[2].name}/{task}/{model} fold{fold}: acc {met['accuracy']:.3f} "
             f"f1 {met['f1']:.3f} auc {met['auc']:.3f}")
    return rec


# ---------------------------------------------------------------------------
# A. transfer  /  B. replication
# ---------------------------------------------------------------------------
def internal_eye_features():
    from .segmentation import FUNDUS_BIO
    man, eyes = internal_fundus_table()
    d = U.load_npz(C.EXTERNAL_ROOT / "internal_full_fundus_embeddings.npz")
    e = pd.DataFrame(d["emb"]); e["eye_id"] = d["eye_id"]
    emb = e.groupby("eye_id").mean().loc[eyes.eye_id].values.astype(np.float32)
    bi = pd.read_csv(C.PATHS["seg"] / "biomarkers_image.csv")
    bi = bi[bi.modality == "fundus"].groupby("eye_id")[FUNDUS_BIO].mean()
    bio = bi.reindex(eyes.eye_id).values.astype(np.float32)
    return eyes, emb, bio


def run_transfer(name, df, emb_ext, bio_ext, val_patients, models=None):
    eyes, emb_int, bio_int = internal_eye_features()
    va = eyes.patient_id.isin(val_patients).values
    for task in tasks_for(df):
        col = task.lower()
        ok = (eyes[col] >= 0).values
        tr_m, va_m = ok & ~va, ok & va
        parts = {"train": (emb_int[tr_m], bio_int[tr_m], eyes[col].values[tr_m]),
                 "val": (emb_int[va_m], bio_int[va_m], eyes[col].values[va_m]),
                 "test": (emb_ext, bio_ext, df[col].values)}
        data = build_inputs(parts, task)
        for model in models or C.EXT_MODELS:
            out = C.EXTERNAL_ROOT / name / "runs" / "transfer" / task / model / "fold0.json"
            if out.exists():
                continue
            r = _run_model(model, data, task, C.EXTERNAL_ROOT / name / "ckpt" / "transfer" / task / model)
            _save_run(out, model, 0, data, r, df.image.values, task)


def run_replication(name, df, emb_ext, bio_ext, models=None, n_folds=C.N_FOLDS):
    from sklearn.model_selection import StratifiedGroupKFold
    for task in tasks_for(df):
        y = df[task.lower()].values
        strat = df.dr.values * 2 + np.maximum(df.dme.values, 0)
        outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=C.SEED)
        for k, (trv, te) in enumerate(outer.split(df, strat, df.patient_id)):
            inner = StratifiedGroupKFold(n_splits=int(round(1 / C.INNER_VAL_FRAC)), shuffle=True,
                                         random_state=C.SEED + k)
            tr_i, va_i = next(inner.split(trv, strat[trv], df.patient_id.values[trv]))
            tr, va = trv[tr_i], trv[va_i]
            parts = {p: (emb_ext[i], bio_ext[i], y[i]) for p, i in [("train", tr), ("val", va), ("test", te)]}
            data = None
            for model in models or C.EXT_MODELS:
                out = C.EXTERNAL_ROOT / name / "runs" / "replication" / task / model / f"fold{k}.json"
                if out.exists():
                    continue
                data = data or build_inputs(parts, task)
                r = _run_model(model, data, task,
                               C.EXTERNAL_ROOT / name / "ckpt" / "replication" / task / model / f"fold{k}")
                _save_run(out, model, k, data, r, df.image.values[te], task)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def summarise(name):
    from scipy.stats import wilcoxon
    from .evaluation import MODEL_LABEL
    root = C.EXTERNAL_ROOT / name
    res = {}
    for scen in ["transfer", "replication"]:
        for tdir in sorted((root / "runs" / scen).glob("*")):
            task = tdir.name
            rows, pooled = [], {}
            for mdir in sorted(tdir.glob("*")):
                recs = [U.load_json(f) for f in sorted(mdir.glob("fold*.json"))]
                if not recs:
                    continue
                y = np.concatenate([r["y_true"] for r in recs]).astype(int)
                p = np.concatenate([np.asarray(r["prob"]) for r in recs])
                pooled[mdir.name] = (y, p, recs)
                met = compute_metrics(y, p, task)
                fm = pd.DataFrame([r["metrics"] for r in recs])
                row = {"model": MODEL_LABEL.get(mdir.name, mdir.name), "key": mdir.name, "n_folds": len(recs),
                       "n_images": len(y)}
                keep = ["accuracy", "f1", "auc", "kappa", "qwk", "mcc", "referable_sensitivity",
                        "referable_specificity", "referable_auc", "sensitivity_pos", "specificity_pos"]
                for m in keep:
                    if m in met:
                        row[m] = met[m]
                        if len(recs) > 1:
                            row[m + "_fold_mean_sd"] = f"{fm[m].mean():.3f} ± {fm[m].std(ddof=1):.3f}"
                rows.append(row)
            if not rows:
                continue
            tab = pd.DataFrame(rows).sort_values("f1", ascending=False)
            U.save_csv(tab, root / f"Table_external_{scen}_{task}.csv")
            res[(scen, task)] = tab
            # QVFN vs others: McNemar + DeLong (pooled), Wilcoxon over folds
            if "QVFN" in pooled:
                yq, pq, rq = pooled["QVFN"]
                st = []
                for mname, (y2, p2, r2) in pooled.items():
                    if mname == "QVFN" or len(y2) != len(yq):
                        continue
                    s = {"comparator": MODEL_LABEL.get(mname, mname),
                         "mcnemar_p": mcnemar(yq, pq.argmax(1), p2.argmax(1))["p"]}
                    if task == "DME":
                        s["delong_auc_p"] = _delong_p(yq, pq[:, 1], p2[:, 1])
                    else:
                        s["delong_referable_auc_p"] = _delong_p((yq >= 1).astype(int), 1 - pq[:, 0], 1 - p2[:, 0])
                    if len(rq) > 1:
                        a = [r["metrics"]["f1"] for r in rq]; b = [r["metrics"]["f1"] for r in r2]
                        try:
                            s["wilcoxon_f1_p"] = wilcoxon(a, b).pvalue
                        except ValueError:
                            s["wilcoxon_f1_p"] = 1.0
                    st.append(s)
                U.save_csv(pd.DataFrame(st), root / f"Table_external_stats_{scen}_{task}.csv")
    _figure(name, res)
    try:
        with pd.ExcelWriter(root / f"External_{name}_tables.xlsx") as w:
            for f in sorted(root.glob("Table_*.csv")):
                pd.read_csv(f).to_excel(w, sheet_name=f.stem.replace("Table_external_", "")[:31], index=False)
    except Exception as e:
        log.warning(f"Excel export skipped: {e}")
    return res


def _delong_p(y, a, b):
    return delong_test(y, a, b)[2]


def _figure(name, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .evaluation import MODEL_COLORS, _style
    _style()
    tasks = sorted({t for _, t in res})
    for task in tasks:
        scen = [s for s in ["transfer", "replication"] if (s, task) in res]
        fig, axes = plt.subplots(1, len(scen), figsize=(5 * len(scen), 3.6), squeeze=False)
        for ax, s in zip(axes[0], scen):
            t = res[(s, task)].sort_values("f1")
            yy = np.arange(len(t))
            ax.barh(yy - 0.2, t.f1, 0.38, color=[MODEL_COLORS.get(k, "#888") for k in t.key], label="Macro-F1")
            ax.barh(yy + 0.2, t.auc, 0.38, color=[MODEL_COLORS.get(k, "#888") for k in t.key], alpha=0.45,
                    label="AUC")
            ax.set_yticks(yy); ax.set_yticklabels(t.model, fontsize=8)
            ax.set_xlim(0, 1); ax.grid(axis="x", alpha=0.3)
            ax.set_title({"transfer": "A. Trained on internal cohort, tested on " + name,
                          "replication": f"B. 5-fold CV within {name}"}[s], fontsize=9)
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color="#555555", label="Macro-F1 (solid)"),
                               Patch(color="#555555", alpha=0.45, label="AUC (light)")],
                      fontsize=7, frameon=False, loc="lower right")
        fig.suptitle(f"External cohort {name} - {task} (fundus-only QVFN, 8 qubits)", fontsize=10)
        fig.tight_layout()
        for ext in C.FIG_FORMATS:
            fig.savefig(C.EXTERNAL_ROOT / name / f"Fig_external_{task}.{ext}", dpi=C.FIG_DPI, bbox_inches="tight")
        plt.close(fig)


def run(names=None, models=None, scenarios=("transfer", "replication")):
    U.mount_drive()
    C.EXTERNAL_ROOT.mkdir(parents=True, exist_ok=True)
    model, device, val_p = full_encoder()
    for name in names or list(C.EXTERNAL_DATASETS):
        cfg = C.EXTERNAL_DATASETS[name]
        if not Path(cfg["labels"]).exists():
            log.warning(f"{name}: label file {cfg['labels']} not found - skipped")
            continue
        df = load_labels(name)
        bio = preprocess_external(name, df).set_index("name").reindex(df.name)
        df = df[bio.index.notna()]
        from .segmentation import FUNDUS_BIO
        bio_ext = bio[FUNDUS_BIO].values.astype(np.float32)
        emb_ext = external_embeddings(name, df, model, device)
        if "transfer" in scenarios:
            run_transfer(name, df, emb_ext, bio_ext, val_p, models)
        if "replication" in scenarios:
            run_replication(name, df, emb_ext, bio_ext, models)
        summarise(name)
    log.info(f"{STAGE} complete")
