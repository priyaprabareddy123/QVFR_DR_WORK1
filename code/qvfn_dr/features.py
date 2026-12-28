"""
STAGE 3 - Classical feature extraction (encoders) and feature selection.

3a  Encoders (per outer fold, trained on TRAINING patients only -> no leakage)
    fundus: EfficientNet-B0 (ImageNet) fine-tuned, multi-task heads DR(3) + DME(2)
    OCT   : ResNet-18 (ImageNet) fine-tuned, same heads
    focal loss + class weights + balanced sampling for class imbalance,
    GPU augmentation (rotation, flips, brightness/contrast), mixed precision,
    checkpoint after every epoch -> resumes after a disconnect.
    Embeddings (global-pooled, flip-TTA) of every image are saved, then averaged
    per eye (multiple images of an eye = mean pooling, as for OCT slices).

3b  Feature selection (fit on the training eyes of each fold, per task):
    none | anova | mi (mutual information) | mrmr | lasso   (ablation set)
    applied per modality: fundus embedding, OCT embedding, biomarkers, clinical.

3c  build_quantum_inputs(): PCA per modality down to the qubit budget and
    scaling to [0, pi] for angle encoding (also fit on training eyes only).

Outputs (Drive: 03_features/)
  encoders/fold{k}/{mod}/last.pt, best.pt, history.csv, done.json
  embeddings/fold{k}_{mod}.npz      (or frozen_{mod}.npz)
  selected/fold{k}_{task}_{method}.npz
  selection_indices.json, feature selection stability table
"""
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import utils as U

STAGE = "03_features"
log = U.get_logger()
MODALITIES_IMG = ["fundus", "oct"]
LOCAL_CACHE = Path("/content/cache") if U.in_colab() else C.PROJECT_ROOT / "_local_cache"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_tables():
    man = pd.read_csv(C.PATHS["pre"] / "manifest.csv", dtype={"patient_id": str})
    coh = pd.read_csv(C.PATHS["folds"] / "cohort.csv", dtype={"patient_id": str})
    folds = U.load_json(C.PATHS["folds"] / "folds.json")
    return man, coh, folds


def input_shape(mod):
    return (C.FUNDUS_INPUT, C.FUNDUS_INPUT) if mod == "fundus" else tuple(C.OCT_SIZE)


def load_image_array(man, mod):
    """All preprocessed images of one modality as a uint8 array (N,H,W,3),
    cached on the local VM disk for speed (rebuilt automatically per session)."""
    sub = man[man.modality == mod].reset_index(drop=True)
    h, w = input_shape(mod)
    LOCAL_CACHE.mkdir(parents=True, exist_ok=True)
    cache = LOCAL_CACHE / f"{mod}_{h}x{w}_{len(sub)}.npy"
    if cache.exists():
        return sub, np.load(cache, mmap_mode="r")
    arr = np.zeros((len(sub), h, w, 3), np.uint8)
    for i, r in U.progress(sub.iterrows(), total=len(sub), desc=f"load {mod}"):
        im = cv2.imread(str(C.PROJECT_ROOT / r["pre_path"]), cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if im.shape[:2] != (h, w):
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        arr[i] = im
    tmp = cache.with_name(cache.stem + ".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(cache)
    return sub, arr


# ---------------------------------------------------------------------------
# encoder model
# ---------------------------------------------------------------------------
def build_encoder(mod, pretrained=True):
    import timm
    import torch.nn as nn

    name = C.FUNDUS_BACKBONE if mod == "fundus" else C.OCT_BACKBONE

    class MultiTaskEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model(name, pretrained=pretrained and C.PRETRAINED, num_classes=0)
            d = self.backbone.num_features
            self.drop = nn.Dropout(0.3)
            self.head_dr = nn.Linear(d, 3)
            self.head_dme = nn.Linear(d, 2)
            self.dim = d

        def forward(self, x, return_emb=False):
            e = self.backbone(x)
            if return_emb:
                return e
            e = self.drop(e)
            return self.head_dr(e), self.head_dme(e)

    return MultiTaskEncoder()


IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


def to_tensor_batch(arr_u8, device):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(arr_u8)).to(device).permute(0, 3, 1, 2).float() / 255.0
    m = torch.tensor(IMNET_MEAN, device=device).view(1, 3, 1, 1)
    s = torch.tensor(IMNET_STD, device=device).view(1, 3, 1, 1)
    return (x - m) / s


def gpu_augment(x, mod, gen):
    """Random rotation, flips, brightness/contrast - done on the GPU per batch."""
    import torch
    import torch.nn.functional as F
    B = x.shape[0]
    dev = x.device
    max_deg = 25 if mod == "fundus" else 5
    ang = (torch.rand(B, generator=gen, device="cpu") * 2 - 1) * max_deg * np.pi / 180
    sc = 1 + (torch.rand(B, generator=gen, device="cpu") * 2 - 1) * 0.08
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = cos, -sin, sin, cos
    grid = F.affine_grid(theta.to(dev), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
    flip_h = torch.rand(B, generator=gen) < 0.5
    x[flip_h.to(dev)] = x[flip_h.to(dev)].flip(-1)
    if mod == "fundus":
        flip_v = torch.rand(B, generator=gen) < 0.5
        x[flip_v.to(dev)] = x[flip_v.to(dev)].flip(-2)
    b = ((torch.rand(B, 1, 1, 1, generator=gen) * 2 - 1) * 0.2).to(dev)
    c = (1 + (torch.rand(B, 1, 1, 1, generator=gen) * 2 - 1) * 0.2).to(dev)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return (x - mean) * c + mean + b


class FocalLoss:
    def __init__(self, weight=None, gamma=2.0, ignore_index=-1):
        self.w, self.g, self.ii = weight, gamma, ignore_index

    def __call__(self, logits, y):
        import torch
        import torch.nn.functional as F
        m = y != self.ii
        if m.sum() == 0:
            return logits.sum() * 0
        logits, y = logits[m].float(), y[m]
        logp = F.log_softmax(logits, 1)
        pt = logp.gather(1, y[:, None]).squeeze(1).exp()
        ce = F.nll_loss(logp, y, weight=self.w, reduction="none")
        return ((1 - pt) ** self.g * ce).mean()


def _class_weights(y, n):
    import torch
    y = y[y >= 0]
    cnt = np.bincount(y, minlength=n).astype(np.float32) + 1
    w = cnt.sum() / (n * cnt)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def image_split(sub, fold, folds, coh):
    """Image indices for encoder training/validation of an outer fold.
    Training = all images of patients that are neither test nor validation
    patients of this fold (includes unpaired images -> more data)."""
    test_p = set(folds[str(fold)]["test_patients"])
    val_p = set(folds[str(fold)]["val_patients"])
    pid = sub.patient_id.values
    tr = np.where(~np.isin(pid, list(test_p | val_p)))[0]
    va = np.where(np.isin(pid, list(val_p)))[0]
    return tr, va


def train_encoder(mod, fold, sub, arr, folds, coh, device):
    import torch
    out = C.PATHS["feat"] / "encoders" / f"fold{fold}" / mod
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        return out / "best.pt"
    U.seed_everything(C.SEED + fold)
    tr, va = image_split(sub, fold, folds, coh)
    y_dr = sub.dr.values.astype(np.int64)
    y_dme = sub.dme.values.astype(np.int64)
    model = build_encoder(mod).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=C.ENC_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=C.ENC_EPOCHS)
    scaler = torch.amp.GradScaler(device.type, enabled=(C.USE_AMP and device.type == "cuda"))
    loss_dr = FocalLoss(_class_weights(y_dr[tr], 3).to(device))
    loss_dme = FocalLoss(_class_weights(y_dme[tr], 2).to(device))
    start, best, bad, hist = 0, np.inf, 0, []
    gen = torch.Generator().manual_seed(C.SEED + fold)

    last = out / "last.pt"
    if last.exists():                                     # ---- resume ----
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, bad, hist = ck["epoch"] + 1, ck["best"], ck["bad"], ck["hist"]
        gen.set_state(ck["gen"].cpu())          # RNG states must be CPU ByteTensors
        torch.set_rng_state(ck["torch_rng"].cpu())
        log.info(f"[enc {mod} f{fold}] resumed at epoch {start}")

    # balanced sampling over joint (DR, DME) strata
    strata = (y_dr[tr] + 1) * 2 + np.maximum(y_dme[tr], 0)
    cnt = np.bincount(strata)
    sw = 1.0 / cnt[strata]
    sw = sw / sw.sum()

    for ep in range(start, C.ENC_EPOCHS):
        t0 = time.time()
        model.train()
        rng = np.random.default_rng(C.SEED + 1000 * fold + ep)
        order = rng.choice(tr, size=len(tr), replace=True, p=sw)
        tl = 0.0
        for i in range(0, len(order), C.ENC_BATCH):
            idx = np.sort(order[i:i + C.ENC_BATCH])
            x = gpu_augment(to_tensor_batch(arr[idx], device), mod, gen)
            ydr = torch.from_numpy(y_dr[idx]).to(device)
            ydme = torch.from_numpy(y_dme[idx]).to(device)
            with torch.autocast(device.type, enabled=(C.USE_AMP and device.type == "cuda")):
                a, b = model(x)
                loss = loss_dr(a, ydr) + loss_dme(b, ydme)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(idx)
        sched.step()
        vl = _eval_loss(model, arr, va, y_dr, y_dme, loss_dr, loss_dme, device)
        hist.append({"epoch": ep, "train_loss": tl / len(order), "val_loss": vl,
                     "sec": time.time() - t0})
        if vl < best:
            best, bad = vl, 0
            U.torch_save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
        U.torch_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "scaler": scaler.state_dict(), "epoch": ep, "best": best, "bad": bad,
                      "hist": hist, "gen": gen.get_state(), "torch_rng": torch.get_rng_state()}, last)
        log.info(f"[enc {mod} f{fold}] ep {ep} train {tl / len(order):.4f} val {vl:.4f} ({time.time() - t0:.0f}s)")
        if bad >= C.ENC_PATIENCE:
            break
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    U.save_json({"epochs": len(hist), "best_val_loss": best,
                 "train_seconds": float(sum(h["sec"] for h in hist)),
                 "n_train_images": len(tr), "n_val_images": len(va)}, out / "done.json")
    U.log_runtime(STAGE, f"encoder_{mod}_fold{fold}", sum(h["sec"] for h in hist))
    return out / "best.pt"


def _eval_loss(model, arr, idx, y_dr, y_dme, ldr, ldme, device):
    import torch
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(idx), 64):
            j = idx[i:i + 64]
            with torch.autocast(device.type, enabled=(C.USE_AMP and device.type == "cuda")):
                a, b = model(to_tensor_batch(arr[j], device))
            l = ldr(a.float(), torch.from_numpy(y_dr[j]).to(device)) + \
                ldme(b.float(), torch.from_numpy(y_dme[j]).to(device))
            tot += l.item() * len(j); n += len(j)
    return tot / max(n, 1)


def extract_embeddings(model, arr, device, bs=64):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(arr), bs):
            x = to_tensor_batch(arr[i:i + bs], device)
            with torch.autocast(device.type, enabled=(C.USE_AMP and device.type == "cuda")):
                e = model(x, return_emb=True) + model(x.flip(-1), return_emb=True)
            out.append((e.float() / 2).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def run_encoders(device=None):
    import torch
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man, coh, folds = load_tables()
    emb_dir = C.PATHS["feat"] / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    for mod in MODALITIES_IMG:
        sub, arr = None, None
        keys = ["frozen"] if C.ENCODER_MODE == "frozen" else [f"fold{k}" for k in range(C.N_FOLDS)]
        for key in keys:
            f = emb_dir / f"{key}_{mod}.npz"
            if f.exists():
                continue
            if arr is None:
                sub, arr = load_image_array(man, mod)
            if key == "frozen":
                model = build_encoder(mod).to(device)
            else:
                k = int(key[4:])
                best = train_encoder(mod, k, sub, arr, folds, coh, device)
                model = build_encoder(mod, pretrained=False).to(device)
                model.load_state_dict(torch.load(best, map_location=device))
            t0 = time.perf_counter()
            emb = extract_embeddings(model, arr, device)
            dt = time.perf_counter() - t0
            n_params = sum(p.numel() for p in model.parameters())
            U.save_npz(f, names=sub.name.values, eye_id=sub.eye_id.values, emb=emb,
                       ms_per_image=np.array(1000 * dt / len(arr)), n_params=np.array(n_params))
            log.info(f"embeddings {key} {mod}: {emb.shape} ({1000 * dt / len(arr):.1f} ms/img)")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


def eye_matrix(npz, eye_ids):
    d = U.load_npz(npz)
    df = pd.DataFrame(d["emb"])
    df["eye_id"] = d["eye_id"]
    g = df.groupby("eye_id").mean()
    return g.loc[eye_ids].values.astype(np.float32)


# ---------------------------------------------------------------------------
# 3b feature selection
# ---------------------------------------------------------------------------
def _mrmr(X, y, k, seed):
    from sklearn.feature_selection import mutual_info_classif
    mi = mutual_info_classif(X, y, random_state=seed)
    cand = np.argsort(mi)[::-1][:min(len(mi), max(4 * k, 100))]
    Xc = X[:, cand]
    corr = np.abs(np.corrcoef(Xc, rowvar=False))
    corr = np.nan_to_num(corr)
    sel = [0]
    while len(sel) < min(k, len(cand)):
        rest = [i for i in range(len(cand)) if i not in sel]
        score = [mi[cand[i]] - corr[i, sel].mean() for i in rest]
        sel.append(rest[int(np.argmax(score))])
    return cand[sel]


def select_features(X, y, method, k, seed=C.SEED):
    """Return indices of the selected columns (fit on training data only)."""
    from sklearn.feature_selection import f_classif, mutual_info_classif
    from sklearn.linear_model import LogisticRegression
    k = min(k, X.shape[1])
    if method == "none" or k >= X.shape[1]:
        return np.arange(X.shape[1])
    if method == "anova":
        f, _ = f_classif(X, y)
        return np.argsort(np.nan_to_num(f))[::-1][:k]
    if method == "mi":
        return np.argsort(mutual_info_classif(X, y, random_state=seed))[::-1][:k]
    if method == "mrmr":
        return _mrmr(X, y, k, seed)
    if method == "lasso":
        lr = LogisticRegression(penalty="l1", solver="saga", C=0.1, max_iter=3000,
                                class_weight="balanced", random_state=seed)
        lr.fit(X, y)
        imp = np.abs(lr.coef_).sum(0)
        return np.argsort(imp)[::-1][:k]
    raise ValueError(method)


def modality_matrices(fold, coh, eye_ids):
    """Raw (unselected) eye-level matrices per modality for the given eyes."""
    emb = C.PATHS["feat"] / "embeddings"
    key = "frozen" if C.ENCODER_MODE == "frozen" else f"fold{fold}"
    from .segmentation import FUNDUS_BIO, OCT_BIO
    bio = pd.read_csv(C.PATHS["seg"] / "biomarkers_eye.csv").set_index("eye_id")
    mats = {
        "fundus": eye_matrix(emb / f"{key}_fundus.npz", eye_ids),
        "oct": eye_matrix(emb / f"{key}_oct.npz", eye_ids),
        "bio": bio.loc[eye_ids, FUNDUS_BIO + OCT_BIO].values.astype(np.float32),
    }
    names = {"fundus": [f"fundus_emb_{i}" for i in range(mats["fundus"].shape[1])],
             "oct": [f"oct_emb_{i}" for i in range(mats["oct"].shape[1])],
             "bio": FUNDUS_BIO + OCT_BIO}
    clin_cols = [c for c in coh.columns if c not in
                 {"eye_id", "patient_id", "dr_f", "dr_o", "dme_f", "dme_o", "n_fundus", "n_oct",
                  "dr", "dme", "fold"}]
    if clin_cols:
        c = pd.get_dummies(coh.set_index("eye_id").loc[eye_ids, clin_cols], dummy_na=False).astype(np.float32)
        mats["clin"] = c.values
        names["clin"] = list(c.columns)
    return mats, names


def run_feature_selection():
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    man, coh, folds = load_tables()
    out = C.PATHS["feat"] / "selected"
    out.mkdir(parents=True, exist_ok=True)
    cy = coh.set_index("eye_id")
    sel_log = U.load_json(C.PATHS["feat"] / "selection_indices.json", {})
    for k in range(C.N_FOLDS):
        parts = {p: folds[str(k)][f"{p}_eyes"] for p in ["train", "val", "test"]}
        mats = {p: modality_matrices(k, coh, ids) for p, ids in parts.items()}
        names = mats["train"][1]
        for task in C.TASKS:
            ys = {p: cy.loc[ids, task.lower()].values.astype(int) for p, ids in parts.items()}
            for method in C.FS_METHODS:
                f = out / f"fold{k}_{task}_{method}.npz"
                if f.exists():
                    continue
                t0 = time.perf_counter()
                save = {f"y_{p}": ys[p] for p in parts}
                save.update({f"eyes_{p}": np.array(parts[p]) for p in parts})
                for mod in mats["train"][0]:
                    Xtr = mats["train"][0][mod]
                    imp = SimpleImputer(strategy="median").fit(Xtr)
                    vt = VarianceThreshold(1e-8).fit(imp.transform(Xtr))
                    sc = StandardScaler().fit(vt.transform(imp.transform(Xtr)))
                    tf = lambda X: sc.transform(vt.transform(imp.transform(X)))
                    Ztr = tf(Xtr)
                    idx = select_features(Ztr, ys["train"], method, C.FS_K.get(mod, 16))
                    kept = np.array(names[mod])[vt.get_support()][idx]
                    for p in parts:
                        save[f"{mod}_{p}"] = tf(mats[p][0][mod])[:, idx].astype(np.float32)
                    save[f"{mod}_names"] = kept
                    sel_log[f"fold{k}|{task}|{method}|{mod}"] = kept.tolist()
                U.save_npz(f, **save)
                U.log_runtime(STAGE, f"fs_{method}_{task}_fold{k}", time.perf_counter() - t0)
        U.save_json(sel_log, C.PATHS["feat"] / "selection_indices.json")
        log.info(f"feature selection fold {k} done")
    stability_table(sel_log)


def stability_table(sel_log):
    """Mean pairwise Jaccard index of the selected feature sets across folds."""
    rows = []
    for task in C.TASKS:
        for method in C.FS_METHODS:
            if method == "none":
                continue
            # fine-tuned embeddings differ per fold, so index overlap is only
            # meaningful for named features (biomarkers / clinical) or frozen encoders
            mods = ["fundus", "oct", "bio", "clin"] if C.ENCODER_MODE == "frozen" else ["bio", "clin"]
            for mod in mods:
                sets = [set(sel_log[key]) for key in sel_log
                        if key.split("|")[1:] == [task, method, mod]]
                if len(sets) < 2:
                    continue
                js = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
                rows.append({"task": task, "method": method, "modality": mod,
                             "k": len(sets[0]), "jaccard_mean": np.mean(js), "jaccard_sd": np.std(js)})
    df = pd.DataFrame(rows)
    U.save_csv(df, C.PATHS["tab"] / "Table_feature_selection_stability.csv")
    # most frequently selected biomarkers (interpretable features)
    rows = []
    for task in C.TASKS:
        from collections import Counter
        cnt = Counter()
        for key, v in sel_log.items():
            t, m, mod = key.split("|")[1:]
            if t == task and m == C.FS_DEFAULT and mod == "bio":
                cnt.update(v)
        for name, c in cnt.most_common():
            rows.append({"task": task, "biomarker": name, "folds_selected": c})
    U.save_csv(pd.DataFrame(rows), C.PATHS["tab"] / "Table_selected_biomarkers.csv")
    return df


# ---------------------------------------------------------------------------
# 3c quantum input construction (used by stage 4)
# ---------------------------------------------------------------------------
def allocate_qubits(mods, n_qubits, dims):
    base = {m: C.QUBIT_ALLOC.get(m, 2) for m in mods}
    tot = sum(base.values())
    raw = {m: base[m] * n_qubits / tot for m in mods}
    alloc = {m: max(1, int(np.floor(raw[m]))) for m in mods}
    while sum(alloc.values()) < n_qubits:
        m = max(mods, key=lambda m: (raw[m] - alloc[m]) if alloc[m] < dims[m] else -1)
        alloc[m] += 1
    while sum(alloc.values()) > n_qubits:
        m = max(mods, key=lambda m: alloc[m])
        alloc[m] -= 1
    return {m: min(alloc[m], dims[m]) for m in mods}


def build_quantum_inputs(fold, task, method, mods, n_qubits=C.N_QUBITS):
    """Returns dict with Xq_{train,val,test} in [0, pi]^n_qubits, Xfull_* (selected
    standardised features, no PCA) and y_*. All transforms fit on train only."""
    from sklearn.decomposition import PCA
    d = U.load_npz(C.PATHS["feat"] / "selected" / f"fold{fold}_{task}_{method}.npz")
    mods = [m for m in mods if f"{m}_train" in d]
    dims = {m: d[f"{m}_train"].shape[1] for m in mods}
    alloc = allocate_qubits(mods, n_qubits, dims)
    out = {f"y_{p}": d[f"y_{p}"] for p in ["train", "val", "test"]}
    q = {p: [] for p in ["train", "val", "test"]}
    evr = {}
    for m in mods:
        pca = PCA(n_components=alloc[m], random_state=C.SEED).fit(d[f"{m}_train"])
        evr[m] = float(pca.explained_variance_ratio_.sum())
        for p in q:
            q[p].append(pca.transform(d[f"{m}_{p}"]))
    Ztr = np.concatenate(q["train"], 1)
    lo, hi = np.percentile(Ztr, 1, 0), np.percentile(Ztr, 99, 0)
    for p in q:
        Z = np.concatenate(q[p], 1)
        out[f"Xq_{p}"] = (np.clip((Z - lo) / (hi - lo + 1e-8), 0, 1) * np.pi).astype(np.float32)
        out[f"Xfull_{p}"] = np.concatenate([d[f"{m}_{p}"] for m in mods], 1).astype(np.float32)
    out["alloc"], out["pca_evr"] = alloc, evr
    return out


def run(force=False):
    U.mount_drive()
    U.seed_everything()
    if U.stage_done(STAGE) and not force:
        log.info(f"{STAGE} already complete - skipping")
        return
    for s in ["01_preprocessing", "02_segmentation"]:
        if not U.stage_done(s):
            raise RuntimeError(f"run stage {s} first")
    with U.timer(STAGE, "encoders"):
        run_encoders()
    with U.timer(STAGE, "feature_selection"):
        run_feature_selection()
    U.mark_stage_done(STAGE, {"encoder_mode": C.ENCODER_MODE})
    log.info(f"{STAGE} complete")
