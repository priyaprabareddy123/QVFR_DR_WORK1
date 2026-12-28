"""
STAGE 4 - Classification: Quantum Variational Fusion Network (QVFN), quantum
kernel SVM and classical baselines, on identical patient-level folds.

QVFN (hybrid quantum-classical)
  input  : per-modality PCA features (fundus | OCT | biomarkers), one feature
           per qubit, scaled to [0, pi]
  encode : angle encoding RY(x_i) on qubit i, re-uploaded in every layer
  VQC    : L layers of trainable Rot(phi, theta, omega) on every qubit followed by a
           CNOT ring; the ring crosses modality boundaries, so entanglement
           mixes fundus, OCT and biomarker qubits (cross-modal correlation)
  readout: <Z_i> on every qubit -> quantum fused vector
  head   : [quantum vector || classical residual(x)] -> MLP -> class probabilities
  loss   : class-weighted cross-entropy (+ ordinal expected-grade term for DR)

MLP_fusion (classical fusion baseline) is the SAME network with the quantum layer
replaced by a classical Linear+Tanh layer of the same width, trained identically,
so any difference is attributable to the quantum layer.

Every run is stored as one JSON (predictions + timing + parameters) and skipped
if it exists -> the stage resumes after a disconnect. Neural models also save a
checkpoint every epoch and resume mid-training.

Outputs (Drive: 04_classification/)
  runs/<run_key>/fold{k}.json   predictions and metadata
  ckpt/<run_key>/fold{k}/last.pt
  circuit_specs.json
"""
import hashlib
import json
import time

import numpy as np
import pandas as pd

from . import config as C
from . import utils as U
from .features import build_quantum_inputs
from .metrics import compute_metrics

STAGE = "04_classification"
log = U.get_logger()


# ---------------------------------------------------------------------------
# Quantum circuit
# ---------------------------------------------------------------------------
def make_qlayer(n_qubits, n_layers, reupload=True):
    import pennylane as qml
    dev = qml.device(C.Q_DEVICE, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        for l in range(n_layers):
            if l == 0 or reupload:
                for i in range(n_qubits):
                    qml.RY(inputs[..., i], wires=i)            # angle encoding
            for i in range(n_qubits):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
            if n_qubits > 1:
                for i in range(n_qubits):                         # ring entanglement
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    layer = qml.qnn.TorchLayer(circuit, {"weights": (n_layers, n_qubits, 3)},
                               init_method=lambda t: __import__("torch").nn.init.uniform_(t, 0, 2 * np.pi))
    return layer, circuit


def circuit_specs(n_qubits=C.N_QUBITS, n_layers=C.Q_LAYERS):
    import pennylane as qml
    import torch
    _, circ = make_qlayer(n_qubits, n_layers)
    x = torch.rand(n_qubits)
    w = torch.rand(n_layers, n_qubits, 3)
    try:
        sp = qml.specs(circ)(x, w)
        res = sp.get("resources", None) if isinstance(sp, dict) else getattr(sp, "resources", None)
        info = {"n_qubits": n_qubits, "n_layers": n_layers,
                "depth": getattr(res, "depth", None),
                "num_gates": getattr(res, "num_gates", None),
                "gate_types": dict(getattr(res, "gate_types", {}) or {}),
                "trainable_quantum_params": n_layers * n_qubits * 3}
    except Exception as e:
        info = {"n_qubits": n_qubits, "n_layers": n_layers, "error": str(e),
                "trainable_quantum_params": n_layers * n_qubits * 3}
    return info, circ, (x, w)


# ---------------------------------------------------------------------------
# Fusion networks
# ---------------------------------------------------------------------------
def build_fusion_net(kind, n_in, n_classes, n_qubits, n_layers, residual=True):
    import torch.nn as nn

    class FusionNet(nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "QVFN":
                self.fuse, _ = make_qlayer(n_qubits, n_layers)
            else:                                   # classical fusion layer, same width
                self.fuse = nn.Sequential(nn.Linear(n_in, n_qubits), nn.Tanh())
            self.residual = residual
            self.res = nn.Sequential(nn.Linear(n_in, 16), nn.ReLU()) if residual else None
            d = n_qubits + (16 if residual else 0)
            self.head = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(32, n_classes))

        def forward(self, x):
            import torch
            z = self.fuse(x).float()
            if self.residual:
                z = torch.cat([z, self.res(x)], 1)
            return self.head(z)

        def quantum_parameters(self):
            return list(self.fuse.parameters()) if kind == "QVFN" else []

    return FusionNet()


def train_fusion_net(kind, data, task, ckpt_dir, n_qubits, n_layers, residual=True, seed=C.SEED):
    import torch
    import torch.nn.functional as F
    U.seed_everything(seed)
    Xtr, ytr = torch.tensor(data["Xq_train"]), torch.tensor(data["y_train"]).long()
    Xva, yva = torch.tensor(data["Xq_val"]), torch.tensor(data["y_val"]).long()
    n_cls = C.TASKS[task]["n_classes"]
    net = build_fusion_net(kind, Xtr.shape[1], n_cls, n_qubits, n_layers, residual)
    qp = net.quantum_parameters()
    qids = {id(p) for p in qp}
    cp = [p for p in net.parameters() if id(p) not in qids]
    groups = [{"params": cp, "lr": C.Q_LR_CLASSICAL}]
    if qp:
        groups.append({"params": qp, "lr": C.Q_LR_QUANTUM})
    opt = torch.optim.Adam(groups, weight_decay=1e-4)
    cnt = np.bincount(data["y_train"], minlength=n_cls).astype(np.float32) + 1
    w = torch.tensor(cnt.sum() / (n_cls * cnt))
    grades = torch.arange(n_cls).float()

    def loss_fn(logits, y):
        l = F.cross_entropy(logits, y, weight=w)
        if task == "DR":                           # ordinal-aware term
            p = logits.softmax(1)
            l = l + 0.5 * ((p @ grades - y.float()) ** 2).mean() / (n_cls - 1) ** 2
        return l

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last, best_p = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    start, best, bad, hist = 0, np.inf, 0, []
    gen = torch.Generator().manual_seed(seed)
    if last.exists():
        ck = torch.load(last, weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, best, bad, hist = ck["epoch"] + 1, ck["best"], ck["bad"], ck["hist"]
        gen.set_state(ck["gen"].cpu())          # RNG states must be CPU ByteTensors
        log.info(f"[{kind}] resumed from epoch {start} ({ckpt_dir.parent.name}/{ckpt_dir.name})")
    t_train = sum(h["sec"] for h in hist)
    for ep in range(start, C.Q_EPOCHS):
        if bad >= C.Q_PATIENCE:
            break
        t0 = time.perf_counter()
        net.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        tl = 0.0
        for i in range(0, len(perm), C.Q_BATCH):
            b = perm[i:i + C.Q_BATCH]
            opt.zero_grad()
            loss = loss_fn(net(Xtr[b]), ytr[b])
            loss.backward()
            opt.step()
            tl += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            vl = loss_fn(net(Xva), yva).item()
        sec = time.perf_counter() - t0
        t_train += sec
        hist.append({"epoch": ep, "train_loss": tl / len(perm), "val_loss": vl, "sec": sec})
        if vl < best - 1e-4:
            best, bad = vl, 0
            U.torch_save(net.state_dict(), best_p)
        else:
            bad += 1
        U.torch_save({"model": net.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best,
                      "bad": bad, "hist": hist, "gen": gen.get_state()}, last)
    net.load_state_dict(torch.load(best_p, weights_only=False))
    net.eval()
    Xte = torch.tensor(data["Xq_test"])
    with torch.no_grad():
        logit_val = net(Xva)
    # post-hoc temperature scaling on the validation split (calibration only:
    # it does not change the predicted class)
    logT = torch.zeros(1, requires_grad=True)
    topt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)

    def _closure():
        topt.zero_grad()
        l = F.cross_entropy(logit_val / logT.clamp(-3, 3).exp(), yva)
        l.backward()
        return l
    topt.step(_closure)
    T = float(logT.detach().clamp(-3, 3).exp().item())
    if not np.isfinite(T):                     # LBFGS can diverge on tiny / separable splits
        T = 1.0
    with torch.no_grad():
        t0 = time.perf_counter()
        prob = (net(Xte) / T).softmax(1).numpy()
        t_inf = (time.perf_counter() - t0) / len(Xte)
        prob_val = (logit_val / T).softmax(1).numpy()
    n_q = sum(p.numel() for p in qp)
    n_all = sum(p.numel() for p in net.parameters())
    return {"prob": prob, "prob_val": prob_val, "train_sec": t_train, "infer_ms": 1000 * t_inf,
            "n_params": n_all, "n_quantum_params": n_q, "n_classical_params": n_all - n_q,
            "history": hist, "epochs_run": len(hist), "temperature": T}


# ---------------------------------------------------------------------------
# Quantum kernel SVM
# ---------------------------------------------------------------------------
def quantum_states(X, n_qubits, bandwidth):
    """State vectors of the IQP-style feature map (exact simulation)."""
    import pennylane as qml
    import torch
    dev = qml.device(C.Q_DEVICE, wires=n_qubits)

    @qml.qnode(dev, interface="torch")
    def fmap(x):
        qml.IQPEmbedding(x * bandwidth, wires=range(n_qubits), n_repeats=2)
        return qml.state()

    out = []
    for i in range(0, len(X), 256):
        out.append(fmap(torch.tensor(X[i:i + 256])).detach().numpy())
    return np.concatenate(out)


def fidelity_kernel(Sa, Sb):
    return np.abs(Sa.conj() @ Sb.T) ** 2


def run_qsvm(data, task):
    from sklearn.svm import SVC
    n_q = data["Xq_train"].shape[1]
    best = None
    t0 = time.perf_counter()
    for bw in (0.25, 0.5, 1.0):
        Str, Sva = quantum_states(data["Xq_train"], n_q, bw), quantum_states(data["Xq_val"], n_q, bw)
        Ktr, Kva = fidelity_kernel(Str, Str), fidelity_kernel(Sva, Str)
        for Cc in (0.1, 1, 10):
            m = SVC(kernel="precomputed", C=Cc, probability=True, class_weight="balanced",
                    random_state=C.SEED).fit(Ktr, data["y_train"])
            s = compute_metrics(data["y_val"], m.predict_proba(Kva), task)["f1"]
            if best is None or s > best[0]:
                best = (s, bw, Cc, m, Str)
    _, bw, Cc, m, Str = best
    t_train = time.perf_counter() - t0
    t1 = time.perf_counter()
    Ste = quantum_states(data["Xq_test"], n_q, bw)
    prob = m.predict_proba(fidelity_kernel(Ste, Str))
    t_inf = (time.perf_counter() - t1) / len(Ste)
    return {"prob": prob, "train_sec": t_train, "infer_ms": 1000 * t_inf,
            "params": {"bandwidth": bw, "C": Cc}, "n_support_vectors": int(m.support_.size)}


# ---------------------------------------------------------------------------
# Classical baselines (hyper-parameters tuned on the inner validation split)
# ---------------------------------------------------------------------------
def _grid(name):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    s = C.SEED
    if name == "LR":
        return [LogisticRegression(C=c, max_iter=5000, class_weight="balanced", random_state=s)
                for c in (0.01, 0.1, 1, 10)]
    if name.startswith("SVM"):
        return [SVC(C=c, kernel="rbf", gamma="scale", probability=True, class_weight="balanced",
                    random_state=s) for c in (0.1, 1, 10)]
    if name == "RF":
        return [RandomForestClassifier(n_estimators=300, max_depth=d, class_weight="balanced_subsample",
                                       random_state=s, n_jobs=-1) for d in (None, 5, 10)]
    if name.startswith("XGB"):
        try:
            from xgboost import XGBClassifier
            return [XGBClassifier(n_estimators=300, max_depth=d, learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, random_state=s, n_jobs=-1, verbosity=0,
                                  eval_metric="mlogloss") for d in (2, 3, 5)]
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier
            return [HistGradientBoostingClassifier(max_depth=d, random_state=s, class_weight="balanced")
                    for d in (2, 3, 5)]
    if name == "KNN":
        return [KNeighborsClassifier(n_neighbors=k, weights="distance") for k in (3, 5, 9, 15)]
    raise ValueError(name)


def run_sklearn(name, data, task):
    from sklearn.utils.class_weight import compute_sample_weight
    key = "Xfull" if name.endswith("_full") else "Xq"
    Xtr, Xva, Xte = data[f"{key}_train"], data[f"{key}_val"], data[f"{key}_test"]
    ytr = data["y_train"]
    best = None
    t0 = time.perf_counter()
    for m in _grid(name):
        if name.startswith("XGB"):
            m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
        else:
            m.fit(Xtr, ytr)
        s = compute_metrics(data["y_val"], m.predict_proba(Xva), task)["f1"]
        if best is None or s > best[0]:
            best = (s, m)
    t_train = time.perf_counter() - t0
    m = best[1]
    t1 = time.perf_counter()
    prob = m.predict_proba(Xte)
    t_inf = (time.perf_counter() - t1) / len(Xte)
    return {"prob": prob, "train_sec": t_train, "infer_ms": 1000 * t_inf,
            "params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                       for k, v in m.get_params().items() if k in
                       ("C", "max_depth", "n_neighbors", "n_estimators", "kernel")},
            "n_features": Xtr.shape[1]}


# ---------------------------------------------------------------------------
# Experiment definition
# ---------------------------------------------------------------------------
def run_spec(model, task, method=C.FS_DEFAULT, mods=C.MAIN_MODALITIES, n_qubits=C.N_QUBITS,
             n_layers=C.Q_LAYERS, residual=True):
    return {"model": model, "task": task, "fs": method, "mods": mods, "n_qubits": n_qubits,
            "n_layers": n_layers, "residual": residual}


def run_key(spec):
    s = f'{spec["task"]}__{spec["model"]}__fs-{spec["fs"]}__m-{spec["mods"]}__q{spec["n_qubits"]}'
    if spec["model"] in ("QVFN", "MLP_fusion"):
        s += f'__L{spec["n_layers"]}' + ("" if spec["residual"] else "__nores")
    return s


def experiments():
    """Returns {experiment_name: [run specs]} - duplicates are run only once."""
    E = {"main": [], "fs_ablation": [], "modality_ablation": [], "depth_ablation": []}
    for task in C.TASKS:
        for m in C.BASELINES + ["SVM_full", "XGB_full"]:
            E["main"].append(run_spec(m, task))
        for fs in C.FS_METHODS:
            for m in ["QVFN", "MLP_fusion", "SVM"]:
                E["fs_ablation"].append(run_spec(m, task, method=fs))
        for ms in C.MODALITY_SETS:
            for m in ["QVFN", "MLP_fusion", "SVM"]:
                E["modality_ablation"].append(run_spec(m, task, mods=ms))
    if C.RUN_DEPTH_ABLATION:
        for task in C.TASKS:
            for L in (1, 2, 3, 4):
                E["depth_ablation"].append(run_spec("QVFN", task, n_layers=L))
            for q in (4, 6):
                E["depth_ablation"].append(run_spec("QVFN", task, n_qubits=q))
            E["depth_ablation"].append(run_spec("QVFN", task, residual=False))
    return E


def execute(spec, fold):
    key = run_key(spec)
    out = C.PATHS["cls"] / "runs" / key / f"fold{fold}.json"
    if out.exists():
        return U.load_json(out)
    mods = C.MODALITY_SETS[spec["mods"]]
    data = build_quantum_inputs(fold, spec["task"], spec["fs"], mods, spec["n_qubits"])
    m = spec["model"]
    if m in ("QVFN", "MLP_fusion"):
        r = train_fusion_net(m, data, spec["task"], C.PATHS["cls"] / "ckpt" / key / f"fold{fold}",
                             spec["n_qubits"], spec["n_layers"], spec["residual"], seed=C.SEED + fold)
    elif m == "QSVM":
        r = run_qsvm(data, spec["task"])
    else:
        r = run_sklearn(m, data, spec["task"])
    prob = np.asarray(r.pop("prob"))
    r.pop("prob_val", None)
    met = compute_metrics(data["y_test"], prob, spec["task"])
    rec = {"spec": spec, "fold": fold, "y_true": data["y_test"].tolist(), "prob": prob.tolist(),
           "eyes": U.load_npz(C.PATHS["feat"] / "selected" /
                              f'fold{fold}_{spec["task"]}_{spec["fs"]}.npz')["eyes_test"].tolist(),
           "metrics": met, "qubit_alloc": data["alloc"], "pca_evr": data["pca_evr"], **r}
    U.save_json(rec, out)
    U.log_runtime(STAGE, f"{key}_fold{fold}", r["train_sec"])
    log.info(f"{key} fold{fold}: acc {met['accuracy']:.3f} f1 {met['f1']:.3f} auc {met['auc']:.3f} "
             f"({r['train_sec']:.1f}s)")
    return rec


def run(force=False, only=None):
    """only: list of experiment names to run (default all)."""
    U.mount_drive()
    U.seed_everything()
    if U.stage_done(STAGE) and not force:
        log.info(f"{STAGE} already complete - skipping")
        return
    if not U.stage_done("03_features"):
        raise RuntimeError("run stage 3 first")
    info, _, _ = circuit_specs()
    U.save_json(info, C.PATHS["cls"] / "circuit_specs.json")
    E = experiments()
    U.save_json({k: [run_key(s) for s in v] for k, v in E.items()}, C.PATHS["cls"] / "experiments.json")
    seen = set()
    order = ["main", "fs_ablation", "modality_ablation", "depth_ablation"]
    for name in order:
        if only and name not in only:
            continue
        specs = [s for s in E[name] if run_key(s) not in seen]
        seen |= {run_key(s) for s in specs}
        log.info(f"experiment {name}: {len(specs)} configurations x {C.N_FOLDS} folds")
        for spec in specs:
            for k in range(C.N_FOLDS):
                execute(spec, k)
    if not only:
        U.mark_stage_done(STAGE)
    log.info(f"{STAGE} complete")


def find_bad_runs(fix=False, root=None):
    """Runs whose saved probabilities contain NaN (temperature scaling diverged in
    versions before the validation update). With fix=True they are moved to
    04_classification/_bad_runs/ together with their checkpoints, so that
    run()/execute() recomputes them with the fixed code."""
    import shutil
    root = root or C.PATHS["cls"]
    bad = []
    for f in sorted((root / "runs").glob("*/fold*.json")):
        r = U.load_json(f)
        if not np.all(np.isfinite(np.asarray(r["prob"], float))):
            bad.append(f)
    for f in bad:
        log.warning(f"non-finite predictions: {f.parent.name}/{f.name}")
        if fix:
            dst = root / "_bad_runs" / f.parent.name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(dst / f.name))
            ck = root / "ckpt" / f.parent.name / f.stem
            if ck.exists():
                shutil.move(str(ck), str(dst / f"ckpt_{f.stem}"))
    log.info(f"{len(bad)} run(s) with non-finite predictions" + (" moved; rerun stage 4" if fix and bad else ""))
    return bad
