"""Metrics used both for model selection (stage 4) and reporting (stage 5)."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, log_loss,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def _safe(fn, *a, **k):
    try:
        return float(fn(*a, **k))
    except Exception:
        return float("nan")


def ece_score(y, prob, n_bins=10):
    conf = prob.max(1)
    pred = prob.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def specificity_per_class(y, pred, n):
    cm = confusion_matrix(y, pred, labels=range(n))
    out = []
    for c in range(n):
        tn = cm.sum() - cm[c, :].sum() - cm[:, c].sum() + cm[c, c]
        fp = cm[:, c].sum() - cm[c, c]
        out.append(tn / (tn + fp) if (tn + fp) else np.nan)
    return np.array(out)


def compute_metrics(y, prob, task):
    """y: (N,) int labels; prob: (N, C) class probabilities."""
    y = np.asarray(y).astype(int)
    prob = np.clip(np.asarray(prob, dtype=np.float64), 1e-7, 1)
    prob = prob / prob.sum(1, keepdims=True)
    n = prob.shape[1]
    pred = prob.argmax(1)
    onehot = np.eye(n)[y]
    m = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": _safe(precision_score, y, pred, average="macro", zero_division=0),
        "sensitivity": _safe(recall_score, y, pred, average="macro", zero_division=0),
        "specificity": float(np.nanmean(specificity_per_class(y, pred, n))),
        "f1": _safe(f1_score, y, pred, average="macro", zero_division=0),
        "f1_weighted": _safe(f1_score, y, pred, average="weighted", zero_division=0),
        "kappa": _safe(cohen_kappa_score, y, pred),
        "mcc": _safe(matthews_corrcoef, y, pred),
        "brier": float(((prob - onehot) ** 2).sum(1).mean()),
        "ece": ece_score(y, prob),
        "log_loss": _safe(log_loss, y, prob, labels=list(range(n))),
    }
    if n == 2:
        m["auc"] = _safe(roc_auc_score, y, prob[:, 1])
        m["pr_auc"] = _safe(average_precision_score, y, prob[:, 1])
        # binary sensitivity/specificity of the positive class (clinical definition)
        tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
        tn = ((pred == 0) & (y == 0)).sum(); fp = ((pred == 1) & (y == 0)).sum()
        m["sensitivity_pos"] = tp / (tp + fn) if tp + fn else np.nan
        m["specificity_pos"] = tn / (tn + fp) if tn + fp else np.nan
    else:
        m["auc"] = _safe(roc_auc_score, y, prob, multi_class="ovr", average="macro")
        m["pr_auc"] = _safe(average_precision_score, onehot, prob, average="macro")
        m["qwk"] = _safe(cohen_kappa_score, y, pred, weights="quadratic")
        exp_grade = prob @ np.arange(n)
        m["mae_grade"] = float(np.abs(exp_grade - y).mean())
        if task == "DR":
            # referable DR (NPDR or PDR) vs no DR  - clinically important screening task
            yr = (y >= 1).astype(int); pr = 1 - prob[:, 0]; prd = (pred >= 1).astype(int)
            m["referable_auc"] = _safe(roc_auc_score, yr, pr)
            m["referable_sensitivity"] = float(((prd == 1) & (yr == 1)).sum() / max((yr == 1).sum(), 1))
            m["referable_specificity"] = float(((prd == 0) & (yr == 0)).sum() / max((yr == 0).sum(), 1))
            # severe / proliferative stage (progression end point)
            m["pdr_auc"] = _safe(roc_auc_score, (y == 2).astype(int), prob[:, 2])
    return {k: float(v) for k, v in m.items()}


MAIN_METRICS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "kappa"]
EXTRA_METRICS = ["balanced_accuracy", "qwk", "mcc", "pr_auc", "brier", "ece",
                 "referable_auc", "referable_sensitivity", "referable_specificity", "pdr_auc",
                 "sensitivity_pos", "specificity_pos"]


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test on paired correctness."""
    from scipy.stats import binomtest
    a = pred_a == y
    b = pred_b == y
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "p": 1.0}
    return {"n01": n01, "n10": n10, "p": float(binomtest(n01, n01 + n10, 0.5).pvalue)}


def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        k = max(k, i + 1)                      # guard: NaN never equals itself
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_test(y, s1, s2):
    """DeLong test for two correlated ROC AUCs (binary y). Returns auc1, auc2, p."""
    from scipy.stats import norm
    y = np.asarray(y).astype(int)
    if not (np.all(np.isfinite(s1)) and np.all(np.isfinite(s2))):
        return float("nan"), float("nan"), float("nan")
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for s in (s1, s2):
        s = np.asarray(s, float)
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.r_[s[pos], s[neg]])
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    v01, v10 = np.array(v01), np.array(v10)
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return aucs[0], aucs[1], 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(2 * norm.sf(abs(z)))


def cluster_bootstrap_ci(y, prob, groups, task, metrics=("accuracy", "f1", "auc", "kappa"),
                         n_boot=2000, seed=42):
    """95% CI by resampling PATIENTS (clusters) with replacement."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    vals = {k: [] for k in metrics}
    for _ in range(n_boot):
        gs = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in gs])
        if len(np.unique(y[idx])) < prob.shape[1]:
            continue
        mm = compute_metrics(y[idx], prob[idx], task)
        for k in metrics:
            vals[k].append(mm.get(k, np.nan))
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in vals.items()}
