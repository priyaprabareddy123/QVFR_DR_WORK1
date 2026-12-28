"""
STAGE 5 - Evaluation and publication outputs.

Reads every run of stage 4 and writes (Drive: 05_results/)
tables/  (CSV + LaTeX + one Excel workbook "All_tables.xlsx")
  Table_main_<task>.csv            mean ± SD over 5 folds, all models
  Table_main_<task>_CI.csv         pooled out-of-fold metrics with patient-level bootstrap 95% CI
  Table_stats_<task>.csv           QVFN vs every model: McNemar, DeLong (AUC), Wilcoxon over folds
  Table_fs_ablation_<task>.csv     feature-selection ablation
  Table_modality_ablation_<task>.csv
  Table_depth_ablation_<task>.csv  qubits / layers / residual
  Table_complexity.csv             parameters, training time, inference time per sample
  Table_per_class_<task>.csv       per-class sensitivity / specificity / F1 (QVFN)
figures/ (300 dpi PNG + vector PDF)
  Fig_confusion_<task>_<model>, Fig_ROC_<task>_QVFN, Fig_ROC_compare_<task>,
  Fig_calibration_<task>, Fig_PR_<task>, Fig_ablation_*, Fig_depth_<task>,
  Fig_training_curves_<task>, Fig_QVFN_circuit
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import utils as U
from .metrics import (EXTRA_METRICS, MAIN_METRICS, cluster_bootstrap_ci, compute_metrics,
                      delong_test, mcnemar, specificity_per_class)

STAGE = "05_evaluation"
log = U.get_logger()

# validated categorical palette (fixed model -> colour, never re-assigned)
MODEL_COLORS = {"QVFN": "#2a78d6", "MLP_fusion": "#eb6834", "SVM": "#1baf7a", "XGB": "#eda100",
                "RF": "#e87ba4", "LR": "#008300", "KNN": "#6250d6", "QSVM": "#e34948",
                "SVM_full": "#1baf7a", "XGB_full": "#eda100"}
MODEL_STYLE = {"QVFN": "-", "QSVM": "--", "MLP_fusion": "-.", "SVM": ":", "XGB": (0, (5, 1)),
               "RF": (0, (3, 1, 1, 1)), "LR": (0, (1, 1)), "KNN": (0, (5, 3))}
MODEL_LABEL = {"QVFN": "QVFN (proposed)", "MLP_fusion": "Classical fusion MLP", "QSVM": "Quantum-kernel SVM",
               "SVM": "SVM-RBF", "XGB": "XGBoost", "RF": "Random forest", "LR": "Logistic regression",
               "KNN": "k-NN", "SVM_full": "SVM-RBF (all selected features)",
               "XGB_full": "XGBoost (all selected features)"}


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.edgecolor": "#c3c2b7",
        "lines.linewidth": 2, "savefig.dpi": C.FIG_DPI, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white"})


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_runs():
    rows, preds = [], {}
    for d in sorted((C.PATHS["cls"] / "runs").glob("*")):
        recs = [U.load_json(p) for p in sorted(d.glob("fold*.json"))]
        if not recs:
            continue
        for r in recs:
            rows.append({"key": d.name, **r["spec"], "fold": r["fold"], **r["metrics"],
                         "train_sec": r.get("train_sec"), "infer_ms": r.get("infer_ms"),
                         "n_params": r.get("n_params"), "n_quantum_params": r.get("n_quantum_params"),
                         "epochs_run": r.get("epochs_run")})
        if len(recs) == C.N_FOLDS:
            preds[d.name] = {
                "spec": recs[0]["spec"],
                "y": np.concatenate([r["y_true"] for r in recs]).astype(int),
                "prob": np.concatenate([np.asarray(r["prob"]) for r in recs]),
                "eyes": np.concatenate([r["eyes"] for r in recs]),
                "fold": np.concatenate([[r["fold"]] * len(r["y_true"]) for r in recs]),
                "folds": recs}
    return pd.DataFrame(rows), preds


def _fmt(m, s, nd=3):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def summarise(df, keys, metrics, by="model"):
    sub = df[df.key.isin(keys)]
    out = []
    for name, g in sub.groupby(by, sort=False):
        r = {by: name, "n_folds": len(g)}
        for m in metrics:
            if m in g and g[m].notna().any():
                r[m] = _fmt(g[m].mean(), g[m].std(ddof=1) if len(g) > 1 else 0.0)
                r[m + "_mean"] = g[m].mean()
        out.append(r)
    return pd.DataFrame(out)


def save_table(df, name):
    U.save_csv(df, C.PATHS["tab"] / f"{name}.csv")
    try:
        show = df[[c for c in df.columns if not c.endswith("_mean")]]
        (C.PATHS["tab"] / f"{name}.tex").write_text(show.to_latex(index=False, escape=True))
    except Exception:
        pass
    return df


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def main_tables(df, preds, E):
    for task in C.TASKS:
        keys = [k for k in E["main"] if k.startswith(task + "__")]
        mets = MAIN_METRICS + [m for m in EXTRA_METRICS if m in df.columns]
        t = summarise(df, keys, mets)
        if len(t):
            t["model"] = t["model"].map(lambda m: MODEL_LABEL.get(m, m))
            t = t.sort_values("f1_mean", ascending=False)
        save_table(t, f"Table_main_{task}")
        # pooled OOF + patient-level bootstrap CI
        rows = []
        for k in keys:
            if k not in preds:
                continue
            p = preds[k]
            groups = [e.split("_")[0] for e in p["eyes"]]
            pooled = compute_metrics(p["y"], p["prob"], task)
            ci = cluster_bootstrap_ci(p["y"], p["prob"], groups, task,
                                      metrics=("accuracy", "sensitivity", "specificity", "f1", "auc", "kappa"),
                                      n_boot=C.N_BOOTSTRAP)
            r = {"model": MODEL_LABEL.get(p["spec"]["model"], p["spec"]["model"])}
            for m, (lo, hi) in ci.items():
                r[m] = f"{pooled[m]:.3f} ({lo:.3f}-{hi:.3f})"
            rows.append(r)
        save_table(pd.DataFrame(rows), f"Table_main_{task}_CI")


def stats_tables(df, preds, E):
    from scipy.stats import friedmanchisquare, wilcoxon
    for task in C.TASKS:
        keys = [k for k in E["main"] if k.startswith(task + "__") and k in preds]
        ref = [k for k in keys if preds[k]["spec"]["model"] == "QVFN"]
        if not ref:
            continue
        q = preds[ref[0]]
        rows = []
        for k in keys:
            if k == ref[0]:
                continue
            o = preds[k]
            assert (o["eyes"] == q["eyes"]).all()
            r = {"comparison": f'QVFN vs {MODEL_LABEL.get(o["spec"]["model"], o["spec"]["model"])}'}
            mc = mcnemar(q["y"], q["prob"].argmax(1), o["prob"].argmax(1))
            r["mcnemar_p"] = mc["p"]
            if q["prob"].shape[1] == 2:
                a1, a2, p = delong_test(q["y"], q["prob"][:, 1], o["prob"][:, 1])
                r.update({"auc_QVFN": a1, "auc_other": a2, "delong_p": p})
            else:
                yb = (q["y"] >= 1).astype(int)
                a1, a2, p = delong_test(yb, 1 - q["prob"][:, 0], 1 - o["prob"][:, 0])
                r.update({"referable_auc_QVFN": a1, "referable_auc_other": a2, "delong_p": p})
            fa = df[(df.key == ref[0])].sort_values("fold")["f1"].values
            fb = df[(df.key == k)].sort_values("fold")["f1"].values
            try:
                r["wilcoxon_f1_p"] = float(wilcoxon(fa, fb).pvalue)
            except Exception:
                r["wilcoxon_f1_p"] = np.nan
            rows.append(r)
        t = pd.DataFrame(rows)
        try:
            mats = [df[df.key == k].sort_values("fold")["f1"].values for k in keys]
            fr = friedmanchisquare(*mats)
            t.attrs["friedman"] = float(fr.pvalue)
            t = pd.concat([t, pd.DataFrame([{"comparison": "Friedman test across all models (F1 over folds)",
                                             "friedman_p": float(fr.pvalue)}])])
        except Exception:
            pass
        save_table(t, f"Table_stats_{task}")


def ablation_tables(df, E):
    for task in C.TASKS:
        mets = ["accuracy", "f1", "auc", "kappa"] + (["qwk"] if task == "DR" else [])
        for name, by in [("fs_ablation", "fs"), ("modality_ablation", "mods")]:
            keys = [k for k in E.get(name, []) if k.startswith(task + "__")]
            sub = df[df.key.isin(keys)]
            if not len(sub):
                continue
            rows = []
            for (v, m), g in sub.groupby([by, "model"], sort=False):
                r = {by: v, "model": MODEL_LABEL.get(m, m)}
                for mt in mets:
                    r[mt] = _fmt(g[mt].mean(), g[mt].std(ddof=1))
                    r[mt + "_mean"] = g[mt].mean()
                rows.append(r)
            save_table(pd.DataFrame(rows), f"Table_{name}_{task}")
        keys = [k for k in E.get("depth_ablation", []) if k.startswith(task + "__")]
        keys = keys + [k for k in E["main"] if k.startswith(task + "__QVFN")]
        sub = df[df.key.isin(keys)].copy()
        if len(sub):
            sub["config"] = sub.apply(lambda r: f'{r.n_qubits} qubits, {r.n_layers} layers'
                                      + ("" if r.residual else ", no residual"), axis=1)
            rows = []
            for cfg, g in sub.groupby("config"):
                r = {"config": cfg, "n_qubits": g.n_qubits.iloc[0], "n_layers": g.n_layers.iloc[0],
                     "residual": g.residual.iloc[0], "quantum_params": g.n_quantum_params.iloc[0],
                     "train_sec": _fmt(g.train_sec.mean(), g.train_sec.std(ddof=1), 1)}
                for mt in mets:
                    r[mt] = _fmt(g[mt].mean(), g[mt].std(ddof=1))
                    r[mt + "_mean"] = g[mt].mean()
                rows.append(r)
            save_table(pd.DataFrame(rows).sort_values(["residual", "n_qubits", "n_layers"]),
                       f"Table_depth_ablation_{task}")


def complexity_table(df, E):
    rows = []
    for task in C.TASKS:
        keys = [k for k in E["main"] if k.startswith(task + "__")]
        for m, g in df[df.key.isin(keys)].groupby("model", sort=False):
            rows.append({"task": task, "model": MODEL_LABEL.get(m, m),
                         "trainable_params": g.n_params.iloc[0] if g.n_params.notna().any() else "n/a",
                         "quantum_params": g.n_quantum_params.iloc[0] if g.n_quantum_params.notna().any() else 0,
                         "train_sec_per_fold": _fmt(g.train_sec.mean(), g.train_sec.std(ddof=1), 2),
                         "inference_ms_per_eye": _fmt(g.infer_ms.mean(), g.infer_ms.std(ddof=1), 3)})
    t = pd.DataFrame(rows)
    # front-end cost (shared by all models)
    extra = []
    seg = U.load_json(C.PATHS["seg"] / "segmentation_timing.json", {})
    for k, v in seg.items():
        extra.append({"task": "all", "model": f"segmentation ({k})", "inference_ms_per_eye": f"{v:.1f}"})
    emb_dir = C.PATHS["feat"] / "embeddings"
    for mod in ["fundus", "oct"]:
        f = sorted(emb_dir.glob(f"*_{mod}.npz"))
        if f:
            d = U.load_npz(f[0])
            enc_t = [U.load_json(p).get("train_seconds", np.nan) for p in
                     (C.PATHS["feat"] / "encoders").glob(f"fold*/{mod}/done.json")]
            extra.append({"task": "all", "model": f"{mod} encoder",
                          "trainable_params": int(d["n_params"]),
                          "train_sec_per_fold": _fmt(np.mean(enc_t), np.std(enc_t), 1) if enc_t else "frozen",
                          "inference_ms_per_eye": f'{float(d["ms_per_image"]):.2f} (per image)'})
    t = pd.concat([t, pd.DataFrame(extra)], ignore_index=True)
    circ = U.load_json(C.PATHS["cls"] / "circuit_specs.json", {})
    if circ:
        t = pd.concat([t, pd.DataFrame([{"task": "all", "model": "QVFN circuit",
                                         "trainable_params": circ.get("trainable_quantum_params"),
                                         "train_sec_per_fold": f'depth {circ.get("depth")}, gates {circ.get("num_gates")}'}])])
    save_table(t, "Table_complexity")


def per_class_table(preds, E):
    for task in C.TASKS:
        k = [k for k in E["main"] if k.startswith(task + "__QVFN") and k in preds]
        if not k:
            continue
        p = preds[k[0]]
        from sklearn.metrics import precision_recall_fscore_support
        pred = p["prob"].argmax(1)
        n = p["prob"].shape[1]
        pr, rc, f1, sup = precision_recall_fscore_support(p["y"], pred, labels=range(n), zero_division=0)
        sp = specificity_per_class(p["y"], pred, n)
        t = pd.DataFrame({"class": C.TASKS[task]["class_names"], "support": sup, "precision": pr,
                          "sensitivity": rc, "specificity": sp, "f1": f1}).round(3)
        save_table(t, f"Table_per_class_{task}")


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def fig_confusion(preds, E):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    for task in C.TASKS:
        names = C.TASKS[task]["class_names"]
        for model in ["QVFN", "MLP_fusion", "QSVM", "SVM"]:
            k = [k for k in E["main"] if k.startswith(f"{task}__{model}__") and k in preds]
            if not k:
                continue
            p = preds[k[0]]
            cm = confusion_matrix(p["y"], p["prob"].argmax(1), labels=range(len(names)))
            cmn = cm / cm.sum(1, keepdims=True).clip(1)
            fig, ax = plt.subplots(figsize=(3.5, 3.1))
            ax.grid(False)
            im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(j, i, f"{cm[i, j]}\n({100 * cmn[i, j]:.1f}%)", ha="center", va="center",
                            fontsize=8, color="white" if cmn[i, j] > 0.55 else "#0b0b0b")
            ax.set_xticks(range(len(names)), names)
            ax.set_yticks(range(len(names)), names)
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            ax.set_title(f"{MODEL_LABEL[model]} - {task}")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            U.save_figure(fig, f"Fig_confusion_{task}_{model}")
            plt.close(fig)


def _roc_targets(task, y, prob):
    """List of (label, y_binary, score) for ROC plots."""
    if prob.shape[1] == 2:
        return [("DME", y, prob[:, 1])]
    # class 0 vs rest is identical to "referable DR", so only classes >= 1 are listed
    out = [(f"{c} vs rest", (y == i).astype(int), prob[:, i])
           for i, c in enumerate(C.TASKS[task]["class_names"]) if i >= 1]
    out.append(("Referable DR", (y >= 1).astype(int), 1 - prob[:, 0]))
    return out


def fig_roc_qvfn(preds, E):
    """Mean ROC over folds with ±1 SD band, per target."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
    for task in C.TASKS:
        k = [k for k in E["main"] if k.startswith(f"{task}__QVFN__") and k in preds]
        if not k:
            continue
        folds = preds[k[0]]["folds"]
        fig, ax = plt.subplots(figsize=(3.6, 3.4))
        grid = np.linspace(0, 1, 201)
        n_t = len(_roc_targets(task, np.array(folds[0]["y_true"]), np.asarray(folds[0]["prob"])))
        for t in range(n_t):
            tprs, aucs, lab = [], [], None
            for r in folds:
                lab, yb, s = _roc_targets(task, np.array(r["y_true"]), np.asarray(r["prob"]))[t]
                if len(np.unique(yb)) < 2:
                    continue
                fpr, tpr, _ = roc_curve(yb, s)
                tprs.append(np.interp(grid, fpr, tpr)); tprs[-1][0] = 0
                aucs.append(auc(fpr, tpr))
            if not tprs:
                continue
            mt, st = np.mean(tprs, 0), np.std(tprs, 0)
            ax.plot(grid, mt, color=colors[t % 4], label=f"{lab} (AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f})")
            ax.fill_between(grid, np.clip(mt - st, 0, 1), np.clip(mt + st, 0, 1), color=colors[t % 4], alpha=0.12, lw=0)
        ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=1, ls="--")
        ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity")
        ax.set_title(f"QVFN ROC ({task}, {C.N_FOLDS}-fold mean ± SD)")
        ax.legend(loc="lower right", frameon=False)
        ax.set_aspect("equal")
        U.save_figure(fig, f"Fig_ROC_{task}_QVFN")
        plt.close(fig)


def fig_roc_compare(preds, E):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, roc_auc_score
    show = ["QVFN", "QSVM", "MLP_fusion", "SVM", "XGB", "RF"]
    for task in C.TASKS:
        fig, ax = plt.subplots(figsize=(3.6, 3.4))
        for m in show:
            k = [k for k in E["main"] if k.startswith(f"{task}__{m}__") and k in preds]
            if not k:
                continue
            p = preds[k[0]]
            lab, yb, s = _roc_targets(task, p["y"], p["prob"])[-1]
            fpr, tpr, _ = roc_curve(yb, s)
            ax.plot(fpr, tpr, color=MODEL_COLORS[m], ls=MODEL_STYLE.get(m, "-"),
                    lw=2.4 if m == "QVFN" else 1.6,
                    label=f"{MODEL_LABEL[m]} ({roc_auc_score(yb, s):.3f})")
        ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=1, ls="--")
        ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity")
        ax.set_title(f"{'Referable DR' if task == 'DR' else 'DME'}: pooled out-of-fold ROC")
        ax.legend(loc="lower right", frameon=False, fontsize=7)
        ax.set_aspect("equal")
        U.save_figure(fig, f"Fig_ROC_compare_{task}")
        plt.close(fig)


def fig_calibration_pr(preds, E):
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve, average_precision_score
    for task in C.TASKS:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3))
        for m in ["QVFN", "QSVM", "MLP_fusion", "SVM"]:
            k = [k for k in E["main"] if k.startswith(f"{task}__{m}__") and k in preds]
            if not k:
                continue
            p = preds[k[0]]
            lab, yb, s = _roc_targets(task, p["y"], p["prob"])[-1]
            fr, mp = calibration_curve(yb, s, n_bins=8, strategy="quantile")
            brier = np.mean((s - yb) ** 2)
            a1.plot(mp, fr, marker="o", ms=4, color=MODEL_COLORS[m], ls=MODEL_STYLE.get(m, "-"),
                    label=f"{MODEL_LABEL[m]} (Brier {brier:.3f})")
            pr, rc, _ = precision_recall_curve(yb, s)
            a2.plot(rc, pr, color=MODEL_COLORS[m], ls=MODEL_STYLE.get(m, "-"),
                    label=f"{MODEL_LABEL[m]} (AP {average_precision_score(yb, s):.3f})")
        a1.plot([0, 1], [0, 1], color="#c3c2b7", lw=1, ls="--")
        a1.set_xlabel("Predicted probability"); a1.set_ylabel("Observed frequency")
        a1.set_title("Calibration"); a1.legend(frameon=False, fontsize=7)
        a2.set_xlabel("Recall (sensitivity)"); a2.set_ylabel("Precision")
        a2.set_title("Precision-recall"); a2.legend(frameon=False, fontsize=7)
        fig.suptitle("Referable DR" if task == "DR" else "DME", fontsize=10)
        fig.tight_layout()
        U.save_figure(fig, f"Fig_calibration_PR_{task}")
        plt.close(fig)


def fig_ablation_bars():
    import matplotlib.pyplot as plt
    for name, by in [("fs_ablation", "fs"), ("modality_ablation", "mods")]:
        for task in C.TASKS:
            f = C.PATHS["tab"] / f"Table_{name}_{task}.csv"
            if not f.exists():
                continue
            t = pd.read_csv(f)
            metric = "qwk" if task == "DR" else "auc"
            pref = [MODEL_LABEL[m] for m in ["QVFN", "MLP_fusion", "SVM"]]
            models = [m for m in pref if m in set(t.model)] + [m for m in dict.fromkeys(t.model) if m not in pref]
            order = C.FS_METHODS if by == "fs" else list(C.MODALITY_SETS)
            groups = [g for g in order if g in set(t[by])]
            nice = {"none": "None", "anova": "ANOVA", "mi": "MI", "mrmr": "mRMR", "lasso": "LASSO",
                    "fundus": "Fundus", "oct": "OCT", "fundus+bio": "Fundus+Bio",
                    "fundus+oct": "Fundus+OCT", "fundus+oct+bio": "Fundus+OCT+Bio"}
            fig, ax = plt.subplots(figsize=(max(4.5, 1.1 * len(groups) + 1), 3.2))
            w = 0.8 / len(models)
            inv = {v: k for k, v in MODEL_LABEL.items()}
            for i, m in enumerate(models):
                sub = t[t.model == m].set_index(by).reindex(groups)
                sd = sub[metric].astype(str).str.split("±").str[1].astype(float)
                ax.bar(np.arange(len(groups)) + (i - (len(models) - 1) / 2) * w, sub[metric + "_mean"],
                       w * 0.92, yerr=sd, capsize=2, color=MODEL_COLORS.get(inv.get(m, m), "#999"),
                       label=m, error_kw={"lw": 0.8, "ecolor": "#555"})
            ax.set_xticks(range(len(groups)), [nice.get(g, g) for g in groups], rotation=15)
            ax.set_ylabel(metric.upper() + " (mean ± SD)")
            lo = np.nanmin(t[metric + "_mean"]) - 0.15
            ax.set_ylim(max(0, lo), 1)
            ax.legend(frameon=False, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.15))
            ax.grid(axis="x", visible=False)
            U.save_figure(fig, f"Fig_{name}_{task}")
            plt.close(fig)


def fig_depth():
    import matplotlib.pyplot as plt
    for task in C.TASKS:
        f = C.PATHS["tab"] / f"Table_depth_ablation_{task}.csv"
        if not f.exists():
            continue
        t = pd.read_csv(f)
        metric = "qwk" if task == "DR" else "auc"
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
        L = t[(t.n_qubits == C.N_QUBITS) & t.residual].sort_values("n_layers")
        Q = t[(t.n_layers == C.Q_LAYERS) & t.residual].sort_values("n_qubits")
        for ax, sub, x, xl in [(a1, L, "n_layers", "VQC layers"), (a2, Q, "n_qubits", "Qubits")]:
            sd = sub[metric].astype(str).str.split("±").str[1].astype(float)
            ax.errorbar(sub[x], sub[metric + "_mean"], yerr=sd, color=MODEL_COLORS["QVFN"], marker="o",
                        ms=6, capsize=3, lw=2)
            ax.set_xlabel(xl); ax.set_xticks(sub[x])
        a1.set_ylabel(metric.upper() + " (mean ± SD)")
        fig.suptitle(f"QVFN circuit size ({task})", fontsize=10)
        fig.tight_layout()
        U.save_figure(fig, f"Fig_depth_ablation_{task}")
        plt.close(fig)


def fig_training_curves(preds, E):
    import matplotlib.pyplot as plt
    for task in C.TASKS:
        k = [k for k in E["main"] if k.startswith(f"{task}__QVFN__") and k in preds]
        if not k:
            continue
        fig, ax = plt.subplots(figsize=(3.8, 2.8))
        for i, r in enumerate(preds[k[0]]["folds"]):
            h = pd.DataFrame(r.get("history", []))
            if len(h):
                ax.plot(h.epoch, h.train_loss, color=MODEL_COLORS["QVFN"], lw=1, alpha=0.6,
                        label="train" if i == 0 else None)
                ax.plot(h.epoch, h.val_loss, color=MODEL_COLORS["MLP_fusion"], lw=1, alpha=0.8, ls="--",
                        label="validation" if i == 0 else None)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title(f"QVFN training ({task}, all folds)")
        ax.legend(frameon=False)
        U.save_figure(fig, f"Fig_training_curves_{task}")
        plt.close(fig)


def fig_circuit():
    import matplotlib.pyplot as plt
    import pennylane as qml
    from .classification import circuit_specs
    _, circ, (x, w) = circuit_specs(C.N_QUBITS, min(C.Q_LAYERS, 2))
    try:
        fig, ax = qml.draw_mpl(circ, decimals=None, style="black_white")(x, w)
        U.save_figure(fig, "Fig_QVFN_circuit")
        plt.close(fig)
    except Exception as e:
        log.warning(f"circuit drawing failed: {e}")
    (C.PATHS["res"] / "QVFN_circuit.txt").write_text(qml.draw(circ)(x, w))


def excel_workbook():
    try:
        with pd.ExcelWriter(C.PATHS["tab"] / "All_tables.xlsx") as xw:
            for f in sorted(C.PATHS["tab"].glob("Table_*.csv")):
                t = pd.read_csv(f)
                t = t[[c for c in t.columns if not c.endswith("_mean")]]
                t.to_excel(xw, sheet_name=f.stem.replace("Table_", "")[:31], index=False)
    except Exception as e:
        log.warning(f"excel export skipped: {e}")


def run():
    U.mount_drive()
    _style()
    df, preds = load_runs()
    if not len(df):
        raise RuntimeError("no stage-4 runs found")
    E = U.load_json(C.PATHS["cls"] / "experiments.json")
    U.save_csv(df, C.PATHS["res"] / "all_fold_metrics.csv")
    for fn in [lambda: main_tables(df, preds, E), lambda: stats_tables(df, preds, E),
               lambda: ablation_tables(df, E), lambda: complexity_table(df, E),
               lambda: per_class_table(preds, E), lambda: fig_confusion(preds, E),
               lambda: fig_roc_qvfn(preds, E), lambda: fig_roc_compare(preds, E),
               lambda: fig_calibration_pr(preds, E), fig_ablation_bars, fig_depth,
               lambda: fig_training_curves(preds, E), fig_circuit, excel_workbook]:
        try:
            fn()
        except Exception as e:
            import traceback
            log.warning(f"evaluation step failed: {e}\n{traceback.format_exc()}")
    U.mark_stage_done(STAGE)
    log.info(f"results in {C.PATHS['res']}")
