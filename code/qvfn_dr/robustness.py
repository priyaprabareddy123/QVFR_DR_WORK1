"""
STAGE 6 - Repeated runs with different random seeds (stability of the results).

For every seed in C.REPEAT_SEEDS the WHOLE learning pipeline is repeated:
  new patient-level fold split -> encoder fine-tuning per fold -> feature
  selection -> every classifier in C.REPEAT_EXPERIMENTS.
Preprocessing and segmentation do not depend on the seed and are reused.
Seed 42 is the original run (read from the main folders, never recomputed).

Each seed has its own folder, so everything resumes after a disconnect:
  06_repeats/seed{s}/folds/        cohort.csv, folds.json
  06_repeats/seed{s}/03_features/  encoders, embeddings, selected features
  06_repeats/seed{s}/04_classification/runs/...  one JSON per (model, fold)

summarise() writes (06_repeats/summary/)
  Table_repeats_<task>.csv          mean ± SD across seeds of the 5-fold means
  Table_repeats_per_seed_<task>.csv the 5-fold mean of every seed
  Table_repeats_stats_<task>.csv    QVFN vs each model over all seeds x folds:
                                    corrected resampled t-test (Nadeau & Bengio),
                                    Wilcoxon signed-rank, win rate, Holm correction
  Table_repeats_rank_<task>.csv     mean rank of every model across seeds
  Fig_repeats_<task>.png/pdf        per-seed points + mean for the key metrics
"""
import contextlib
import copy

import numpy as np
import pandas as pd

from . import config as C
from . import utils as U

STAGE = "06_repeats"
log = U.get_logger()
KEY_METRICS = {"DR": ["accuracy", "f1", "auc", "qwk", "kappa", "referable_sensitivity", "referable_auc"],
               "DME": ["accuracy", "f1", "auc", "kappa", "mcc", "sensitivity_pos", "specificity_pos"]}


def seed_root(seed):
    return C.REPEAT_ROOT / f"seed{seed}"


@contextlib.contextmanager
def use_seed(seed):
    """Temporarily point every output folder (and C.SEED) at one repeat."""
    saved_paths, saved_seed = copy.copy(C.PATHS), C.SEED
    if seed != 42:
        r = seed_root(seed)
        C.PATHS.update({"folds": r / "folds", "feat": r / "03_features", "cls": r / "04_classification",
                        "res": r / "05_results", "fig": r / "05_results" / "figures",
                        "tab": r / "05_results" / "tables", "state": r / "state"})
        C.SEED = seed
    C.ensure_dirs()
    try:
        yield
    finally:
        C.PATHS.clear(); C.PATHS.update(saved_paths)
        C.SEED = saved_seed


def run_seed(seed, experiments=None):
    from . import classification, features, preprocessing
    experiments = experiments or C.REPEAT_EXPERIMENTS
    if seed == 42:
        log.info("seed 42 is the original run - nothing to do")
        return
    with use_seed(seed):
        if not U.stage_done("folds"):
            import pandas as pd
            man = pd.read_csv(C.PATHS["pre"] / "manifest.csv", dtype={"patient_id": str})
            preprocessing.build_cohort_and_folds(man)
            U.mark_stage_done("folds", {"seed": seed})
        if not U.stage_done("03_features"):
            with U.timer(STAGE, f"seed{seed}_encoders"):
                features.run_encoders()
            with U.timer(STAGE, f"seed{seed}_feature_selection"):
                features.run_feature_selection()
            U.mark_stage_done("03_features", {"seed": seed})
        done = U.load_json(C.PATHS["state"] / "experiments_done.json", [])
        E = classification.experiments()
        seen = set()
        for name in ["main", "fs_ablation", "modality_ablation", "depth_ablation"]:
            if name not in experiments:
                continue
            specs = [s for s in E[name] if classification.run_key(s) not in seen]
            seen |= {classification.run_key(s) for s in specs}
            if name in done:
                continue
            log.info(f"[seed {seed}] {name}: {len(specs)} configurations x {C.N_FOLDS} folds")
            for spec in specs:
                for k in range(C.N_FOLDS):
                    classification.execute(spec, k)
            done.append(name)
            U.save_json(done, C.PATHS["state"] / "experiments_done.json")
        log.info(f"[seed {seed}] complete")


def run(seeds=None, experiments=None):
    U.mount_drive()
    for s in seeds or C.REPEAT_SEEDS:
        run_seed(s, experiments)
    summarise(seeds)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def load_seed_runs(seed, keys=None):
    rows = []
    with use_seed(seed):
        for d in sorted((C.PATHS["cls"] / "runs").glob("*")):
            if keys is not None and d.name not in keys:
                continue
            for f in sorted(d.glob("fold*.json")):
                r = U.load_json(f)
                rows.append({"seed": seed, "key": d.name, **r["spec"], "fold": r["fold"],
                             "n_test": len(r["y_true"]), **r["metrics"]})
    return pd.DataFrame(rows)


def corrected_ttest(d, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold CV."""
    from scipy import stats
    d = np.asarray(d, float)
    J = len(d)
    if J < 2 or np.allclose(d.var(ddof=1), 0):
        return np.nan, np.nan
    v = d.var(ddof=1) * (1 / J + n_test / n_train)
    t = d.mean() / np.sqrt(v)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.maximum.accumulate([(m - i) * p[ok][j] for i, j in enumerate(idx)])
    tmp = np.empty(m); tmp[idx] = np.minimum(adj, 1)
    out[ok] = tmp
    return out


def summarise(seeds=None, experiment="main", fs=C.FS_DEFAULT, extra_fs=("lasso",)):
    from scipy import stats
    from .classification import experiments, run_key
    seeds = seeds or C.REPEAT_SEEDS
    out = C.REPEAT_ROOT / "summary"
    E = experiments()
    keys = {run_key(s) for s in E[experiment]}
    keys |= {run_key(s) for s in E["fs_ablation"] if s["fs"] in extra_fs and s["model"] in ("QVFN", "MLP_fusion")}
    df = pd.concat([load_seed_runs(s, keys) for s in seeds], ignore_index=True)
    if df.empty:
        log.warning("no repeated runs found yet")
        return {}
    df["label"] = df.model.where(df.fs == fs, df.model + " (" + df.fs + ")")
    complete = df.groupby(["seed", "label", "task"]).fold.nunique().reset_index()
    complete = complete[complete.fold == C.N_FOLDS]
    df = df.merge(complete[["seed", "label", "task"]], on=["seed", "label", "task"])
    U.save_csv(df, out / "all_repeat_fold_metrics.csv")
    res = {}
    for task, g in df.groupby("task"):
        mets = [m for m in KEY_METRICS[task] if m in g]
        per_seed = g.groupby(["label", "seed"])[mets].mean().reset_index()
        U.save_csv(per_seed, out / f"Table_repeats_per_seed_{task}.csv")
        rows = []
        for lab, h in per_seed.groupby("label", sort=False):
            r = {"model": lab, "n_seeds": h.seed.nunique()}
            for m in mets:
                r[m] = f"{h[m].mean():.3f} ± {h[m].std(ddof=1) if len(h) > 1 else 0:.3f}"
                r[m + "_mean"] = h[m].mean()
                r[m + "_range"] = f"{h[m].min():.3f}–{h[m].max():.3f}"
            rows.append(r)
        tab = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
        U.save_csv(tab, out / f"Table_repeats_{task}.csv")
        # ranks per seed (F1, AUC, QWK/kappa)
        rk = []
        for m in ["f1", "auc", "qwk" if task == "DR" else "kappa"]:
            piv = per_seed.pivot(index="seed", columns="label", values=m)
            rk.append(piv.rank(axis=1, ascending=False).mean().rename(f"mean_rank_{m}"))
        rank = pd.concat(rk, axis=1).reset_index().rename(columns={"label": "model"})
        U.save_csv(rank.sort_values(rank.columns[1]), out / f"Table_repeats_rank_{task}.csv")
        # paired tests over seeds x folds (same split for both models)
        q = g[g.label == "QVFN"].set_index(["seed", "fold"])
        n_tot = q.n_test.groupby(level=0).sum().mean()
        n_test = n_tot / C.N_FOLDS
        n_train = n_tot - n_test
        srows = []
        for lab in tab.model:
            if lab == "QVFN":
                continue
            o = g[g.label == lab].set_index(["seed", "fold"])
            idx = q.index.intersection(o.index)
            for m in ["f1", "auc", "qwk" if task == "DR" else "kappa", "accuracy"]:
                d = (q.loc[idx, m] - o.loc[idx, m]).values
                t, p = corrected_ttest(d, n_train, n_test)
                try:
                    pw = stats.wilcoxon(d, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
                except ValueError:
                    pw = np.nan
                srows.append({"comparator": lab, "metric": m, "n_pairs": len(d),
                              "mean_diff_QVFN_minus_model": d.mean(), "sd_diff": d.std(ddof=1),
                              "QVFN_win_rate": float((d > 0).mean()), "t_corrected": t,
                              "p_corrected_t": p, "p_wilcoxon": pw})
        st = pd.DataFrame(srows)
        if not st.empty:
            for m in st.metric.unique():
                sel = st.metric == m
                st.loc[sel, "p_holm_corrected_t"] = holm(st.loc[sel, "p_corrected_t"].values)
        U.save_csv(st, out / f"Table_repeats_stats_{task}.csv")
        _figure(per_seed, task, out)
        res[task] = {"table": tab, "stats": st, "rank": rank}
        log.info(f"{task}: repeated-run summary over {df.seed.nunique()} seeds written")
    _excel(out)
    return res


def _figure(per_seed, task, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .evaluation import MODEL_COLORS, MODEL_LABEL, _style
    _style()
    mets = ["f1", "auc", "qwk"] if task == "DR" else ["f1", "auc", "kappa"]
    names = {"f1": "Macro-F1", "auc": "AUC", "qwk": "Quadratic weighted kappa", "kappa": "Cohen's kappa"}
    order = per_seed.groupby("label").f1.mean().sort_values().index.tolist()
    fig, axes = plt.subplots(1, len(mets), figsize=(4.2 * len(mets), 0.38 * len(order) + 1.4), sharey=True)
    for ax, m in zip(axes, mets):
        for i, lab in enumerate(order):
            v = per_seed[per_seed.label == lab][m].values
            base = lab.split(" (")[0]
            col = MODEL_COLORS.get(base, "#777777")
            ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)),
                       s=14, color=col, alpha=0.55, linewidths=0)
            ax.errorbar(v.mean(), i, xerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", color=col,
                        ms=6, capsize=3, lw=1.4)
        ax.set_xlabel(names[m])
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([MODEL_LABEL.get(l, l) if "(" not in l else
                             MODEL_LABEL.get(l.split(" (")[0], l).replace(" (proposed)", "") + ", "
                             + l.split(" (")[1].rstrip(")").upper() + " selection" for l in order])
    fig.suptitle(f"{task}: 5-fold means for each seed (dots) and mean ± SD across seeds", fontsize=10)
    fig.tight_layout()
    for ext in C.FIG_FORMATS:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"Fig_repeats_{task}.{ext}", dpi=C.FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _excel(out):
    try:
        with pd.ExcelWriter(out / "Repeats_tables.xlsx") as w:
            for f in sorted(out.glob("Table_*.csv")):
                pd.read_csv(f).to_excel(w, sheet_name=f.stem.replace("Table_", "")[:31], index=False)
    except Exception as e:                      # openpyxl missing etc.
        log.warning(f"Excel export skipped: {e}")
