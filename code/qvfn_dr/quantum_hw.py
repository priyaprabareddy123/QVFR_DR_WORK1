"""
STAGES 7 and 8 - Noise robustness and execution on IBM Quantum hardware.

Both stages use the QVFN models that were ALREADY TRAINED in stage 4 (main
configuration, one model per outer fold). Nothing is retrained: the trained
quantum weights and every test eye's encoded input are sent through a noisy
simulator (stage 7) or a real IBM quantum computer (stage 8), the measured
<Z_i> values are passed through the trained classical head, and the resulting
predictions are compared with the exact (noise-free) predictions.

The circuit is rebuilt in Qiskit gate by gate:
  PennyLane RY(x_i)               -> qiskit ry(x_i)
  PennyLane Rot(phi, theta, omega) -> rz(phi), ry(theta), rz(omega)
  PennyLane CNOT ring             -> cx(i, i+1 mod n)
and checked against the PennyLane model (max |difference| of <Z> < 1e-5).

Stage 7 outputs (07_noise/)
  Table_noise_<task>.csv        metrics vs gate error, readout error, shots,
                                an IBM-like error profile and fake IBM backends
  Table_transpiled_circuit.csv  depth / CNOT count after mapping to real devices
  Fig_noise_<task>.png/pdf
Stage 8 outputs (08_ibm_hardware/)
  jobs.json                     IBM job ids (so results can be collected later)
  expvals_<task>_<backend>.npz  measured <Z_i> per eye
  Table_hardware_<task>.csv     hardware vs exact-simulation metrics + agreement
"""
import time

import numpy as np
import pandas as pd

from . import config as C
from . import utils as U
from .metrics import compute_metrics

log = U.get_logger()


# ---------------------------------------------------------------------------
# trained models
# ---------------------------------------------------------------------------
def main_key(task):
    from .classification import run_key, run_spec
    return run_key(run_spec("QVFN", task))


def load_trained(task, fold):
    """Trained QVFN of one outer fold + its test inputs."""
    import torch
    from .classification import build_fusion_net, run_spec
    from .features import build_quantum_inputs
    spec = run_spec("QVFN", task)
    key = main_key(task)
    rec = U.load_json(C.PATHS["cls"] / "runs" / key / f"fold{fold}.json")
    if rec is None:
        raise FileNotFoundError(f"run stage 4 first: {key} fold{fold} missing")
    data = build_quantum_inputs(fold, task, spec["fs"], C.MODALITY_SETS[spec["mods"]], spec["n_qubits"])
    net = build_fusion_net("QVFN", data["Xq_test"].shape[1], C.TASKS[task]["n_classes"],
                           spec["n_qubits"], spec["n_layers"], spec["residual"])
    net.load_state_dict(torch.load(C.PATHS["cls"] / "ckpt" / key / f"fold{fold}" / "best.pt",
                                   map_location="cpu", weights_only=False))
    net.eval()
    W = net.fuse.weights.detach().cpu().numpy().astype(np.float64)
    with torch.no_grad():
        q_exact = net.fuse(torch.tensor(data["Xq_test"])).float().numpy()
    m = {"task": task, "fold": fold, "net": net, "W": W, "X": data["Xq_test"].astype(np.float64),
         "y": np.asarray(data["y_test"]).astype(int), "T": float(rec.get("temperature", 1.0)),
         "prob_ref": np.asarray(rec["prob"]), "eyes": rec["eyes"], "q_exact": q_exact,
         "n_qubits": spec["n_qubits"], "n_layers": spec["n_layers"]}
    m["prob_exact"] = probs_from_q(m, q_exact)
    dev = float(np.abs(m["prob_exact"] - m["prob_ref"]).max())
    if dev > 1e-3:
        log.warning(f"{task} fold{fold}: rebuilt model differs from stage-4 predictions (max {dev:.2e}). "
                    "Were stage 3/4 outputs changed after the run?")
    return m


def load_all(task, folds=None, per_fold=None):
    ms = [load_trained(task, k) for k in (folds if folds is not None else range(C.N_FOLDS))]
    return [subset(m, per_fold) for m in ms] if per_fold else ms


def subset(m, n, seed=C.SEED):
    """Class-stratified subset of n test eyes of one fold (all eyes if n >= fold size)."""
    if n is None or n >= len(m["y"]):
        return m
    rng = np.random.default_rng(seed + m["fold"])
    y = m["y"]
    take = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        k = max(1, int(round(n * len(idx) / len(y))))
        take += list(rng.choice(idx, min(k, len(idx)), replace=False))
    idx = np.sort(np.array(take[:max(n, len(np.unique(y)))]))
    out = dict(m)
    for k in ("X", "y", "q_exact", "prob_exact", "prob_ref"):
        out[k] = m[k][idx]
    out["eyes"] = [m["eyes"][i] for i in idx]
    return out


def probs_from_q(m, q):
    """Pass measured <Z> values through the trained classical part of the QVFN."""
    import torch
    net = m["net"]
    with torch.no_grad():
        z = torch.tensor(np.asarray(q), dtype=torch.float32)
        if net.residual:
            z = torch.cat([z, net.res(torch.tensor(m["X"], dtype=torch.float32))], 1)
        return (net.head(z) / m["T"]).softmax(1).numpy()


# ---------------------------------------------------------------------------
# Qiskit circuit
# ---------------------------------------------------------------------------
def qiskit_circuit(n_qubits, n_layers, measure=True):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    x = ParameterVector("x", n_qubits)
    w = ParameterVector("w", n_layers * n_qubits * 3)
    qc = QuantumCircuit(n_qubits, name="QVFN")
    for l in range(n_layers):
        for i in range(n_qubits):
            qc.ry(x[i], i)
        for i in range(n_qubits):
            j = (l * n_qubits + i) * 3
            qc.rz(w[j], i); qc.ry(w[j + 1], i); qc.rz(w[j + 2], i)
        if n_qubits > 1:
            for i in range(n_qubits):
                qc.cx(i, (i + 1) % n_qubits)
    if measure:
        qc.measure_all()
    return qc, x, w


def param_matrix(circ, x, w, X, W):
    """(N, n_params) values in the order of circ.parameters (works after transpiling)."""
    vals = {}
    for i, p in enumerate(x):
        vals[p.name] = X[:, i]
    flat = W.reshape(-1)
    for i, p in enumerate(w):
        vals[p.name] = np.full(len(X), flat[i])
    return np.stack([vals[p.name] for p in circ.parameters], 1)


def z_from_probs(probs, n_qubits):
    """<Z_i> from a (N, 2^n) probability array (qiskit little-endian order)."""
    b = np.arange(2 ** n_qubits)
    signs = np.stack([1 - 2 * ((b >> i) & 1) for i in range(n_qubits)], 1)
    return probs @ signs


def z_from_bitarray(ba, n_qubits):
    bits = ba.to_bool_array(order="little")            # (N, shots, n_bits)
    return 1 - 2 * bits[..., :n_qubits].mean(-2)


def check_equivalence(m, n_eyes=5):
    """Max |<Z>_qiskit - <Z>_pennylane| over a few eyes (exact simulation)."""
    from qiskit.quantum_info import Statevector
    qc, x, w = qiskit_circuit(m["n_qubits"], m["n_layers"], measure=False)
    P = param_matrix(qc, x, w, m["X"][:n_eyes], m["W"])
    zs = []
    for row in P:
        sv = Statevector(qc.assign_parameters(row))
        zs.append(z_from_probs(sv.probabilities()[None], m["n_qubits"])[0])
    return float(np.abs(np.array(zs) - m["q_exact"][:n_eyes]).max())


# ---------------------------------------------------------------------------
# Stage 7 - noise study
# ---------------------------------------------------------------------------
def _noisy_probs_dm(qc_nom, P, p1, p2):
    """Exact (infinite-shot) output distribution under depolarising gate noise."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm = NoiseModel()
    if p1 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["ry"])   # rz is virtual on IBM
    if p2 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    qc = qc_nom.copy()
    qc.save_probabilities()
    sim = AerSimulator(method="density_matrix" if (p1 or p2) else "statevector",
                       noise_model=nm if (p1 or p2) else None)
    binds = [{p: P[:, j].tolist() for j, p in enumerate(qc.parameters)}]
    res = sim.run([qc], parameter_binds=binds).result()
    return np.array([res.data(i)["probabilities"] for i in range(len(P))])


def _apply_readout_and_shots(z, readout, shots, rng):
    z = (1 - 2 * readout) * z                         # symmetric readout flip
    if shots:
        k = rng.binomial(shots, np.clip((1 + z) / 2, 0, 1))
        z = 2 * k / shots - 1
    return z


def _evaluate(models, qs, task):
    y = np.concatenate([m["y"] for m in models])
    prob = np.concatenate([probs_from_q(m, q) for m, q in zip(models, qs)])
    ref = np.concatenate([m["prob_exact"] for m in models])
    met = compute_metrics(y, prob, task)
    keep = ["accuracy", "f1", "auc", "qwk" if task == "DR" else "kappa"]
    if task == "DR":
        keep.append("referable_sensitivity")
    else:
        keep += ["sensitivity_pos", "specificity_pos"]
    out = {k: met[k] for k in keep}
    out["agreement_with_exact"] = float((prob.argmax(1) == ref.argmax(1)).mean())
    out["mean_abs_dprob"] = float(np.abs(prob - ref).sum(1).mean() / 2)
    out["mean_abs_dZ"] = float(np.mean([np.abs(q - m["q_exact"]).mean() for m, q in zip(models, qs)]))
    return out


def fake_backend(name):
    import qiskit_ibm_runtime.fake_provider as fp
    return getattr(fp, name)()


def transpile_for(backend, n_qubits, n_layers, seed=C.SEED):
    from qiskit.transpiler import generate_preset_pass_manager
    qc, x, w = qiskit_circuit(n_qubits, n_layers, measure=True)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=seed)
    isa = pm.run(qc)
    ops = dict(isa.count_ops())
    two_q = sum(v for k, v in ops.items() if k in ("cx", "ecr", "cz", "rzz", "swap"))
    info = {"backend": getattr(backend, "name", str(backend)), "depth": isa.depth(),
            "two_qubit_gates": two_q, "ops": str(ops),
            "physical_qubits": str(list(isa.layout.final_index_layout())) if isa.layout else ""}
    return isa, x, w, info


def run_noise_study(tasks=None, fake=None):
    U.mount_drive()
    out = C.NOISE_ROOT
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    tinfo = []
    for task in tasks or list(C.TASKS):
        f_tab = out / f"Table_noise_{task}.csv"
        done = pd.read_csv(f_tab) if f_tab.exists() else pd.DataFrame()
        have = set(done.setting) if len(done) else set()
        models = load_all(task)
        err = max(check_equivalence(m) for m in models)
        log.info(f"{task}: Qiskit vs PennyLane max |dZ| = {err:.2e}")
        if err > 1e-4:
            raise RuntimeError("Qiskit circuit does not reproduce the trained PennyLane circuit")
        nq, L = models[0]["n_qubits"], models[0]["n_layers"]
        qc, x, w = qiskit_circuit(nq, L, measure=False)
        Ps = [param_matrix(qc, x, w, m["X"], m["W"]) for m in models]
        rows = done.to_dict("records") if len(done) else []

        def add(setting, group, qs_list, **kw):
            r = {"setting": setting, "group": group, **kw}
            ev = [_evaluate(models, qs, task) for qs in qs_list]
            for k in ev[0]:
                vals = [e[k] for e in ev]
                r[k] = float(np.mean(vals))
                if len(ev) > 1:
                    r[k + "_sd"] = float(np.std(vals, ddof=1))
            rows.append(r)
            pd.DataFrame(rows).to_csv(f_tab, index=False)
            log.info(f"{task} | {setting}: acc {r['accuracy']:.3f} f1 {r['f1']:.3f} "
                     f"agree {r['agreement_with_exact']:.3f}")

        dm_cache = {}

        def zs(p1, p2):
            if (p1, p2) not in dm_cache:
                dm_cache[(p1, p2)] = [z_from_probs(_noisy_probs_dm(qc, P, p1, p2), nq) for P in Ps]
            return dm_cache[(p1, p2)]

        # 1) gate (depolarising) noise, exact expectation values
        for p1 in C.NOISE_P1:
            s = f"gate p1={p1:g}, p2={p1 * C.NOISE_P2_FACTOR:g}"
            if s not in have:
                add(s, "gate_noise", [zs(p1, p1 * C.NOISE_P2_FACTOR)], p1=p1, p2=p1 * C.NOISE_P2_FACTOR,
                    readout=0, shots=np.nan)
        # 2) readout error only
        for ro in C.NOISE_READOUT:
            s = f"readout={ro:g}"
            if s not in have:
                add(s, "readout", [[_apply_readout_and_shots(z, ro, None, rng) for z in zs(0, 0)]],
                    p1=0, p2=0, readout=ro, shots=np.nan)
        # 3) shot noise only
        for sh in C.NOISE_SHOTS:
            if sh is None:
                continue
            s = f"shots={sh}"
            if s not in have:
                add(s, "shots", [[_apply_readout_and_shots(z, 0, sh, rng) for z in zs(0, 0)]
                                 for _ in range(C.NOISE_REPEATS)], p1=0, p2=0, readout=0, shots=sh)
        # 4) IBM-like combined profile
        pr = C.IBM_LIKE
        for sh in (1024, 4096):
            s = f"IBM-like p1={pr['p1']:g}, p2={pr['p2']:g}, readout={pr['readout']:g}, shots={sh}"
            if s not in have:
                add(s, "ibm_like", [[_apply_readout_and_shots(z, pr["readout"], sh, rng)
                                     for z in zs(pr["p1"], pr["p2"])] for _ in range(C.NOISE_REPEATS)],
                    p1=pr["p1"], p2=pr["p2"], readout=pr["readout"], shots=sh)
        # 5) fake IBM backends: real coupling map, routing (SWAPs) and calibrated noise.
        #    Slow to simulate, so a class-stratified subset of test eyes is used.
        sub = [subset(m, C.FAKE_EYES_PER_FOLD) for m in models]
        n_sub = sum(len(m["y"]) for m in sub)
        s0 = f"Exact simulation, fake-backend subset ({n_sub} eyes)"
        if s0 not in have and (fake if fake is not None else C.FAKE_BACKENDS):
            r = {"setting": s0, "group": "fake_backend", **_evaluate(sub, [m["q_exact"] for m in sub], task)}
            rows.append(r); pd.DataFrame(rows).to_csv(f_tab, index=False)
        for name in (fake if fake is not None else C.FAKE_BACKENDS):
            s = f"{name} (transpiled, calibrated noise model), shots=1024, {n_sub} eyes"
            try:
                be = fake_backend(name)
            except Exception as e:
                log.warning(f"{name} not available: {e}")
                continue
            isa, xx, ww, info = transpile_for(be, nq, L)
            tinfo.append({"task": task, **info})
            if s in have:
                continue
            from qiskit_aer import AerSimulator
            sim = AerSimulator.from_backend(be, seed_simulator=C.SEED)
            t0 = time.perf_counter()
            qs = []
            for m in sub:
                P = param_matrix(isa, xx, ww, m["X"], m["W"])
                res = sim.run([isa.assign_parameters(p) for p in P], shots=1024).result()
                z = []
                for i in range(len(P)):
                    cnt = res.get_counts(i)
                    tot = sum(cnt.values())
                    zi = np.zeros(nq)
                    for bstr, c in cnt.items():
                        b = bstr.replace(" ", "")[::-1]          # little-endian: b[i] = clbit i
                        zi += c * np.array([1 - 2 * int(b[i]) for i in range(nq)])
                    z.append(zi / tot)
                qs.append(np.array(z))
                log.info(f"{task} {name}: fold {m['fold']} done ({time.perf_counter() - t0:.0f}s)")
            r = {"setting": s, "group": "fake_backend", **_evaluate(sub, qs, task), "shots": 1024,
                 "depth": info["depth"], "two_qubit_gates": info["two_qubit_gates"],
                 "sim_seconds": time.perf_counter() - t0}
            rows.append(r); pd.DataFrame(rows).to_csv(f_tab, index=False)
            log.info(f"{task} | {s}: acc {r['accuracy']:.3f} f1 {r['f1']:.3f} agree {r['agreement_with_exact']:.3f}")
        fig_noise(task)
    if tinfo:
        pd.DataFrame(tinfo).drop_duplicates(["backend"]).to_csv(out / "Table_transpiled_circuit.csv", index=False)
    try:
        with pd.ExcelWriter(out / "Noise_tables.xlsx") as wr:
            for f in sorted(out.glob("Table_*.csv")):
                pd.read_csv(f).to_excel(wr, sheet_name=f.stem[6:37], index=False)
    except Exception as e:
        log.warning(f"Excel export skipped: {e}")


def fig_noise(task):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .evaluation import _style
    _style()
    df = pd.read_csv(C.NOISE_ROOT / f"Table_noise_{task}.csv")
    k = "qwk" if task == "DR" else "kappa"
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    g = df[df.group == "gate_noise"].sort_values("p1")
    xs = g.p1.replace(0, C.NOISE_P1[1] / 3)
    for met, col, lab in [("f1", "#2a78d6", "Macro-F1"), ("auc", "#1baf7a", "AUC"), (k, "#eb6834", k.upper()),
                          ("agreement_with_exact", "#6250d6", "Agreement with exact")]:
        ax[0].plot(xs, g[met], "-o", color=col, ms=4, label=lab)
    ax[0].set_xscale("log"); ax[0].set_xlabel("1-qubit depolarising error p1 (2-qubit = 10 x p1)")
    ax[0].set_ylabel("Score"); ax[0].legend(fontsize=7, frameon=False); ax[0].grid(alpha=0.3)
    ax[0].set_title("Gate noise (exact expectation values; leftmost point = no noise)", fontsize=9)
    s = df[df.group == "shots"].sort_values("shots")
    for met, col, lab in [("f1", "#2a78d6", "Macro-F1"), ("auc", "#1baf7a", "AUC"),
                          ("agreement_with_exact", "#6250d6", "Agreement with exact")]:
        e = s.get(met + "_sd")
        ax[1].errorbar(s.shots, s[met], yerr=e, fmt="-o", color=col, ms=4, capsize=2, label=lab)
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("Shots per circuit")
    ax[1].set_title("Shot noise (mean ± SD over repeats)", fontsize=9); ax[1].grid(alpha=0.3)
    fig.suptitle(f"QVFN robustness to quantum noise - {task}", fontsize=10)
    fig.tight_layout()
    for ext in C.FIG_FORMATS:
        fig.savefig(C.NOISE_ROOT / f"Fig_noise_{task}.{ext}", dpi=C.FIG_DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage 8 - IBM Quantum hardware
# ---------------------------------------------------------------------------
def ibm_service(token, instance=None):
    from qiskit_ibm_runtime import QiskitRuntimeService
    kw = {"channel": "ibm_quantum_platform", "token": token}
    if instance:
        kw["instance"] = instance
    return QiskitRuntimeService(**kw)


def pick_backend(service, name=None, min_qubits=8):
    if name:
        return service.backend(name)
    return service.least_busy(operational=True, simulator=False, min_num_qubits=min_qubits)


def estimate_qpu_seconds(n_circuits, shots, per_shot_us=300, overhead_s=2.0):
    """Rough QPU time: shots x (repetition delay + circuit), plus per-job overhead."""
    return n_circuits * shots * per_shot_us * 1e-6 + overhead_s


def _jobs_file():
    return C.IBM_ROOT / "jobs.json"


def submit(backend, tasks=None, folds=None, shots=None, primitive=None, confirm=False):
    """Send one job per task (one PUB per fold). Job ids are saved to Drive at once,
    so a disconnect never loses a paid job. Already-submitted jobs are not resent."""
    shots = shots or C.IBM_SHOTS
    primitive = primitive or C.IBM_PRIMITIVE
    folds = folds if folds is not None else C.IBM_FOLDS
    C.IBM_ROOT.mkdir(parents=True, exist_ok=True)
    jobs = U.load_json(_jobs_file(), {})
    bname = backend.name
    plan = []
    for task in tasks or list(C.TASKS):
        key = f"{task}|{bname}|{primitive}"
        if key in jobs:
            log.info(f"{key}: already submitted as job {jobs[key]['job_id']}")
            continue
        models = load_all(task, folds, C.IBM_EYES_PER_FOLD)
        isa, x, w, info = transpile_for(backend, models[0]["n_qubits"], models[0]["n_layers"])
        n = sum(len(m["X"]) for m in models)
        plan.append((key, task, models, isa, x, w, info, n))
    if not plan:
        return jobs
    tot = sum(p[-1] for p in plan)
    est = estimate_qpu_seconds(tot, shots, overhead_s=2.0 * len(plan))
    log.info(f"backend {bname}: {tot} circuits x {shots} shots, estimated QPU time ~{est / 60:.1f} min "
             f"(transpiled depth {plan[0][6]['depth']}, {plan[0][6]['two_qubit_gates']} two-qubit gates)")
    if not confirm:
        log.info("Dry run only. Call submit(..., confirm=True) to send the job(s).")
        return {"estimate_seconds": est, "n_circuits": tot, **plan[0][6]}
    from qiskit_ibm_runtime import EstimatorV2, SamplerV2
    for key, task, models, isa, x, w, info, n in plan:
        if primitive == "estimator":
            from qiskit.quantum_info import SparsePauliOp
            nq = models[0]["n_qubits"]
            isa_nom = isa.remove_final_measurements(inplace=False)
            obs = [[SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], num_qubits=nq).apply_layout(isa_nom.layout)
                    for i in range(nq)]]
            pubs = [(isa_nom, obs, param_matrix(isa_nom, x, w, m["X"], m["W"])[:, None, :]) for m in models]
            prim = EstimatorV2(mode=backend)
            prim.options.default_shots = shots
            prim.options.resilience_level = 1          # TREX readout-error mitigation
        else:
            pubs = [(isa, param_matrix(isa, x, w, m["X"], m["W"])) for m in models]
            prim = SamplerV2(mode=backend)
            prim.options.default_shots = shots
            try:
                prim.options.dynamical_decoupling.enable = True
            except Exception:
                pass
        job = prim.run(pubs)
        jid = job.job_id()
        jobs[key] = {"job_id": jid, "task": task, "backend": bname, "primitive": primitive, "shots": shots,
                     "folds": [m["fold"] for m in models], "per_fold": C.IBM_EYES_PER_FOLD, "n_circuits": n, "n_qubits": models[0]["n_qubits"],
                     "submitted": time.strftime("%Y-%m-%d %H:%M:%S"), **info}
        U.save_json(jobs, _jobs_file())
        log.info(f"{key}: submitted job {jid}")
    return jobs


def dry_run_local(fake_name="FakeTorino", task="DR", per_fold=4, shots=1024):
    """Runs the exact hardware code path (transpile + SamplerV2) on a FAKE backend on
    the Colab CPU. Costs no IBM time; checks everything works before a real job."""
    from qiskit_ibm_runtime import SamplerV2
    be = fake_backend(fake_name)
    models = load_all(task, None, per_fold)
    isa, x, w, info = transpile_for(be, models[0]["n_qubits"], models[0]["n_layers"])
    pubs = [(isa, param_matrix(isa, x, w, m["X"], m["W"])) for m in models]
    t0 = time.perf_counter()
    res = SamplerV2(mode=be).run(pubs, shots=shots).result()
    qs = [z_from_bitarray(pr.data.meas, models[0]["n_qubits"]) for pr in res]
    out = {"backend": fake_name, "eyes": sum(len(m["y"]) for m in models), "seconds": time.perf_counter() - t0,
           **info, **_evaluate(models, qs, task)}
    log.info(f"dry run on {fake_name}: {out}")
    return out


def collect(service, wait=False):
    """Fetch finished jobs (safe to call again later; finished results are cached)."""
    jobs = U.load_json(_jobs_file(), {})
    for key, j in jobs.items():
        f = C.IBM_ROOT / f"expvals_{j['task']}_{j['backend']}_{j['primitive']}.npz"
        if f.exists():
            continue
        job = service.job(j["job_id"])
        st = job.status()
        st = getattr(st, "name", st)
        log.info(f"{key}: job {j['job_id']} status {st}")
        if str(st) not in ("DONE", "JobStatus.DONE") and not wait:
            continue
        res = job.result()
        arrs = {}
        for fold, pr in zip(j["folds"], res):
            if j["primitive"] == "estimator":
                z = np.asarray(pr.data.evs).reshape(-1, pr.data.evs.shape[-1])
            else:
                z = z_from_bitarray(pr.data.meas, j["n_qubits"])
            arrs[f"fold{fold}"] = z
        try:
            usage = job.usage()
        except Exception:
            usage = None
        U.save_npz(f, **arrs)
        j["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        j["quantum_seconds"] = usage
        U.save_json(jobs, _jobs_file())
        log.info(f"{key}: results saved ({f.name})")
    return jobs


def evaluate_hardware():
    jobs = U.load_json(_jobs_file(), {})
    rows = {}
    for key, j in jobs.items():
        f = C.IBM_ROOT / f"expvals_{j['task']}_{j['backend']}_{j['primitive']}.npz"
        if not f.exists():
            continue
        d = U.load_npz(f)
        models = load_all(j["task"], j["folds"], j.get("per_fold"))
        qs = [d[f"fold{m['fold']}"] for m in models]
        exact = _evaluate(models, [m["q_exact"] for m in models], j["task"])
        hw = _evaluate(models, qs, j["task"])
        r = rows.setdefault(j["task"], [])
        r.append({"run": "Exact simulation (same eyes)", **exact})
        r.append({"run": f"IBM {j['backend']} ({j['primitive']}, {j['shots']} shots)", **hw,
                  "transpiled_depth": j.get("depth"), "two_qubit_gates": j.get("two_qubit_gates"),
                  "quantum_seconds": j.get("quantum_seconds"), "job_id": j["job_id"]})
        # per-eye export for the supplement
        pe = []
        for m, q in zip(models, qs):
            ph = probs_from_q(m, q)
            for i, e in enumerate(m["eyes"]):
                pe.append({"eye_id": e, "fold": m["fold"], "y": int(m["y"][i]),
                           "pred_exact": int(m["prob_exact"][i].argmax()), "pred_hw": int(ph[i].argmax()),
                           **{f"z{k}_exact": float(m["q_exact"][i, k]) for k in range(q.shape[1])},
                           **{f"z{k}_hw": float(q[i, k]) for k in range(q.shape[1])}})
        U.save_csv(pd.DataFrame(pe), C.IBM_ROOT / f"per_eye_{j['task']}_{j['backend']}_{j['primitive']}.csv")
    for task, r in rows.items():
        U.save_csv(pd.DataFrame(r).drop_duplicates("run"), C.IBM_ROOT / f"Table_hardware_{task}.csv")
    return {t: pd.DataFrame(r).drop_duplicates("run") for t, r in rows.items()}
