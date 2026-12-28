"""
Shared helpers: Drive mounting, seeding, atomic (crash-safe) saving,
stage/item progress markers and runtime logging.

Resume design
-------------
* Every unit of work (an image, a fold, a model run) writes its output with an
  atomic "write to .tmp then rename" so a disconnect never leaves a half file.
* A unit is skipped on rerun when its output file already exists.
* A finished stage writes logs/state/<stage>.done; rerunning a notebook then
  skips the whole stage in seconds.
* Neural-network training writes a checkpoint after EVERY epoch
  (model + optimiser + scheduler + RNG state + early-stopping state) and
  resumes from the last epoch automatically.
"""
import json
import logging
import os
import random
import sys
import time
import platform
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import config as C


# ---------------------------------------------------------------------------
# Colab / Drive
# ---------------------------------------------------------------------------
def in_colab():
    return "google.colab" in sys.modules


def mount_drive():
    """Mount Google Drive on Colab (no-op elsewhere)."""
    if in_colab():
        from google.colab import drive
        if not os.path.ismount("/content/drive"):
            drive.mount("/content/drive")
    C.ensure_dirs()
    return C.PROJECT_ROOT


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def seed_everything(seed=C.SEED, deterministic=True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def save_environment():
    """Record library versions + hardware (report this in the paper)."""
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ["numpy", "torch", "torchvision", "timm", "pennylane", "sklearn",
                "skimage", "cv2", "xgboost", "pandas", "scipy"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.cuda.is_available()
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    info["cpu_count"] = os.cpu_count()
    save_json(info, C.PATHS["logs"] / "environment.json")
    return info


# ---------------------------------------------------------------------------
# Atomic save / load
# ---------------------------------------------------------------------------
def _tmp(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + ".tmp")


def save_json(obj, path):
    tmp = _tmp(path)
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def save_npz(path, **arrays):
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def load_npz(path):
    with np.load(path, allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def save_csv(df, path, **kw):
    tmp = _tmp(path)
    df.to_csv(tmp, index=kw.pop("index", False), **kw)
    os.replace(tmp, path)


def save_image(path, img):
    """Atomic cv2.imwrite (PNG, lossless)."""
    import cv2
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(tmp), img)
    if not ok:
        raise IOError(f"could not write {path}")
    os.replace(tmp, path)


def torch_save(obj, path):
    import torch
    tmp = _tmp(path)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_figure(fig, name, subdir=None, formats=C.FIG_FORMATS, dpi=C.FIG_DPI):
    out = C.PATHS["fig"] / subdir if subdir else C.PATHS["fig"]
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        p = out / f"{name}.{ext}"
        tmp = out / f"{name}.tmp.{ext}"
        kw = {"dpi": dpi, "bbox_inches": "tight"}
        if ext in ("tif", "tiff"):
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(tmp, **kw)
        os.replace(tmp, p)
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Stage markers
# ---------------------------------------------------------------------------
def stage_done(stage):
    return (C.PATHS["state"] / f"{stage}.done").exists()


def mark_stage_done(stage, info=None):
    save_json({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), **(info or {})},
              C.PATHS["state"] / f"{stage}.done")


def reset_stage(stage):
    """Force a stage to run again next time (outputs are kept unless deleted)."""
    p = C.PATHS["state"] / f"{stage}.done"
    if p.exists():
        p.unlink()


# ---------------------------------------------------------------------------
# Logging + runtime
# ---------------------------------------------------------------------------
_LOGGERS = {}


def get_logger(name="qvfn"):
    if name in _LOGGERS:
        return _LOGGERS[name]
    C.PATHS["logs"].mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(C.PATHS["logs"] / "pipeline.log")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    lg.addHandler(fh)
    lg.addHandler(sh)
    _LOGGERS[name] = lg
    return lg


def log_runtime(stage, item, seconds, **extra):
    """Append one row to logs/runtime.csv (used for the complexity table)."""
    p = C.PATHS["logs"] / "runtime.csv"
    header = not p.exists()
    extra_s = json.dumps(extra, default=_json_default).replace('"', "'")
    with open(p, "a") as f:
        if header:
            f.write("time,stage,item,seconds,extra\n")
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")},{stage},{item},'
                f'{round(float(seconds), 3)},"{extra_s}"\n')


@contextmanager
def timer(stage, item, **extra):
    t0 = time.perf_counter()
    yield
    log_runtime(stage, item, time.perf_counter() - t0, **extra)


def progress(iterable, total=None, desc=""):
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, total=total, desc=desc)
    except ImportError:
        return iterable
