"""
STAGE 2 - Segmentation and quantitative retinal biomarkers.

Unsupervised (no ground-truth masks needed, so it runs on every image):

Fundus  - retinal vessels (multi-scale black-top-hat + Frangi, Otsu in FOV)
        - optic disc (brightest smoothed region) and fovea (darkest region
          2-3 disc diameters from the disc)
        - bright lesions / hard exudates (background-normalised green channel)
        - red lesions: microaneurysms + haemorrhages (dark blobs off-vessel)
OCT     - retina band between ILM and RPE (column-wise boundary tracing)
        - intraretinal fluid / cysts (hypo-reflective regions inside the band)
        - hyper-reflective foci

Each image gives a mask PNG and a biomarker vector (vessel density, fractal
dimension, exudate area near the macula, red-lesion count, central retinal
thickness, fluid fraction, ...). Eye-level biomarkers (mean over images) form
the third, quantitative "bio" modality of the fusion model; they stand in for
clinical variables, which the public dataset does not provide.

Outputs (Drive: 02_segmentation/)
  masks/fundus/<name>.png   label map 0=bg 1=vessel 2=exudate 3=red lesion 4=optic disc
  masks/oct/<name>.png      label map 0=bg 1=retina band 2=fluid 3=HRF
  per_image/<name>.json     biomarkers of one image (resume marker)
  biomarkers_image.csv      all images
  biomarkers_eye.csv        eye-level means (used in stage 3)
"""
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import filters, morphology, measure

from . import config as C
from . import utils as U

warnings.filterwarnings("ignore", category=FutureWarning, module="skimage")
warnings.filterwarnings("ignore", message=".*min_size.*")
STAGE = "02_segmentation"
log = U.get_logger()

FUNDUS_BIO = ["vessel_density", "vessel_length", "vessel_width", "vessel_branch_pts",
              "vessel_fractal_dim", "exudate_area", "exudate_count", "exudate_macula_area",
              "redlesion_count", "redlesion_area", "macula_intensity", "od_fovea_dist"]
OCT_BIO = ["oct_thick_mean", "oct_thick_std", "oct_thick_central", "oct_thick_max",
           "oct_ilm_roughness", "oct_fluid_frac", "oct_fluid_count", "oct_hrf_count",
           "oct_band_int_mean", "oct_band_int_std"]


# ---------------------------------------------------------------------------
# Fundus
# ---------------------------------------------------------------------------
def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def fractal_dimension(mask):
    """Box-counting (Minkowski-Bouligand) dimension of a binary pattern."""
    m = mask > 0
    if m.sum() < 10:
        return 0.0
    n = 2 ** int(np.floor(np.log2(min(m.shape))))
    m = m[:n, :n]
    sizes = 2 ** np.arange(int(np.log2(n)) - 1, 1, -1)
    counts = []
    for s in sizes:
        r = np.add.reduceat(np.add.reduceat(m, np.arange(0, n, s), 0), np.arange(0, n, s), 1)
        counts.append(max(int((r > 0).sum()), 1))
    return float(-np.polyfit(np.log(sizes), np.log(counts), 1)[0])


def segment_vessels(green, fovb):
    g = green.astype(np.float32)
    bth = np.zeros_like(g)
    for r in (3, 5, 7):                                   # multi-scale black top-hat
        bth = np.maximum(bth, cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, _disk(r)).astype(np.float32))
    fr = filters.frangi(g / 255.0, sigmas=(1, 2, 3), black_ridges=True)
    resp = bth / (bth[fovb].max() + 1e-6) + fr / (fr[fovb].max() + 1e-6)
    resp[~fovb] = 0
    t = filters.threshold_otsu(resp[fovb])
    v = (resp > t) & fovb
    v = morphology.remove_small_objects(v, 60)
    return v


def locate_od_fovea(img, fovb):
    size = img.shape[0]
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    inner = cv2.erode(fovb.astype(np.uint8), _disk(int(0.06 * size))) > 0
    sm = cv2.GaussianBlur(lum, (0, 0), size / 40)
    sm[~inner] = sm[inner].min() if inner.any() else 0
    od = np.unravel_index(np.argmax(sm), sm.shape)
    r_od = int(0.075 * size)
    # fovea: darkest spot 2-3.2 disc diameters from the disc, near the horizontal mid-line
    yy, xx = np.mgrid[:size, :size]
    d = np.hypot(yy - od[0], xx - od[1])
    reg = inner & (d > 2 * 2 * r_od * 0.9) & (d < 2 * 2 * r_od * 1.6) & (np.abs(yy - od[0]) < 0.2 * size)
    g = cv2.GaussianBlur(img[:, :, 1].astype(np.float32), (0, 0), size / 50)
    if reg.sum() > 0:
        gg = np.where(reg, g, np.inf)
        fov_c = np.unravel_index(np.argmin(gg), g.shape)
    else:
        fov_c = (size // 2, size // 2)
    return od, fov_c, r_od


def segment_fundus(img, fov):
    size = img.shape[0]
    fovb = fov > 0
    green = img[:, :, 1]
    vessels = segment_vessels(green, fovb)
    od, fovea, r_od = locate_od_fovea(img, fovb)
    yy, xx = np.mgrid[:size, :size]
    od_mask = np.hypot(yy - od[0], xx - od[1]) < r_od * 1.3
    rim = cv2.erode(fovb.astype(np.uint8), _disk(8)) > 0

    g = green.astype(np.float32)
    bg = cv2.medianBlur(green, 51).astype(np.float32)
    diff = g - bg
    mu, sd = diff[rim].mean(), diff[rim].std() + 1e-6
    ex = (diff > mu + 3.5 * sd) & rim & ~od_mask & ~cv2.dilate(vessels.astype(np.uint8), _disk(1)).astype(bool)
    ex = morphology.remove_small_objects(ex, 8)

    dark = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, _disk(6)).astype(np.float32)
    vd = cv2.dilate(vessels.astype(np.uint8), _disk(2)).astype(bool)
    cand = (dark > dark[rim].mean() + 3 * dark[rim].std()) & rim & ~vd & ~od_mask
    lab = measure.label(cand)
    red = np.zeros_like(cand)
    n_red = 0
    for p in measure.regionprops(lab):
        if 4 <= p.area <= 400 and p.eccentricity < 0.95:
            red[lab == p.label] = True
            n_red += 1

    skel = morphology.skeletonize(vessels)
    nb = ndi.convolve(skel.astype(np.uint8), np.ones((3, 3)), mode="constant") * skel
    fov_px = fovb.sum() + 1e-6
    mac = np.hypot(yy - fovea[0], xx - fovea[1]) < 2 * r_od        # ~1 disc diameter radius
    bio = {
        "vessel_density": vessels.sum() / fov_px,
        "vessel_length": skel.sum() / fov_px,
        "vessel_width": vessels.sum() / (skel.sum() + 1e-6),
        "vessel_branch_pts": int((nb >= 4).sum()) / fov_px * 1e4,
        "vessel_fractal_dim": fractal_dimension(vessels),
        "exudate_area": ex.sum() / fov_px,
        "exudate_count": int(measure.label(ex).max()),
        "exudate_macula_area": (ex & mac).sum() / (mac.sum() + 1e-6),
        "redlesion_count": n_red,
        "redlesion_area": red.sum() / fov_px,
        "macula_intensity": float(g[mac & fovb].mean() / (g[fovb].mean() + 1e-6)) if (mac & fovb).any() else 1.0,
        "od_fovea_dist": float(np.hypot(od[0] - fovea[0], od[1] - fovea[1]) / size),
    }
    labels = np.zeros((size, size), np.uint8)
    labels[vessels] = 1
    labels[ex] = 2
    labels[red] = 3
    labels[od_mask & fovb & (labels == 0)] = 4
    return labels, {k: float(v) for k, v in bio.items()}


# ---------------------------------------------------------------------------
# OCT
# ---------------------------------------------------------------------------
def segment_oct(g):
    H, W = g.shape
    s = cv2.GaussianBlur(g, (0, 0), 2).astype(np.float32)
    thr = filters.threshold_otsu(s)
    above = s > thr
    valid = above.sum(0) > 3
    ilm = np.where(valid, above.argmax(0), 0)
    rows = np.arange(H)[:, None]
    s_below = np.where(rows >= ilm[None, :] + 5, s, -1)
    rpe = s_below.argmax(0)
    ilm = ndi.median_filter(ilm, 15)
    rpe = ndi.median_filter(rpe, 15)
    rpe = np.maximum(rpe, ilm + 2)
    band = (rows >= ilm[None, :]) & (rows <= rpe[None, :]) & valid[None, :]
    thick = (rpe - ilm)[valid].astype(np.float32) / H if valid.any() else np.zeros(1)

    inner = (rows >= ilm[None, :] + 3) & (rows <= rpe[None, :] - 6) & valid[None, :]
    band_med = np.median(s[band]) if band.any() else 0
    fluid = inner & (s < 0.45 * band_med)
    fluid = morphology.remove_small_objects(fluid, 12)
    tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, _disk(3)).astype(np.float32)
    hrf = inner & (tophat > tophat[band].mean() + 4 * tophat[band].std()) if band.any() else inner & False
    hrf = morphology.remove_small_objects(hrf, 3)

    c0, c1 = int(0.4 * W), int(0.6 * W)
    cen = (rpe - ilm)[c0:c1][valid[c0:c1]]
    bio = {
        "oct_thick_mean": float(thick.mean()),
        "oct_thick_std": float(thick.std()),
        "oct_thick_central": float(cen.mean() / H) if len(cen) else 0.0,
        "oct_thick_max": float(thick.max()),
        "oct_ilm_roughness": float(np.abs(np.diff(ilm[valid].astype(np.float32), 2)).mean() / H) if valid.sum() > 3 else 0.0,
        "oct_fluid_frac": float(fluid.sum() / (band.sum() + 1e-6)),
        "oct_fluid_count": float(measure.label(fluid).max()),
        "oct_hrf_count": float(measure.label(hrf).max()),
        "oct_band_int_mean": float(s[band].mean() / 255) if band.any() else 0.0,
        "oct_band_int_std": float(s[band].std() / 255) if band.any() else 0.0,
    }
    labels = np.zeros((H, W), np.uint8)
    labels[band] = 1
    labels[fluid] = 2
    labels[hrf] = 3
    return labels, bio


# ---------------------------------------------------------------------------
# Driver with per-image resume
# ---------------------------------------------------------------------------
def _seg_one(row):
    out_json = C.PATHS["seg"] / "per_image" / f'{row["name"]}.json'
    if out_json.exists():
        return U.load_json(out_json)
    img = cv2.imread(str(C.PROJECT_ROOT / row["pre_path"]), cv2.IMREAD_COLOR)
    if row["modality"] == "fundus":
        fov = cv2.imread(str(C.PATHS["pre"] / "fundus_fov" / f'{row["name"]}.png'), cv2.IMREAD_GRAYSCALE)
        labels, bio = segment_fundus(img, fov)
    else:
        labels, bio = segment_oct(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    U.save_image(C.PATHS["seg"] / "masks" / row["modality"] / f'{row["name"]}.png', labels)
    rec = {"name": row["name"], "modality": row["modality"], "eye_id": row["eye_id"], **bio}
    U.save_json(rec, out_json)
    return rec


def run_segmentation(man, workers=4):
    recs = []
    with U.timer(STAGE, "all_images", n=len(man)):
        with ThreadPoolExecutor(workers) as ex:
            for r in U.progress(ex.map(_seg_one, [r for _, r in man.iterrows()]),
                                total=len(man), desc="segment"):
                recs.append(r)
    df = pd.DataFrame(recs)
    U.save_csv(df, C.PATHS["seg"] / "biomarkers_image.csv")
    eye = df.groupby("eye_id")[FUNDUS_BIO + OCT_BIO].mean().reset_index()
    U.save_csv(eye, C.PATHS["seg"] / "biomarkers_eye.csv")
    return df, eye


def time_per_image(man, n=20):
    """Mean segmentation time per image (complexity table)."""
    import time
    out = {}
    for mod in ["fundus", "oct"]:
        rows = man[man.modality == mod].head(n)
        t = []
        for _, r in rows.iterrows():
            img = cv2.imread(str(C.PROJECT_ROOT / r["pre_path"]))
            if mod == "fundus":
                fov = cv2.imread(str(C.PATHS["pre"] / "fundus_fov" / f'{r["name"]}.png'), 0)
                t0 = time.perf_counter(); segment_fundus(img, fov)
            else:
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                t0 = time.perf_counter(); segment_oct(g)
            t.append(time.perf_counter() - t0)
        out[f"{mod}_seg_ms_per_image"] = 1000 * float(np.mean(t)) if t else None
    U.save_json(out, C.PATHS["seg"] / "segmentation_timing.json")
    return out


def biomarker_table(df, man):
    """Biomarkers by DR grade with Kruskal-Wallis p-values (supplementary table)."""
    from scipy.stats import kruskal
    lab = man.drop_duplicates("name").set_index("name")[["dr", "dme"]]
    d = df.join(lab, on="name")
    rows = []
    for col in FUNDUS_BIO + OCT_BIO:
        mod = "oct" if col.startswith("oct_") else "fundus"
        sub = d[(d.modality == mod) & (d.dr >= 0)]
        groups = [sub[sub.dr == k][col].dropna().values for k in range(3)]
        r = {"biomarker": col, "modality": mod}
        for k, gname in enumerate(C.DR_CLASSES):
            r[gname] = f"{np.mean(groups[k]):.4f} ± {np.std(groups[k]):.4f}" if len(groups[k]) else "NA"
        try:
            r["kruskal_p"] = float(kruskal(*[x for x in groups if len(x)]).pvalue)
        except Exception:
            r["kruskal_p"] = np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    U.save_csv(t, C.PATHS["tab"] / "Table_biomarkers_by_DR_grade.csv")
    return t


def segmentation_figure(man):
    import matplotlib.pyplot as plt
    colors = {1: (220, 40, 40), 2: (255, 230, 0), 3: (0, 200, 255), 4: (120, 255, 120)}
    ocol = {1: (60, 160, 255), 2: (255, 60, 60), 3: (255, 255, 0)}
    picks = []
    for mod, key, cmap in [("fundus", "dr", colors), ("oct", "dme", ocol)]:
        for val in ([0, 2] if key == "dr" else [0, 1]):
            sub = man[(man.modality == mod) & (man[key] == val)]
            if len(sub):
                picks.append((sub.iloc[0], cmap))
    fig, ax = plt.subplots(2, len(picks), figsize=(3.2 * len(picks), 6))
    for j, (r, cmap) in enumerate(picks):
        img = cv2.cvtColor(cv2.imread(str(C.PROJECT_ROOT / r["pre_path"])), cv2.COLOR_BGR2RGB)
        lab = cv2.imread(str(C.PATHS["seg"] / "masks" / r["modality"] / f'{r["name"]}.png'), 0)
        ov = img.copy()
        for k, c in cmap.items():
            ov[lab == k] = (0.45 * ov[lab == k] + 0.55 * np.array(c)).astype(np.uint8)
        ax[0, j].imshow(img); ax[1, j].imshow(ov)
        lbl = C.DR_CLASSES[r["dr"]] if r["dr"] >= 0 else ""
        ax[0, j].set_title(f'{r["modality"].upper()} {lbl}{" DME" if r["dme"] == 1 else ""}', fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.text(0.5, 0.01, "Fundus: red=vessels, yellow=exudates, cyan=red lesions, green=optic disc | "
             "OCT: blue=retina (ILM-RPE), red=fluid, yellow=hyper-reflective foci", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    U.save_figure(fig, "Fig_segmentation_examples")
    plt.close(fig)


def evaluate_against_ground_truth(pred_dir, gt_dir, label=1, suffix_map=None):
    """OPTIONAL: Dice / sensitivity / specificity of the vessel (label=1) or lesion
    masks against expert masks (e.g. DRIVE, IDRiD). pred_dir holds label PNGs, gt_dir
    binary masks with the same stem (use suffix_map to translate names)."""
    rows = []
    for p in sorted(Path(pred_dir).glob("*.png")):
        stem = suffix_map(p.stem) if suffix_map else p.stem
        cand = list(Path(gt_dir).glob(stem + ".*"))
        if not cand:
            continue
        pr = cv2.imread(str(p), 0) == label
        gt = cv2.imread(str(cand[0]), 0) > 0
        gt = cv2.resize(gt.astype(np.uint8), pr.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        tp, fp = (pr & gt).sum(), (pr & ~gt).sum()
        fn, tn = (~pr & gt).sum(), (~pr & ~gt).sum()
        rows.append({"image": p.stem, "dice": 2 * tp / (2 * tp + fp + fn + 1e-9),
                     "iou": tp / (tp + fp + fn + 1e-9), "sensitivity": tp / (tp + fn + 1e-9),
                     "specificity": tn / (tn + fp + 1e-9), "accuracy": (tp + tn) / pr.size})
    df = pd.DataFrame(rows)
    if len(df):
        U.save_csv(df, C.PATHS["tab"] / "Table_segmentation_vs_ground_truth.csv")
    return df


def run(force=False, workers=4):
    U.mount_drive()
    U.seed_everything()
    if U.stage_done(STAGE) and not force:
        log.info(f"{STAGE} already complete - skipping")
        return
    if not U.stage_done("01_preprocessing"):
        raise RuntimeError("run stage 1 (preprocessing) first")
    man = pd.read_csv(C.PATHS["pre"] / "manifest.csv", dtype={"patient_id": str})
    df, eye = run_segmentation(man, workers)
    biomarker_table(df, man)
    time_per_image(man)
    try:
        segmentation_figure(man)
    except Exception as e:
        log.warning(f"figure failed: {e}")
    U.mark_stage_done(STAGE, {"images": len(df), "eyes": len(eye)})
    log.info(f"{STAGE} complete")
