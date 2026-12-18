"""
05_complementary_analyses.py
============================
Complementary analyses of the test predictions (no retraining, no imagery needed).

Inputs (relative to the repository root):
    data/masks/test/*.png            reference masks (native size)
    results/<config>/masks/*.png     predicted test masks (256 x 256)
    data/tiles.csv                   tile metadata (split, labeling batch, region, footprint)

Outputs (results/complementary/ by default):
    pertile_confusion.npz    per-tile 3x3 confusion matrices of every configuration
    bootstrap_ci.csv         tile- and region-level 95% CIs, paired differences vs. the best configuration, Holm p
    boundary_bands.csv       Orchard error rate and error share by distance to the reference Orchard edge
    object_level.csv         detection of reference orchard patches and correctness of predicted patches
    strata.csv               metrics by labeling batch and by reference orchard fraction of the tile
    moran.csv                Moran's I of per-tile error rate (k = 4 nearest neighbours and 500 m band)
    distance_to_train.csv    metrics for test tiles adjacent / non-adjacent to training tiles

Usage:
    python 05_complementary_analyses.py [--root .] [--out results/complementary] [--B 10000]

Requirements: numpy, pandas, scipy, opencv-python, pillow, pyproj
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
from scipy import ndimage as ndi

CLASSES = ["Rural", "Forest", "Orchard"]
NODATA = 255
IMG_SIZE = 256
TILE_M = 160.0                      # nominal tile side on the ground (m)
PX = TILE_M / IMG_SIZE              # 0.625 m per pixel on the evaluation grid
BANDS = [(0, 2), (2, 5), (5, np.inf)]
MIN_PATCH_M2 = 100.0
ADJACENT_M = 170.0                  # centroid distance for adjacency on the 160 m grid

LABELS = {
    "Unet_mobilenet_v2_v1": "U-Net/MobileNetV2",
    "Unet_resnet34_v1": "U-Net/ResNet34",
    "UnetPlusPlus_resnet50_v1": "U-Net++/ResNet50",
    "FPN_resnet50_v1": "FPN/ResNet50",
    "DeepLabV3Plus_resnet101_v1": "DeepLabV3+/ResNet101",
    "MAnet_efficientnet-b3_v1": "MAnet/EfficientNet-B3",
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def confusion(gt, pr):
    """3x3 confusion matrix (rows: reference, columns: prediction), flattened, ignoring no-data."""
    v = gt != NODATA
    return np.bincount(gt[v].astype(np.int64) * 3 + pr[v], minlength=9)


def metrics_from(cm):
    """mIoU, per-class IoU and OA from flattened confusion matrices of shape (..., 9)."""
    cm = cm.reshape(cm.shape[:-1] + (3, 3)).astype(float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    fp = cm.sum(-2) - tp
    fn = cm.sum(-1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn)
    return iou.mean(-1), iou, tp.sum(-1) / cm.sum((-2, -1))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for r, k in enumerate(order):
        running = max(running, min(1.0, (len(p) - r) * p[k]))
        adj[k] = running
    return adj


def moran(x, w, perms=9999, seed=1):
    z = x - x.mean()
    s0 = w.sum()
    stat = len(x) / s0 * (z @ w @ z) / (z @ z)
    rng = np.random.default_rng(seed)
    sims = np.empty(perms)
    for i in range(perms):
        zp = rng.permutation(z)
        sims[i] = len(x) / s0 * (zp @ w @ zp) / (zp @ zp)
    return stat, (1 + (sims >= stat).sum()) / (perms + 1)


def boot_weights(rng, n_units, B):
    """Resampling counts (B x n_units) for a nonparametric bootstrap."""
    idx = rng.integers(0, n_units, (B, n_units))
    w = np.zeros((B, n_units), np.int32)
    np.add.at(w, (np.repeat(np.arange(B), n_units), idx.ravel()), 1)
    return w


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).parent))
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=10000)
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else root / "results" / "complementary"
    out.mkdir(parents=True, exist_ok=True)
    B = args.B

    # --- inputs -------------------------------------------------------------
    gt_dir = root / "data" / "masks" / "test"
    tiles = sorted(p.name for p in gt_dir.glob("*.png"))
    n = len(tiles)
    configs = sorted(c for c in LABELS if (root / "results" / c / "masks").is_dir())
    meta = pd.read_csv(root / "data" / "tiles.csv").set_index("file_name")
    T = meta.loc[tiles].copy()

    gt = np.stack([cv2.resize(np.array(Image.open(gt_dir / t)), (IMG_SIZE, IMG_SIZE),
                              interpolation=cv2.INTER_NEAREST) for t in tiles])
    preds = {c: np.stack([np.array(Image.open(root / "results" / c / "masks" / t)) for t in tiles])
             for c in configs}
    valid = gt != NODATA
    inside = gt == 2

    # per-tile confusion matrices
    C = np.zeros((len(configs), n, 9), np.int64)
    for i, c in enumerate(configs):
        for j in range(n):
            C[i, j] = confusion(gt[j], preds[c][j])
    np.savez(out / "pertile_confusion.npz", C=C, tiles=np.array(tiles), configs=np.array(configs))
    ci_of = {c: i for i, c in enumerate(configs)}

    point = {c: metrics_from(C[ci_of[c]].sum(0)) for c in configs}
    order = sorted(configs, key=lambda c: -point[c][0])      # by mIoU, best first
    best = order[0]
    top3 = order[:3]
    print("Configurations by test mIoU:")
    for c in order:
        print(f"  {LABELS[c]:24s} mIoU {point[c][0]:.4f}  Orchard IoU {point[c][1][2]:.4f}  OA {point[c][2]:.4f}")

    # --- 1. bootstrap: tiles and regions -------------------------------------
    rng = np.random.default_rng(42)
    w_tile = boot_weights(rng, n, B)
    regions, r_inv = np.unique(T["region_id"].values, return_inverse=True)
    w_region = boot_weights(rng, len(regions), B)[:, r_inv]

    def boot(w):
        res = {}
        for c in configs:
            miou, iou, _ = metrics_from(w @ C[ci_of[c]])
            res[c] = {"miou": miou, "orch": iou[:, 2]}
        return res

    bt, br = boot(w_tile), boot(w_region)
    rows = []
    for c in order:
        r = {"config": LABELS[c], "mIoU": point[c][0], "Orchard_IoU": point[c][1][2]}
        for tag, bb in [("tile", bt), ("region", br)]:
            for k, key in [("mIoU", "miou"), ("Orchard_IoU", "orch")]:
                r[f"{k}_{tag}_lo"], r[f"{k}_{tag}_hi"] = np.percentile(bb[c][key], [2.5, 97.5])
        for k, key in [("mIoU", "miou"), ("Orchard_IoU", "orch")]:
            r[f"d{k}"] = r[k] - (point[best][0] if key == "miou" else point[best][1][2])
            if c != best:
                d = bt[c][key] - bt[best][key]
                r[f"d{k}_lo"], r[f"d{k}_hi"] = np.percentile(d, [2.5, 97.5])
                r[f"d{k}_p"] = 2 * min((d >= 0).mean(), (d <= 0).mean())
                dr = br[c][key] - br[best][key]
                r[f"d{k}_region_lo"], r[f"d{k}_region_hi"] = np.percentile(dr, [2.5, 97.5])
        for k, key in [("mIoU", "miou"), ("Orchard_IoU", "orch")]:
            stack = np.stack([bt[x][key] for x in order], 1)
            r[f"P_best_{k}"] = (stack.argmax(1) == order.index(c)).mean()
        rows.append(r)
    ci = pd.DataFrame(rows).set_index("config")
    others = [LABELS[c] for c in order if c != best]
    for k in ["dmIoU_p", "dOrchard_IoU_p"]:
        ci.loc[others, k + "_holm"] = holm(ci.loc[others, k].values)
    ci.to_csv(out / "bootstrap_ci.csv", float_format="%.4f")

    # --- 2. boundary versus interior ------------------------------------------
    dist = np.full(gt.shape, np.inf, np.float32)
    for j in range(n):
        o = inside[j]
        if o.any() and (~o).any():
            d_in = ndi.distance_transform_edt(o, sampling=PX)
            d_out = ndi.distance_transform_edt(~o, sampling=PX)
            dist[j] = np.where(o, d_in, d_out)
    rows = []
    for c in order:
        po = preds[c] == 2
        err = (po != inside) & valid
        for lo, hi in BANDS:
            sel = valid & (dist <= hi) if lo == 0 else valid & (dist > lo) & (dist <= hi)
            rows.append({"config": LABELS[c], "band_m": f"{lo}-{hi}", "area_share": sel.sum() / valid.sum(),
                         "orchard_error_rate": err[sel].mean(), "orchard_error_share": err[sel].sum() / err.sum()})
        keep = valid & (dist > 2)
        tp = (po & inside & keep).sum(); fp = (po & ~inside & keep).sum(); fn = (~po & inside & keep).sum()
        rows.append({"config": LABELS[c], "band_m": "Orchard IoU excluding 0-2 m",
                     "area_share": keep.sum() / valid.sum(), "orchard_error_rate": tp / (tp + fp + fn),
                     "orchard_error_share": np.nan})
    pd.DataFrame(rows).to_csv(out / "boundary_bands.csv", index=False, float_format="%.4f")

    # --- 3. object-level detection ---------------------------------------------
    min_px = int(math.ceil(MIN_PATCH_M2 / PX ** 2))
    st8 = np.ones((3, 3), bool)
    gt_lab, patches = [], []
    for j in range(n):
        lab, k = ndi.label(inside[j], structure=st8)
        gt_lab.append(lab)
        sizes = np.bincount(lab.ravel(), minlength=k + 1)
        for c_id in range(1, k + 1):
            if sizes[c_id] >= min_px:
                ys, xs = np.nonzero(lab == c_id)
                edge = ys.min() == 0 or xs.min() == 0 or ys.max() == IMG_SIZE - 1 or xs.max() == IMG_SIZE - 1
                patches.append((j, c_id, sizes[c_id] * PX ** 2 / 1e4, edge))
    G = pd.DataFrame(patches, columns=["tile", "comp", "area_ha", "edge"])
    G["size"] = pd.cut(G.area_ha, [0, 0.1, 0.5, np.inf], labels=["<0.1 ha", "0.1-0.5 ha", ">=0.5 ha"], right=False)
    rows = []
    for c in order:
        po = preds[c] == 2
        cover = np.array([po[j][gt_lab[j] == cid].mean() for j, cid in zip(G.tile, G.comp)])
        det = cover >= 0.5
        n_pred = hit_any = hit50 = 0
        for j in range(n):
            lab, k = ndi.label(po[j], structure=st8)
            if not k:
                continue
            sizes = np.bincount(lab.ravel(), minlength=k + 1)
            ov = np.bincount(lab.ravel(), weights=inside[j].ravel().astype(float), minlength=k + 1)
            keep = np.arange(1, k + 1)[sizes[1:] >= min_px]
            n_pred += len(keep)
            hit_any += (ov[keep] > 0).sum()
            hit50 += (ov[keep] / sizes[keep] >= 0.5).sum()
        r = {"config": LABELS[c], "n_reference_patches": len(G), "n_touching_tile_edge": int(G.edge.sum()),
             "detected": det.mean(), "area_weighted_detected": (G.area_ha.values * det).sum() / G.area_ha.sum(),
             "n_predicted_patches": n_pred, "predicted_intersecting": hit_any / n_pred,
             "predicted_ge50_on_reference": hit50 / n_pred}
        for s in ["<0.1 ha", "0.1-0.5 ha", ">=0.5 ha"]:
            m = (G["size"] == s).values
            r[f"n_{s}"] = int(m.sum())
            r[f"detected_{s}"] = det[m].mean()
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "object_level.csv", index=False, float_format="%.4f")

    # --- 4. strata ----------------------------------------------------------------
    T["orchard_fraction"] = [(inside[j] & valid[j]).sum() / max(valid[j].sum(), 1) for j in range(n)]
    T["orchard_fraction_class"] = pd.cut(T.orchard_fraction, [-1e-9, 0, 0.25, 0.5, 1.0],
                                         labels=["0", "(0, 0.25]", "(0.25, 0.50]", "(0.50, 1]"]).astype(str)
    T["labeling_batch"] = "Batch " + T["labeling_batch"].astype(str)
    T["pos"] = np.arange(n)
    rows = []
    for col in ["labeling_batch", "orchard_fraction_class"]:
        for level, sub in T.groupby(col):
            js = sub.pos.values
            for c in order:
                cm = C[ci_of[c]][js].sum(0)
                miou, iou, oa = metrics_from(cm)
                m3 = cm.reshape(3, 3)
                r = {"stratum": col, "level": level, "n_tiles": len(js), "config": LABELS[c], "mIoU": miou,
                     "Orchard_IoU": iou[2], "OA": oa,
                     "orchard_area_ratio": m3[:, 2].sum() / max(m3[2].sum(), 1),
                     "predicted_orchard_fraction": m3[:, 2].sum() / m3.sum()}
                if c == best:
                    rr = np.random.default_rng(7)
                    bi = rr.integers(0, len(js), (4000, len(js)))
                    bm, biou, _ = metrics_from(C[ci_of[c]][js][bi].sum(1))
                    r["mIoU_lo"], r["mIoU_hi"] = np.percentile(bm, [2.5, 97.5])
                    r["Orchard_IoU_lo"], r["Orchard_IoU_hi"] = np.nanpercentile(biou[:, 2], [2.5, 97.5])
                rows.append(r)
    pd.DataFrame(rows).to_csv(out / "strata.csv", index=False, float_format="%.4f")

    # --- 5. spatial structure and proximity to training tiles ---------------------
    to_utm = Transformer.from_crs(3857, 32614, always_xy=True)   # UTM zone 14N

    def centers(df):
        x, y = to_utm.transform(((df.xmin_3857 + df.xmax_3857) / 2).values,
                                ((df.ymin_3857 + df.ymax_3857) / 2).values)
        return np.c_[x, y]

    xy = centers(T)
    D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    w_knn = np.zeros((n, n))
    for i in range(n):
        w_knn[i, np.argsort(D[i])[1:5]] = 1
    w_knn /= w_knn.sum(1, keepdims=True)
    w_band = ((D > 0) & (D <= 500)).astype(float)
    rows = []
    for c in order:
        e = np.array([1 - metrics_from(C[ci_of[c]][j])[2] for j in range(n)])
        i1, p1 = moran(e, w_knn)
        i2, p2 = moran(e, w_band)
        rows.append({"config": LABELS[c], "I_knn4": i1, "p_knn4": p1, "I_500m": i2, "p_500m": p2,
                     "expected_I": -1 / (n - 1)})
    pd.DataFrame(rows).to_csv(out / "moran.csv", index=False, float_format="%.4f")

    xy_train = centers(meta[meta.split == "train"])
    d_train = np.sqrt(((xy[:, None, :] - xy_train[None, :, :]) ** 2).sum(-1)).min(1)
    adj = d_train <= ADJACENT_M
    ja, jf = np.where(adj)[0], np.where(~adj)[0]
    rng = np.random.default_rng(11)
    rows = []
    for c in order:
        r = {"config": LABELS[c], "n_adjacent": len(ja), "n_non_adjacent": len(jf),
             "mean_orchard_fraction_adjacent": T.orchard_fraction.values[ja].mean(),
             "mean_orchard_fraction_non_adjacent": T.orchard_fraction.values[jf].mean()}
        for tag, js in [("adjacent", ja), ("non_adjacent", jf)]:
            miou, iou, _ = metrics_from(C[ci_of[c]][js].sum(0))
            r[f"mIoU_{tag}"], r[f"Orchard_IoU_{tag}"] = miou, iou[2]
        if c in top3:
            ba = rng.integers(0, len(ja), (10000, len(ja)))
            bf = rng.integers(0, len(jf), (10000, len(jf)))
            ma, ia, _ = metrics_from(C[ci_of[c]][ja][ba].sum(1))
            mf, if_, _ = metrics_from(C[ci_of[c]][jf][bf].sum(1))
            r["diff_Orchard_IoU_lo"], r["diff_Orchard_IoU_hi"] = np.percentile(if_[:, 2] - ia[:, 2], [2.5, 97.5])
            r["diff_mIoU_lo"], r["diff_mIoU_hi"] = np.percentile(mf - ma, [2.5, 97.5])
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "distance_to_train.csv", index=False, float_format="%.4f")

    print(f"\nTest tiles adjacent to training tiles: {len(ja)} of {n}")
    print(f"Outputs written to {out}")


if __name__ == "__main__":
    main()
