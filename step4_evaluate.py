"""Step 4: compute all metrics from cached depth + detections (CPU).

Writes to outputs/results/:
  pixel_metrics.csv     per model x cond x image (AbsRel, RMSE, delta1, scale-aligned AbsRel)
  vehicle_gtbox.csv     per model x cond x GT vehicle: center & median distance from the GT box
  vehicle_pipeline.csv  same, but using the matched YOLO box (NaN if missed)
  summary_*.csv         the tables you put in the report
"""
import numpy as np
import pandas as pd

import config as C
from kitti_utils import central_region, box_center, greedy_match


def dist_metrics(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    ok = np.isfinite(pred)
    e = np.abs(pred[ok] - gt[ok])
    return pd.Series({"MAE_m": e.mean(), "AbsRel": (e / gt[ok]).mean(), "n": int(ok.sum())})


def vehicle_distances(d, box, H, W):
    cy, cx = box_center(box, H, W)
    r0, r1, c0, c1 = central_region(box, C.CENTRAL_FRAC, H, W)
    return float(d[cy, cx]), float(np.median(d[r0:r1, c0:c1]))


def add_bin(df):
    labels = [f"{a}-{b}m" for a, b in zip(C.DIST_BINS[:-1], C.DIST_BINS[1:])]
    df["dist_bin"] = pd.cut(df.gt_dist, C.DIST_BINS, labels=labels, include_lowest=True)
    return df


def main():
    res = C.OUT / "results"
    res.mkdir(parents=True, exist_ok=True)
    imgs = pd.read_csv(C.OUT / "gt" / "images.csv", dtype={"img_id": str}).set_index("img_id")
    veh = pd.read_csv(C.OUT / "gt" / "vehicles.csv", dtype={"img_id": str})
    dets = pd.read_csv(C.OUT / "detections.csv", dtype={"img_id": str})
    veh_by_img = {k: g for k, g in veh.groupby("img_id")}
    det_by = {k: g for k, g in dets.groupby(["cond", "img_id"])}

    # detection matching is model-independent: do it once per condition
    matches = {}
    for cond in C.CONDITIONS:
        for img_id, g in veh_by_img.items():
            p = det_by.get((cond, img_id))
            gt_boxes = g[["x1", "y1", "x2", "y2"]].values
            if p is None:
                matches[(cond, img_id)] = ({}, None)
                continue
            pb = p[["x1", "y1", "x2", "y2"]].values
            matches[(cond, img_id)] = (greedy_match(gt_boxes, pb, p.conf.values, C.IOU_MATCH), pb)

    pix, gtbox, pipe = [], [], []
    for model in C.MODELS:
        for cond in C.CONDITIONS:
            for img_id, g in veh_by_img.items():
                H, W = int(imgs.loc[img_id, "H"]), int(imgs.loc[img_id, "W"])
                d = np.load(C.OUT / "depth" / model / cond / f"{img_id}.npy").astype(np.float32)

                # --- pixel-level metrics at valid LiDAR pixels ---
                L = np.load(C.OUT / "gt" / "lidar" / f"{img_id}.npz")
                m = (L["z"] > 0) & (L["z"] <= C.MAX_DEPTH)
                gz, pz = L["z"][m], np.maximum(d[L["v"][m], L["u"][m]], 1e-3)
                s = np.median(gz) / np.median(pz)                 # median scaling
                ratio = np.maximum(pz / gz, gz / pz)
                pix.append(dict(model=model, cond=cond, img_id=img_id,
                                AbsRel=np.mean(np.abs(pz - gz) / gz),
                                RMSE=np.sqrt(np.mean((pz - gz) ** 2)),
                                delta1=np.mean(ratio < 1.25),
                                AbsRel_scaled=np.mean(np.abs(s * pz - gz) / gz),
                                scale_factor=s))

                # --- vehicle-level ---
                match, pb = matches[(cond, img_id)]
                for i, v in enumerate(g.itertuples()):
                    base = dict(model=model, cond=cond, img_id=img_id, veh=v.veh,
                                gt_dist=v.gt_dist, gt_z3d=v.gt_z3d)
                    c, md = vehicle_distances(d, (v.x1, v.y1, v.x2, v.y2), H, W)
                    gtbox.append({**base, "pred_center": c, "pred_median": md})
                    if i in match:
                        c, md = vehicle_distances(d, pb[match[i]], H, W)
                        pipe.append({**base, "detected": True, "pred_center": c, "pred_median": md})
                    else:
                        pipe.append({**base, "detected": False,
                                     "pred_center": np.nan, "pred_median": np.nan})

    pix = pd.DataFrame(pix); gtbox = add_bin(pd.DataFrame(gtbox)); pipe = add_bin(pd.DataFrame(pipe))
    pix.to_csv(res / "pixel_metrics.csv", index=False)
    gtbox.to_csv(res / "vehicle_gtbox.csv", index=False)
    pipe.to_csv(res / "vehicle_pipeline.csv", index=False)

    # ---------- summary tables ----------
    t1 = pix.groupby(["model", "cond"])[["AbsRel", "RMSE", "delta1", "AbsRel_scaled", "scale_factor"]].mean()
    t1.to_csv(res / "summary_pixel.csv")

    rows = []
    for (model, cond), g in gtbox.groupby(["model", "cond"]):
        for method in ["center", "median"]:
            rows.append({"model": model, "cond": cond, "method": method,
                         **dist_metrics(g[f"pred_{method}"], g.gt_dist)})
    t2 = pd.DataFrame(rows)
    t2.to_csv(res / "summary_vehicle_gtbox.csv", index=False)

    clean = gtbox[gtbox.cond == "clean"]
    t3 = clean.groupby(["model", "dist_bin"], observed=True).apply(
        lambda g: dist_metrics(g.pred_median, g.gt_dist)).reset_index()
    t3.to_csv(res / "summary_by_distance.csv", index=False)

    rows = []
    for (model, cond), g in pipe.groupby(["model", "cond"]):
        rows.append({"model": model, "cond": cond, "coverage": g.detected.mean(),
                     **dist_metrics(g.pred_median, g.gt_dist)})
    t4 = pd.DataFrame(rows)
    t4.to_csv(res / "summary_pipeline.csv", index=False)

    pd.set_option("display.width", 160)
    print("\n== Pixel-level (at LiDAR points)\n", t1.round(3))
    print("\n== Vehicle distance, GT boxes\n", t2.round(3).to_string(index=False))
    print("\n== By distance (clean, GT box, median)\n", t3.round(3).to_string(index=False))
    print("\n== Full pipeline (YOLO boxes, median)\n", t4.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
