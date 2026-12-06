"""Does occlusion / LiDAR ground-truth contamination explain the big errors? (CPU)
Uses cached step-4 results only. Output: outputs/results/summary_occlusion.csv"""
import pandas as pd

import config as C

gb = pd.read_csv(C.OUT / "results" / "vehicle_gtbox.csv", dtype={"img_id": str})
veh = pd.read_csv(C.OUT / "gt" / "vehicles.csv", dtype={"img_id": str})
x = gb[gb.cond == "clean"].merge(veh[["img_id", "veh", "occluded"]], on=["img_id", "veh"])
x["err"] = x.pred_median - x.gt_dist
x["abs_err"] = x.err.abs()
x["rel"] = x.abs_err / x.gt_dist
x["dz"] = (x.gt_dist - x.gt_z3d).abs()      # LiDAR GT vs. labelled 3D box center

t = x.groupby(["model", "occluded"]).agg(n=("err", "size"), MAE=("abs_err", "mean"),
                                         median_err=("abs_err", "median"), AbsRel=("rel", "mean"),
                                         bias=("err", "mean"), mean_dist=("gt_dist", "mean"))
t.to_csv(C.OUT / "results" / "summary_occlusion.csv")
print(t.round(3).to_string())

print("\nMAE over all vehicles vs. vehicles with |GT - 3D center| <= 5 m")
for m, g in x.groupby("model"):
    print(f"  {m:22s} {g.abs_err.mean():.3f}  {g[g.dz <= 5].abs_err.mean():.3f}  (kept {(g.dz <= 5).sum()}/{len(g)})")

w = x.pivot_table(index=["img_id", "veh"], columns="model", values="rel")
k = (w > 0.3).all(axis=1)
print("\nVehicles where all three models are >30% off:")
print(veh.set_index(["img_id", "veh"]).loc[k[k].index]
      [["type", "occluded", "gt_dist", "gt_z3d", "n_pts"]].round(1).to_string())
