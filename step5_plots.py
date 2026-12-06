"""Step 5: report figures + failure cases (CPU). Output: outputs/figures/"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from degrade import load_rgb

# one fixed color per model, used in every figure
COLORS = dict(zip(C.MODELS, ["#257de0", "#f47230", "#00b894"]))
LABELS = {"da3_metric": "DA3-Metric-L", "dav2_metric_outdoor": "DAv2-Metric-Outdoor-L",
          "metric3d_v2": "Metric3D v2-L"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "font.size": 10,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def grouped_bars(ax, groups, values_by_model, ylabel):
    x = np.arange(len(groups))
    w = 0.8 / len(C.MODELS)
    for i, m in enumerate(C.MODELS):
        ax.bar(x + (i - (len(C.MODELS) - 1) / 2) * w, values_by_model[m], w * 0.92,
               color=COLORS[m], label=LABELS[m])
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend()


def main():
    res, fig_dir = C.OUT / "results", C.OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gtbox = pd.read_csv(res / "vehicle_gtbox.csv", dtype={"img_id": str})
    pipe = pd.read_csv(res / "summary_pipeline.csv")
    byd = pd.read_csv(res / "summary_by_distance.csv")
    t2 = pd.read_csv(res / "summary_vehicle_gtbox.csv")
    clean = gtbox[gtbox.cond == "clean"].copy()

    # 1. error vs distance
    bins = list(dict.fromkeys(byd.dist_bin))
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    grouped_bars(ax, bins, {m: byd[byd.model == m].set_index("dist_bin").reindex(bins).MAE_m.values
                            for m in C.MODELS}, "MAE (m)")
    ax.set_title("Vehicle distance error by range (clean, GT boxes, median)", loc="left")
    fig.savefig(fig_dir / "1_error_by_distance.png"); plt.close(fig)

    # 2. center vs median
    c = t2[t2.cond == "clean"]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    grouped_bars(ax, ["box center", "median of central 50%"],
                 {m: [c[(c.model == m) & (c.method == k)].MAE_m.iloc[0] for k in ["center", "median"]]
                  for m in C.MODELS}, "MAE (m)")
    ax.set_title("Center pixel vs. median aggregation (clean)", loc="left")
    fig.savefig(fig_dir / "2_center_vs_median.png"); plt.close(fig)

    # 3. robustness
    med = t2[t2.method == "median"].set_index(["model", "cond"]).MAE_m
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, (title, conds, ticks) in zip(axes, [
            ("Brightness", ["clean", "bright0.5", "bright0.25"], ["1.0", "0.5", "0.25"]),
            ("Gaussian blur", ["clean", "blur2", "blur4"], ["σ=0", "σ=2", "σ=4"])]):
        for m in C.MODELS:
            ax.plot(ticks, [med[(m, k)] for k in conds], "-o", lw=2, ms=8, color=COLORS[m],
                    label=LABELS[m], markeredgecolor="white", markeredgewidth=2)
        ax.set_title(title, loc="left"); ax.set_xlabel("severity")
    axes[0].set_ylabel("MAE (m)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(C.MODELS),
               bbox_to_anchor=(0.5, 1.08))
    fig.savefig(fig_dir / "3_robustness.png"); plt.close(fig)

    # 4. detection coverage (detector only -> same for all models)
    cov = pipe[pipe.model == C.MODELS[0]].set_index("cond").reindex(list(C.CONDITIONS)).coverage
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar(cov.index, cov.values, 0.6, color="#257de0")
    for i, v in enumerate(cov.values):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1.08); ax.set_ylabel("GT vehicles detected"); ax.grid(axis="x", visible=False)
    ax.set_title("YOLO detection coverage (IoU ≥ 0.5)", loc="left")
    fig.savefig(fig_dir / "4_detection_coverage.png"); plt.close(fig)

    # 5. predicted vs GT scatter, one panel per model
    fig, axes = plt.subplots(1, len(C.MODELS), figsize=(4 * len(C.MODELS), 3.8), sharex=True, sharey=True)
    for ax, m in zip(np.atleast_1d(axes), C.MODELS):
        g = clean[clean.model == m]
        ax.plot([0, C.MAX_DEPTH], [0, C.MAX_DEPTH], color="#c2c2c2", lw=1)
        ax.scatter(g.gt_dist, g.pred_median, s=14, color=COLORS[m], alpha=0.7, linewidths=0)
        ax.set_title(LABELS[m], loc="left"); ax.set_xlabel("LiDAR distance (m)")
        ax.set_aspect("equal"); ax.set_xlim(0, C.MAX_DEPTH); ax.set_ylim(0, C.MAX_DEPTH)
    np.atleast_1d(axes)[0].set_ylabel("predicted (m)")
    fig.savefig(fig_dir / "5_pred_vs_gt.png"); plt.close(fig)

    # 6. failure cases: worst 6 vehicles per model
    veh = pd.read_csv(C.OUT / "gt" / "vehicles.csv", dtype={"img_id": str}).set_index(["img_id", "veh"])
    clean["err"] = (clean.pred_median - clean.gt_dist).abs()
    for m in C.MODELS:
        out = fig_dir / "failures" / m
        out.mkdir(parents=True, exist_ok=True)
        for r in clean[clean.model == m].nlargest(6, "err").itertuples():
            v = veh.loc[(r.img_id, r.veh)]
            rgb = load_rgb(C.KITTI_ROOT / "image_2" / f"{r.img_id}.png").copy()
            d = np.load(C.OUT / "depth" / m / "clean" / f"{r.img_id}.npy").astype(np.float32)
            p1, p2 = (int(v.x1), int(v.y1)), (int(v.x2), int(v.y2))
            cv2.rectangle(rgb, p1, p2, (255, 60, 60), 2)
            fig, axes = plt.subplots(2, 1, figsize=(10, 6.2))
            axes[0].imshow(rgb); axes[0].axis("off")
            axes[0].set_title(f"{LABELS[m]} | img {r.img_id} | GT {r.gt_dist:.1f} m, "
                              f"pred {r.pred_median:.1f} m (center {r.pred_center:.1f} m)", loc="left")
            im = axes[1].imshow(np.clip(d, 0, C.MAX_DEPTH), cmap="magma_r", vmin=0, vmax=C.MAX_DEPTH)
            axes[1].add_patch(plt.Rectangle(p1, p2[0] - p1[0], p2[1] - p1[1], fill=False, ec="white", lw=1.5))
            axes[1].axis("off"); fig.colorbar(im, ax=axes[1], fraction=0.02, label="depth (m)")
            fig.savefig(out / f"{r.img_id}_{r.veh}.png"); plt.close(fig)
    print(f"figures -> {fig_dir}")


if __name__ == "__main__":
    main()
