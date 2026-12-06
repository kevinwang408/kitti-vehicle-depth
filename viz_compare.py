"""Qualitative figures from cached outputs (CPU). Output: outputs/figures/compare/
Scenes are picked by rule (easy/typical/hard = 10/50/90th percentile of the
per-image vehicle MAE averaged over models, images with >=3 vehicles), not by hand."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import config as C
from degrade import apply, load_rgb
from step5_plots import LABELS

out = C.OUT / "figures" / "compare"
out.mkdir(parents=True, exist_ok=True)
gb = pd.read_csv(C.OUT / "results" / "vehicle_gtbox.csv", dtype={"img_id": str})
gb["err"] = (gb.pred_median - gb.gt_dist).abs()
veh = pd.read_csv(C.OUT / "gt" / "vehicles.csv", dtype={"img_id": str}).set_index(["img_id", "veh"])
cl = gb[gb.cond == "clean"]
n = veh.groupby("img_id").size()
score = cl.groupby("img_id").err.mean().loc[n[n >= 3].index].sort_values()


def depth(m, cond, i):
    return np.load(C.OUT / "depth" / m / cond / f"{i}.npy").astype(np.float32)


def rgb_of(i, cond="clean"):
    return apply(load_rgb(C.KITTI_ROOT / "image_2" / f"{i}.png"), C.CONDITIONS[cond])


def boxes(ax, i, rows, text):
    for r in rows.itertuples():
        v = veh.loc[(i, r.veh)]
        ax.add_patch(plt.Rectangle((v.x1, v.y1), v.x2 - v.x1, v.y2 - v.y1, fill=False, ec="white", lw=1.4))
        ax.text(v.x1, v.y1 - 3, text(r), fontsize=7, color="white", va="bottom",
                bbox=dict(fc="black", ec="none", alpha=.65, pad=1))


for tag, q in [("easy", .1), ("typical", .5), ("hard", .9)]:
    i = score.index[int(q * (len(score) - 1))]
    g = cl[cl.img_id == i]
    fig, axes = plt.subplots(4, 1, figsize=(10, 13.5), layout="constrained")
    axes[0].imshow(rgb_of(i)); boxes(axes[0], i, g[g.model == C.MODELS[0]], lambda r: f"{r.gt_dist:.1f} m")
    axes[0].set_title(f"KITTI {i} ({tag}: {q:.0%} error percentile) - LiDAR ground truth", loc="left")
    for ax, m in zip(axes[1:], C.MODELS):
        gm = g[g.model == m]
        im = ax.imshow(np.clip(depth(m, "clean", i), 0, 80), cmap="magma_r", vmin=0, vmax=80)
        boxes(ax, i, gm, lambda r: f"{r.pred_median:.1f} ({r.pred_median - r.gt_dist:+.1f})")
        ax.set_title(f"{LABELS[m]}: predicted (error), m - image MAE {gm.err.mean():.2f} m", loc="left")
    fig.colorbar(im, ax=axes[1:], fraction=.02, label="depth (m)")
    for ax in axes: ax.axis("off")
    fig.savefig(out / f"scene_{tag}.png", dpi=130); plt.close(fig)
    print(tag, i)

i = score.index[int(.5 * (len(score) - 1))]
conds = ["clean", "blur2", "blur4"]
fig, axes = plt.subplots(4, 3, figsize=(18, 8.2), layout="constrained")
for c, cond in enumerate(conds):
    axes[0, c].imshow(rgb_of(i, cond)); axes[0, c].set_title(f"input: {cond}", loc="left")
    for r, m in enumerate(C.MODELS, 1):
        im = axes[r, c].imshow(np.clip(depth(m, cond, i), 0, 80), cmap="magma_r", vmin=0, vmax=80)
        e = gb[(gb.img_id == i) & (gb.model == m) & (gb.cond == cond)].err.mean()
        axes[r, c].set_title(f"{LABELS[m]} - image MAE {e:.2f} m", loc="left")
for ax in axes.flat: ax.axis("off")
fig.colorbar(im, ax=axes[1:], fraction=.015, label="depth (m)")
fig.savefig(out / "blur_effect.png", dpi=110); plt.close(fig)
