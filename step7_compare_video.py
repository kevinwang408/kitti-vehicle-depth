"""Step 7: all depth models in one demo video on a KITTI raw sequence (GPU).

  python step7_compare_video.py --frames <seq>/image_02/data --fx 721.5377

Models run one after another (8 GB GPU). YOLO runs once, so every model is
read out with the same boxes. Rows = models; left = distances, right = depth.
"""
import argparse
import gc
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

import config as C
import depth_models
from kitti_utils import central_region
from step5_plots import LABELS
from step6_demo_video import INTERVALS

PW, PH, BAR = 960, 290, 34          # panel width/height, title bar height
FONT = cv2.FONT_HERSHEY_SIMPLEX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--fx", type=float, required=True)
    ap.add_argument("--out", default=str(C.OUT / "demo_compare.mp4"))
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max_frames", type=int, default=300)
    args = ap.parse_args()
    files = sorted(Path(args.frames).glob("*.png"))[: args.max_frames]
    assert files, "no frames found"

    # A. vehicle boxes, once, shared by all models
    det = YOLO(C.YOLO_WEIGHTS)
    boxes = [det.predict(cv2.imread(str(f)), classes=C.YOLO_CLASSES, conf=C.YOLO_CONF,
                         verbose=False)[0].boxes.xyxy.tolist() for f in files]
    del det
    gc.collect(); torch.cuda.empty_cache()
    print(f"{len(files)} frames, {sum(map(len, boxes))} boxes")

    # B. depth, one model at a time; keep per-box distances and a small depth picture
    dist, pics, rows = {}, {}, []
    for m in C.MODELS:
        model = depth_models.build(m, "cuda")
        dist[m], pics[m] = [], []
        for i, f in enumerate(files):
            bgr = cv2.imread(str(f))
            H, W = bgr.shape[:2]
            K = np.array([[args.fx, 0, W / 2], [0, args.fx, H / 2], [0, 0, 1]])
            d = model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K)
            ds = []
            for j, b in enumerate(boxes[i]):
                r0, r1, c0, c1 = central_region(b, C.CENTRAL_FRAC, H, W)
                ds.append(float(np.median(d[r0:r1, c0:c1])))
                rows.append(dict(frame=f.stem, box=j, model=m, dist=ds[-1]))
            dist[m].append(ds)
            vis = cv2.applyColorMap((255 * (1 - np.clip(d / C.MAX_DEPTH, 0, 1))).astype(np.uint8),
                                    cv2.COLORMAP_MAGMA)
            pics[m].append(cv2.resize(vis, (PW, PH), interpolation=cv2.INTER_AREA))
        del model
        gc.collect(); torch.cuda.empty_cache()
        print(f"{m} done", flush=True)
    pd.DataFrame(rows).to_csv(Path(args.out).with_suffix(".csv"), index=False)

    # C. compose
    with imageio.get_writer(args.out, fps=args.fps, codec="libx264", quality=8,
                            macro_block_size=2, pixelformat="yuv420p") as w:
        for i, f in enumerate(files):
            src = cv2.imread(str(f))
            H, W = src.shape[:2]
            sx, sy = PW / W, PH / H
            base = cv2.resize(src, (PW, PH), interpolation=cv2.INTER_AREA)
            strips = []
            for m in C.MODELS:
                img = base.copy()
                # far boxes first so near labels end up on top
                for j in np.argsort(dist[m][i])[::-1]:
                    z, (x1, y1, x2, y2) = dist[m][i][j], boxes[i][j]
                    col = next(c for lim, c, _ in INTERVALS if z < lim)
                    p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
                    cv2.rectangle(img, p1, p2, col, 2)
                    txt = f"{z:.1f} m"
                    (tw, th), _ = cv2.getTextSize(txt, FONT, 0.5, 1)
                    tx = min(max(p1[0], 0), PW - tw - 4)
                    ty = max(p1[1] - 4, th + 4)
                    cv2.rectangle(img, (tx, ty - th - 3), (tx + tw + 4, ty + 3), (0, 0, 0), -1)
                    cv2.putText(img, txt, (tx + 2, ty), FONT, 0.5, col, 1, cv2.LINE_AA)
                bar = np.full((BAR, 2 * PW, 3), 30, np.uint8)
                cv2.putText(bar, LABELS[m], (10, 24), FONT, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
                for k, (_, c, t) in enumerate(INTERVALS):
                    cv2.putText(bar, t, (420 + 120 * k, 24), FONT, 0.6, c, 2, cv2.LINE_AA)
                cv2.putText(bar, f"depth 0-{C.MAX_DEPTH:.0f} m (bright = near)   frame {i + 1}/{len(files)}",
                            (PW + 10, 24), FONT, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
                strips += [bar, np.hstack([img, pics[m][i]])]
            w.append_data(cv2.cvtColor(np.vstack(strips), cv2.COLOR_BGR2RGB))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
