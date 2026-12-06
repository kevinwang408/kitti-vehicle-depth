"""Step 6: annotated demo video on a KITTI raw sequence (GPU).

  python step6_demo_video.py --frames <seq>/image_02/data --fx 721.5377 \
        --model metric3d_v2 --out outputs/demo.mp4

fx comes from P_rect_02 in that date's calib_cam_to_cam.txt (721.5377 for 2011_09_26).
Top: detections with distance, color = proximity interval. Bottom: depth map.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import config as C
import depth_models
from kitti_utils import central_region

# proximity intervals (m) -> BGR color
INTERVALS = [(10, (60, 60, 255), "<10 m"), (20, (0, 165, 255), "10-20 m"), (1e9, (80, 200, 80), ">20 m")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--fx", type=float, required=True)
    ap.add_argument("--model", default="metric3d_v2", choices=C.MODELS)
    ap.add_argument("--out", default=str(C.OUT / "demo.mp4"))
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max_frames", type=int, default=300)
    args = ap.parse_args()

    frames = sorted(Path(args.frames).glob("*.png"))[: args.max_frames]
    det, depth = YOLO(C.YOLO_WEIGHTS), depth_models.build(args.model, "cuda")
    writer = None
    for f in frames:
        bgr = cv2.imread(str(f))
        H, W = bgr.shape[:2]
        K = np.array([[args.fx, 0, W / 2], [0, args.fx, H / 2], [0, 0, 1]])
        d = depth.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K)
        res = det.predict(bgr, classes=C.YOLO_CLASSES, conf=C.YOLO_CONF, verbose=False)[0]
        for box in res.boxes.xyxy.tolist():
            r0, r1, c0, c1 = central_region(box, C.CENTRAL_FRAC, H, W)
            dist = float(np.median(d[r0:r1, c0:c1]))
            color = next(c for lim, c, _ in INTERVALS if dist < lim)
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
            cv2.putText(bgr, f"{dist:.1f} m", (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        for i, (_, c, txt) in enumerate(INTERVALS):
            cv2.putText(bgr, txt, (10 + 90 * i, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        dvis = cv2.applyColorMap((255 * (1 - np.clip(d / C.MAX_DEPTH, 0, 1))).astype(np.uint8),
                                 cv2.COLORMAP_MAGMA)
        frame = np.vstack([bgr, dvis])
        if writer is None:
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                     (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    writer.release()
    print(f"wrote {args.out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
