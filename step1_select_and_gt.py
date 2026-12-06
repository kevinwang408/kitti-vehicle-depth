"""Step 1: pick eval images and build ground truth (no GPU).

Outputs (in outputs/gt/):
  images.csv    img_id, H, W, fx, fy, cx, cy
  vehicles.csv  one row per valid GT vehicle, with LiDAR distance
  lidar/<id>.npz  projected LiDAR (u, v, z) for pixel-level metrics
"""
import random

import cv2
import numpy as np
import pandas as pd

import config as C
from kitti_utils import (read_calib, read_labels, read_velodyne, project_lidar,
                         sparse_map, central_region)


def main():
    root = C.KITTI_ROOT
    out = C.OUT / "gt"
    (out / "lidar").mkdir(parents=True, exist_ok=True)

    ids = sorted(p.stem for p in (root / "label_2").glob("*.txt"))
    random.Random(C.SEED).shuffle(ids)

    img_rows, veh_rows = [], []
    for img_id in ids:
        if len(img_rows) >= C.N_IMAGES:
            break
        img = cv2.imread(str(root / "image_2" / f"{img_id}.png"))
        H, W = img.shape[:2]
        calib = read_calib(root / "calib" / f"{img_id}.txt")
        u, v, z = project_lidar(read_velodyne(root / "velodyne" / f"{img_id}.bin"), calib, H, W)
        sparse = sparse_map(u, v, z, H, W)

        vehicles = []
        for k, o in enumerate(read_labels(root / "label_2" / f"{img_id}.txt")):
            if o["type"] not in C.VEHICLE_TYPES or o["occluded"] > C.MAX_OCCLUDED \
                    or o["truncated"] > C.MAX_TRUNCATED:
                continue
            x1, y1, x2, y2 = o["box"]
            if y2 - y1 < C.MIN_BOX_HEIGHT:
                continue
            r0, r1, c0, c1 = central_region(o["box"], C.CENTRAL_FRAC, H, W)
            pts = sparse[r0:r1, c0:c1]
            pts = pts[(pts > 0) & (pts <= C.MAX_DEPTH)]
            if pts.size < C.MIN_LIDAR_PTS:
                continue
            vehicles.append(dict(img_id=img_id, veh=k, type=o["type"],
                                 occluded=o["occluded"], truncated=o["truncated"],
                                 x1=x1, y1=y1, x2=x2, y2=y2,
                                 gt_dist=float(np.median(pts)),   # visible-surface distance
                                 gt_z3d=float(o["loc"][2]),       # 3D box center depth (reference)
                                 n_pts=int(pts.size)))
        if not vehicles:
            continue

        P2 = calib["P2"]
        img_rows.append(dict(img_id=img_id, H=H, W=W, fx=P2[0, 0], fy=P2[1, 1],
                             cx=P2[0, 2], cy=P2[1, 2]))
        veh_rows += vehicles
        np.savez_compressed(out / "lidar" / f"{img_id}.npz",
                            u=u.astype(np.int16), v=v.astype(np.int16), z=z.astype(np.float32))

    pd.DataFrame(img_rows).to_csv(out / "images.csv", index=False)
    pd.DataFrame(veh_rows).to_csv(out / "vehicles.csv", index=False)
    print(f"{len(img_rows)} images, {len(veh_rows)} vehicles -> {out}")


if __name__ == "__main__":
    main()
