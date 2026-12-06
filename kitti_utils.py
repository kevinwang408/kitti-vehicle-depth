"""KITTI Object reading, LiDAR projection, and box helpers (numpy only)."""
import numpy as np


def read_calib(path):
    calib = {}
    for line in open(path):
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        calib[key.strip()] = np.array([float(x) for x in val.split()])
    P2 = calib["P2"].reshape(3, 4)
    R0 = calib["R0_rect"].reshape(3, 3)
    Tr = calib["Tr_velo_to_cam"].reshape(3, 4)
    return {"P2": P2, "R0": R0, "Tr": Tr}


def read_labels(path):
    objs = []
    for line in open(path):
        f = line.split()
        if not f:
            continue
        objs.append({
            "type": f[0],
            "truncated": float(f[1]),
            "occluded": int(float(f[2])),
            "box": np.array([float(x) for x in f[4:8]]),   # x1 y1 x2 y2
            "loc": np.array([float(x) for x in f[11:14]]),  # x y z (camera coords, m)
        })
    return objs


def read_velodyne(path):
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]


def project_lidar(velo, calib, H, W):
    """Project LiDAR into image_2. Returns int u, v and float depth z (m),
    keeping only the nearest point per pixel."""
    n = velo.shape[0]
    pts = np.hstack([velo, np.ones((n, 1))])                  # N x 4
    cam = calib["R0"] @ (calib["Tr"] @ pts.T)                  # 3 x N, rectified cam
    cam = np.vstack([cam, np.ones((1, n))])
    img = calib["P2"] @ cam                                    # 3 x N
    z = img[2]
    keep = z > 0.1
    u = np.round(img[0, keep] / z[keep]).astype(int)
    v = np.round(img[1, keep] / z[keep]).astype(int)
    z = z[keep]
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[inb], v[inb], z[inb]
    # nearest point wins per pixel
    order = np.argsort(-z)
    u, v, z = u[order], v[order], z[order]
    sparse = np.zeros((H, W), np.float32)
    sparse[v, u] = z
    vv, uu = np.nonzero(sparse)
    return uu, vv, sparse[vv, uu]


def sparse_map(u, v, z, H, W):
    m = np.zeros((H, W), np.float32)
    m[v, u] = z
    return m


def central_region(box, frac, H, W):
    """Integer slice bounds of the central `frac` part of a box."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * frac / 2, (y2 - y1) * frac / 2
    a = int(np.clip(np.floor(cx - hw), 0, W - 1))
    b = int(np.clip(np.ceil(cx + hw), a + 1, W))
    c = int(np.clip(np.floor(cy - hh), 0, H - 1))
    d = int(np.clip(np.ceil(cy + hh), c + 1, H))
    return c, d, a, b   # rows c:d, cols a:b


def box_center(box, H, W):
    x1, y1, x2, y2 = box
    cx = int(np.clip(round((x1 + x2) / 2), 0, W - 1))
    cy = int(np.clip(round((y1 + y2) / 2), 0, H - 1))
    return cy, cx


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def greedy_match(gt_boxes, pred_boxes, pred_scores, thr):
    """Return dict gt_index -> pred_index (highest-score predictions first)."""
    match, used = {}, set()
    for pi in np.argsort(-np.asarray(pred_scores)):
        best, best_iou = None, thr
        for gi, g in enumerate(gt_boxes):
            if gi in match:
                continue
            o = iou(g, pred_boxes[pi])
            if o >= best_iou:
                best, best_iou = gi, o
        if best is not None and pi not in used:
            match[best] = pi
            used.add(pi)
    return match
