"""Step 2: run every depth model on every image x condition, cache to disk (GPU).

  outputs/depth/<model>/<condition>/<img_id>.npy   float16, meters, original resolution
  outputs/runtime.json                               ms/image + peak GPU memory per model

Re-running skips files that already exist, so it is safe to interrupt.
Usage:  python step2_run_depth.py [--models da3_metric ...]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

import config as C
import depth_models
from degrade import apply, load_rgb


def sanity_check(name, ids):
    """Median(pred / LiDAR) on clean images. Should be close to 1.0 —
    if it is ~0.4 or ~2.5, the focal-length conversion is wrong."""
    ratios = []
    for img_id in ids[:20]:
        d = np.load(C.OUT / "depth" / name / "clean" / f"{img_id}.npy").astype(np.float32)
        g = np.load(C.OUT / "gt" / "lidar" / f"{img_id}.npz")
        m = g["z"] <= C.MAX_DEPTH
        ratios.append(np.median(d[g["v"][m], g["u"][m]] / g["z"][m]))
    print(f"  [sanity] {name}: median pred/LiDAR scale = {np.median(ratios):.3f} (want ~1.0)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.MODELS)
    args = ap.parse_args()

    imgs = pd.read_csv(C.OUT / "gt" / "images.csv", dtype={"img_id": str})
    rt_path = C.OUT / "runtime.json"
    runtime = json.load(open(rt_path)) if rt_path.exists() else {}

    for name in args.models:
        print(f"== {name}")
        torch.cuda.reset_peak_memory_stats()
        model = depth_models.build(name, "cuda")
        times = []
        for cond_name, cond in C.CONDITIONS.items():
            d_out = C.OUT / "depth" / name / cond_name
            d_out.mkdir(parents=True, exist_ok=True)
            for r in imgs.itertuples():
                f = d_out / f"{r.img_id}.npy"
                if f.exists():
                    continue
                rgb = apply(load_rgb(C.KITTI_ROOT / "image_2" / f"{r.img_id}.png"), cond)
                K = np.array([[r.fx, 0, r.cx], [0, r.fy, r.cy], [0, 0, 1]])
                torch.cuda.synchronize(); t = time.perf_counter()
                d = model.predict(rgb, K)
                torch.cuda.synchronize(); times.append(time.perf_counter() - t)
                np.save(f, d.astype(np.float16))
            print(f"  {cond_name} done")
        if times:
            runtime[name] = {"ms_per_image": 1000 * float(np.median(times[3:] or times)),
                             "peak_gpu_mem_GB": torch.cuda.max_memory_allocated() / 1e9}
            json.dump(runtime, open(rt_path, "w"), indent=2)
        sanity_check(name, list(imgs.img_id))
        del model
        torch.cuda.empty_cache()
    print(json.dumps(runtime, indent=2))


if __name__ == "__main__":
    main()
