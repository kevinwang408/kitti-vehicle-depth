"""All settings in one place. Edit paths here before running anything."""
import os
from pathlib import Path

# model weights live next to the project (D:/EECS442/cache)
_CACHE = Path(__file__).resolve().parent.parent / "cache"
os.environ["HF_HOME"] = str(_CACHE / "huggingface")
os.environ["TORCH_HOME"] = str(_CACHE / "torch")

# KITTI Object Detection (3D) *training* split. Must contain:
#   image_2/  label_2/  calib/  velodyne/
KITTI_ROOT = Path("data/kitti_object/training")
OUT = Path("outputs")

# ---- image selection ----
N_IMAGES = 300          # eval images (random, fixed seed)
SEED = 0

# ---- ground-truth vehicle filtering ----
VEHICLE_TYPES = {"Car", "Van", "Truck"}
MAX_OCCLUDED = 1        # KITTI: 0 = fully visible, 1 = partly occluded
MAX_TRUNCATED = 0.3
MIN_BOX_HEIGHT = 25     # px (KITTI "moderate" uses 25)
MIN_LIDAR_PTS = 10      # LiDAR points needed inside the central box region
CENTRAL_FRAC = 0.5      # central region = middle 50% of box width & height
MAX_DEPTH = 80.0        # m, standard KITTI cap

# ---- depth models to compare ----
MODELS = ["da3_metric", "dav2_metric_outdoor", "metric3d_v2"]

# ---- image degradations (same images, geometry unchanged) ----
CONDITIONS = {
    "clean":      None,
    "bright0.5":  ("bright", 0.5),
    "bright0.25": ("bright", 0.25),
    "blur2":      ("blur", 2.0),
    "blur4":      ("blur", 4.0),
}

# ---- detector ----
YOLO_WEIGHTS = "yolo11x.pt"      # auto-downloaded by ultralytics
YOLO_CLASSES = [2, 5, 7]         # COCO: car, bus, truck
YOLO_CONF = 0.25
IOU_MATCH = 0.5                  # pred box <-> GT box match threshold

# ---- analysis ----
DIST_BINS = [0, 10, 20, 40, 80]  # m
