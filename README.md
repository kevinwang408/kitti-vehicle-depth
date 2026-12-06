# Monocular Vehicle Distance on KITTI: DA3 vs. single-view metric depth models

Compares three pretrained monocular metric-depth models (inference only, no training)
for vehicle distance estimation:

| key | model |
|---|---|
| `da3_metric` | Depth Anything 3 – DA3METRIC-LARGE (original proposal, baseline) |
| `dav2_metric_outdoor` | Depth Anything V2 Metric Outdoor Large |
| `metric3d_v2` | Metric3D v2 ViT-Large |

Ground truth comes from the **KITTI Object (3D)** training split: official 2D boxes
plus projected Velodyne LiDAR, so **no manual annotation**. A vehicle's GT distance is
the median LiDAR depth inside the central 50% of its box (visible-surface distance,
same region used for the prediction).

## Results (300 images, 805 vehicles, GT boxes, median, MAE in m)

| condition | DA3 | DAv2 | Metric3D v2 |
|---|---|---|---|
| clean | 2.64 | 2.81 | **1.13** |
| brightness 0.5 | 2.74 | 2.84 | **1.12** |
| brightness 0.25 | 2.87 | 2.92 | **1.14** |
| blur σ=2 | 3.04 | 4.12 | **1.16** |
| blur σ=4 | 3.14 | 6.31 | **1.38** |

Full tables are in `outputs/results/`, figures in `outputs/figures/`.
Measured on an RTX 4060 Laptop GPU (8 GB).

## What is in this repo

Included: all code, the 300-image selection and GT vehicle list (`outputs/gt/*.csv`),
detections, result tables, figures, and runtime.

Not included (see `.gitignore`): KITTI data, cached depth maps (~4 GB), projected LiDAR,
YOLO weights, demo videos, logs. Steps 1–3 re-create them.

## Setup

Tested on Windows with Python 3.10 and conda.

```bash
conda create -n da3proj python=3.10 -y
conda activate da3proj
pip install -r requirements.txt
# CUDA build of torch (pick the CUDA index that matches your driver)
pip install --force-reinstall --no-deps torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
# Depth Anything 3, pinned to the commit used here
pip install "git+https://github.com/ByteDance-Seed/depth-anything-3@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
```

Check: `python -c "import torch; print(torch.cuda.is_available())"` must print `True`.

Metric3D v2 is loaded with `torch.hub` from `yvanyin/metric3d`. The first run asks
whether you trust that repository; answer it yourself.

Model weights are cached in `../cache`, next to the project folder (set in `config.py`).

### KITTI data

From the KITTI 3D Object page (left color images, Velodyne, calibration, training labels),
unzip so that you have:

```
data/kitti_object/training/{image_2,label_2,calib,velodyne}
```

Only `training/` is needed. Velodyne is ~29 GB. Step 1 only reads the images it selects
(fixed seed), so a partial copy works if it holds those IDs plus all labels and calib files.
The selected IDs are in `outputs/gt/images.csv`.

For the demo videos (steps 6–7), use a KITTI raw sequence, e.g.
`data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync/image_02/data`, with fx = 721.5377.

### Data used in this run

All KITTI files came from the official KITTI download server.

**KITTI 3D Object Detection, training split (evaluation)**

| Data | Downloaded | Files |
|---|---|---|
| Labels (`label_2`) | full archive `data_object_label_2.zip` (~5.6 MB) | 7,481 |
| Calibration (`calib`) | full archive `data_object_calib.zip` (~27 MB) | 7,481 |
| Left color images (`image_2`) | selected files from `data_object_image_2.zip` | 650 |
| Velodyne LiDAR (`velodyne`) | selected files from `data_object_velodyne.zip` | 650 |

The full image and LiDAR archives are about 41 GB. Only the needed files were read from
them with HTTP range requests, and each file was checked against its CRC. The 650 files
are the first 650 frame IDs after shuffling all labelled IDs with seed 0; step 1 picks
the 300 frames from them. That download script is not part of this repo: downloading the
full archives works the same way.

**KITTI Raw (demo videos only, no metrics)**

| Data | Downloaded | Files |
|---|---|---|
| `2011_09_26_drive_0005_sync.zip` (~646 MB) | full archive | 154 left color images (`image_02`) extracted |
| `2011_09_26_calib.zip` (4 KB) | full archive | `calib_cam_to_cam.txt` extracted |

**Pretrained weights (downloaded automatically on first run)**

| Model | Source |
|---|---|
| DA3-Metric-Large | Hugging Face `depth-anything/DA3METRIC-LARGE` |
| Depth Anything V2 Metric Outdoor Large | Hugging Face `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` |
| Metric3D v2 ViT-Large | GitHub `yvanyin/metric3d` (torch.hub), weights from Hugging Face `JUGGHM/Metric3D` |
| YOLO11x | Ultralytics (`yolo11x.pt`) |

Only 650 candidate frames were downloaded, so a different seed, or a much larger
`N_IMAGES`, needs more images and LiDAR scans.

**Citation and license.** KITTI is licensed CC BY-NC-SA 3.0. Please cite:
A. Geiger, P. Lenz, R. Urtasun, "Are we ready for Autonomous Driving? The KITTI Vision
Benchmark Suite", CVPR 2012; and for KITTI Raw, A. Geiger, P. Lenz, C. Stiller,
R. Urtasun, "Vision meets Robotics: The KITTI Dataset", IJRR 2013.

## Run

| step | command | device | what it does |
|---|---|---|---|
| 1 | `python step1_select_and_gt.py` | CPU | picks 300 images, builds GT vehicles + LiDAR |
| 2 | `python step2_run_depth.py` | GPU | 3 models × 5 conditions, caches depth maps (~4 GB), runtime/memory |
| 3 | `python step3_run_detector.py` | GPU | YOLO11x on all images × conditions |
| 4 | `python step4_evaluate.py` | CPU | all metrics + summary tables |
| 5 | `python step5_plots.py` | CPU | report figures + failure cases |
| – | `python viz_compare.py` | CPU | side-by-side scenes (10/50/90th error percentile) + blur figure |
| – | `python analyze_occlusion.py` | CPU | error by occlusion level, suspicious GT |
| 6 | `python step6_demo_video.py --frames ... --fx 721.5377 --model metric3d_v2` | GPU | one-model demo video |
| 7 | `python step7_compare_video.py --frames ... --fx 721.5377` | GPU | all models in one video |

Step 2 can be run one model at a time (`--models metric3d_v2`) and skips files that
already exist, so delete `outputs/depth/<model>` after changing a model wrapper.

**Check the `[sanity]` line printed by step 2.** The median pred/LiDAR scale should be
close to 1.0 (here: DA3 0.920, DAv2 1.063, Metric3D 0.990). If a model shows ~0.4 or
~2.5, its focal-length conversion is wrong. Fix that before running anything else.

### Adding another model

Add a class with `__init__(self, device)` and `predict(self, rgb, K)` that returns metric
depth (meters, original resolution) to `depth_models.py`, register it in `REGISTRY`,
add its key to `MODELS` in `config.py`, and add a color and label in `step5_plots.py`.
Then run step 2 for that model only, then steps 4–5.

## Outputs

```
outputs/gt/images.csv, vehicles.csv        selected images, GT vehicles
outputs/detections.csv                     YOLO boxes
outputs/results/summary_pixel.csv          AbsRel / RMSE / δ1 at LiDAR pixels (+ median-scaled AbsRel)
outputs/results/summary_vehicle_gtbox.csv  vehicle MAE/AbsRel, center vs median, per condition
outputs/results/summary_by_distance.csv    vehicle error by range bin (clean)
outputs/results/summary_pipeline.csv       full pipeline (YOLO boxes): coverage + error
outputs/results/summary_occlusion.csv      error by KITTI occlusion level
outputs/runtime.json                       ms/image, peak GPU memory
outputs/figures/                           report figures, worst cases, comparisons
```

`AbsRel_scaled` is AbsRel after median scaling: if it is much lower than `AbsRel`,
the model gets the scene structure right and only the absolute scale wrong.

## Things to state in the report

- **Training-data overlap**: Metric3D v2 and DAv2-Outdoor both train on synthetic
  Virtual KITTI. Check each paper before calling the results zero-shot.
- **Speed is not directly comparable**: input sizes differ (DA3 504×154, DAv2 1722×518,
  Metric3D 1064×616 with padding), and DA3 runs in bf16 while the others run in FP32.
  Metric3D runs without xformers (see `depth_models.py`).
- GT is sparse LiDAR, so vehicles with <10 LiDAR points in the central region are excluded;
  heavily occluded (>1) or truncated (>0.3) vehicles and boxes shorter than 25 px are excluded too.
  For some partly occluded cars the LiDAR hits the car in front (see `analyze_occlusion.py`).
- Coverage counts only vehicles that passed the GT filter; detector precision is not evaluated.
- KITTI is licensed CC BY-NC-SA 3.0. The figures contain KITTI images.
