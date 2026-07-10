# flow2depth

Monocular **video depth estimation by fusing flow-to-depth proposals** on the
KITTI benchmark, after Xie et al., *"Video Depth Estimation by Fusing
Flow-to-Depth Proposals"*. For each target frame the pipeline picks one past and
one future source frame, estimates dense optical flow to each, **triangulates a
per-pixel depth proposal** from the known relative pose, and hands the stacked
proposals to a small **CNN that fuses them into a single dense metric depth
map**. It ships an interactive viewer to watch the pipeline frame by frame and a
headless evaluator that scores the network against KITTI ground truth.

The learned fusion is the point: classical inverse-variance fusion of the two
proposals is sparse and noisy, whereas the CNN produces a **fully dense** map and
roughly **halves** the depth error (see [Results](#results)).

## How it works

```
          target frame  t
                 |
   source t-a ---+--- source t+b        (adaptive: nearest frame each direction
        \        |        /              whose camera baseline > 0.8 m)
      RAFT flow  |   RAFT flow
         \       |       /
   triangulate   |   triangulate         depth Z = f(flow, relative pose)
     proposal_1  |   proposal_2          + analytic uncertainty sigma_Z/Z
          \      |      /                + forward-backward consistency
           \     |     /
        +----------------+
        | fusion CNN (U- |               9-channel input per pixel:
        | Net, ~31.6M)   |                 RGB(3) + per source[ disp, sigma_Z-trust, FB ]
        +----------------+
                 |
        dense metric depth (4-scale disparity, min_depth 0.5 m .. max 120 m)
```

Relative pose comes from **ground-truth / OXTS poses** by default (metric scale),
or can be **estimated from the flow itself** via a RANSAC essential matrix
(rotation + translation direction; magnitude rescaled to the reference) --
`pose_source = "essential"` -- giving a fully image-derived depth up to scale. An
optional flow-reprojection pose *refinement* step is included (it is off by
default; on already-good poses it tends to hurt -- see [Notes](#notes)).

## Two entry points

| Script | Purpose |
|--------|---------|
| `python online_viewer.py --config configs/default.toml` | **Interactive viewer** -- step through frames, watch flow -> proposal -> fusion, inspect depth/uncertainty/agreement panels and compare against projected LiDAR by eye. |
| `python evaluate_kitti.py --config configs/default.toml` | **Headless evaluator** -- run the full online pipeline over a sequence, write a small CSV of depth metrics + timings, optionally an mp4 of the colorized depth. |

Both read `configs/default.toml`; CLI flags override individual values.

## Repository layout

```
online_viewer.py        interactive viewer + FlowDepthEngine (the online pipeline)   (entry 1)
evaluate_kitti.py        headless evaluator -> per_frame.csv / summary.csv / depth.mp4 (entry 2)
build_dataset.py         dump per-frame proposals for training (adaptive source selection)
train_fusion.py          train the fusion CNN on the dumped proposals
metrics.py               KITTI depth metrics (AbsRel, SqRel, RMS, delta<1.25^i)
kitti_io.py              KITTI odometry/raw I/O, source selection, LiDAR projection
config_io.py             TOML config loading (CLI > config > default layering)
dense_flow.py            Farneback/DIS flow + forward-backward consistency
raft_flow.py             RAFT optical-flow estimator (torchvision weights)
flow_to_depth.py         triangulation: flow + relative pose -> depth + confidence + parallax
pose_init.py             essential-matrix relative pose from flow (RANSAC)
pose_refinement.py       flow-reprojection pose refinement (Adam / L-BFGS-B)
oxts_poses.py            raw KITTI OXTS (GPS/IMU) -> camera poses
fusion_net.py            the fusion CNN (encoder-decoder, multi-scale disparity)
fusion_dataset.py        proposal dataset + assemble_channels (the shared net-input builder)
gt_depth.py              KITTI dense annotated GT loading + cross-camera transfer
scripts/                 research/ablation scripts (eval_fusion, eval_pose_ablation)
tests/                   synthetic-geometry sanity check
configs/default.toml     unified config (data paths + pipeline params)
```

## Installation

Python 3.11+ (the config loader uses the stdlib `tomllib`).

```bash
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended: RAFT flow is the pipeline's cost centre and is
slow on CPU. The fusion CNN itself runs in ~17 ms/frame on an RTX 3060 Laptop.

## Trained weights

The fusion weights are **not** tracked in git (121 MB). Download `ours_best.pt`
from the repository's [latest Release](https://github.com/memreren/flow2depth/releases/latest)
and place it at `weights/ours_best.pt` -- the path `configs/default.toml` expects:

```
flow2depth/
  weights/ours_best.pt      <- downloaded release asset
  configs/default.toml
  evaluate_kitti.py
```

Then `python evaluate_kitti.py --config configs/default.toml` finds it with no
extra flags (or point anywhere with `--weights /path/to/ours_best.pt`). To
regenerate the checkpoint from scratch instead, see [Training](#training).

## Data setup

KITTI data is **not** included (it is gitignored). Point `configs/default.toml` at
your local copy. The shipped `[sequence]` block is raw drive
`2011_09_30_drive_0016` (= odometry seq04), color camera `image_02`:

```toml
[sequence]
img_dir      = "data/2011_09_30_drive_0016_sync/image_02/data"
calib        = "data/data_odometry_gray/dataset/sequences/04/calib.txt"
poses        = "data/data_odometry_poses/dataset/poses/04.txt"
image_digits = 10
cam    = "P0"          # intrinsic K = P0[:3,:3]
camera = "02"          # image_02 -> drives the cam0->cam2 pose conjugation

[gt]
gt_source    = "annotated"
gt_depth_dir = "data/data_depth_annotated/val/2011_09_30_drive_0016_sync/proj_depth/groundtruth"
gt_camera    = "02"
```

You need, for a given drive:

- the raw **`image_02`** frames (the network was trained on the color camera),
- **relative pose**: KITTI odometry **poses** + **calib** (metric scale), or, for a
  non-odometry raw drive, the raw **OXTS** stream + day calibration
  (`pose_source = "oxts"`; an example block is commented in the config),
- KITTI dense **annotated depth** (`data_depth_annotated`, image_02/03 only) for
  the metrics -- optional; omit `gt_depth_dir` to run inference/video only,
- optionally the **Velodyne** scans for the viewer's LiDAR comparison window.

## Headless evaluation

`evaluate_kitti.py` runs the same online pipeline the viewer uses (RAFT flow ->
two-source proposals -> fusion CNN) for every target frame, scores the dense
network depth against the annotated GT, and writes to `--output-root`:

- `per_frame.csv` -- one row per frame:
  `frame, src_back, src_fwd, baseline_m, n_gt, abs_rel, sq_rel, rms, log_rms, d1, pose_fallback, ms_flow, ms_net, ms_total`
- `summary.csv` -- one run-level row: mean **and median** AbsRel, mean of the other
  metrics, mean ms/frame, frame coverage, essential-pose fallback rate
- `config.json` -- the resolved run configuration
- `depth.mp4` -- only with `--save-video`: the colorized network depth (add
  `--video-rgb` to stack the RGB frame above it)

```bash
# Metrics only (first 250 frames)
python evaluate_kitti.py --config configs/default.toml \
    --num-frames 250 --output-root outputs/eval_seq04

# Metrics + depth video (RGB stacked above depth)
python evaluate_kitti.py --config configs/default.toml \
    --num-frames 250 --save-video --video-rgb --output-root outputs/eval_seq04

# Image-derived poses (essential matrix from flow) instead of GT poses
python evaluate_kitti.py --config configs/default.toml \
    --num-frames 250 --output-root outputs/eval_seq04_essential \
    --weights weights/ours_best.pt
```

### Metrics reported

Per image, over pixels with valid GT (`0 < Z_gt < cap`, default cap 80 m), then
averaged across images:

- **abs_rel / sq_rel** -- mean `|Z-Z_gt|/Z_gt` and `(Z-Z_gt)^2/Z_gt`.
- **rms / log_rms** -- root-mean-square depth and log-depth error.
- **d1 / d2 / d3** -- fraction of pixels with `max(Z/Z_gt, Z_gt/Z) < 1.25^i`.
- **abs_rel_med** (summary) -- median per-image AbsRel; robust to a few hard frames.
- **ms_flow / ms_net / ms_total** -- per-frame timing split (flow vs CNN vs total).
- **pose_fallback** -- 1 if the essential-matrix pose failed and the reference pose
  was used for that frame (only meaningful with `pose_source = "essential"`).

## Interactive viewer

```bash
python online_viewer.py --config configs/default.toml --start 18
```

Two OpenCV windows: a main canvas (depth proposal / fusion + a text dashboard) and
a projected-LiDAR window for eyeballing accuracy. Press `N` (shift + n) to switch on network
fusion (needs the weights).

| Key | Action |
|-----|--------|
| `n` / `d` / `->` | next frame (computes if not cached) |
| `b` / `a` / `<-` | previous frame (from cache) |
| `F` | toggle classical multi-source fusion |
| `N` | toggle **network** fusion (the trained CNN) |
| `o` | cycle pose source (gt / oxts / essential) |
| `e` | refine current frame's pose(s) now |
| `R` | toggle auto-refine for new frames |
| `t` | toggle before / after refinement |
| `f` | dim forward-backward-inconsistent pixels |
| `g` | highlight negative / invalid depth |
| `c` | toggle confidence colormap |
| `P` / `u` | parallax panel / uncertainty panel |
| `m` | trusted-depth mask |
| `s` | screenshot | `h` help | `q` / `Esc` quit |
| click (main / lidar) | inspect that pixel / nearest LiDAR point |

## Training

The CNN is trained on **pre-dumped proposals** so training is not bottlenecked on
RAFT. Two steps:

```bash
# 1. Dump per-frame proposals for all drives named in the dataset config
#    (adaptive source selection, one past + one future source per frame).
python build_dataset.py --config configs/fusion_dataset.toml

# 2. Train the fusion CNN on the dump (batch 4 fits ~6 GB; see --help).
python train_fusion.py --variant ours --epochs 30
```

`build_dataset.py` writes proposals + GT per drive and a `manifest.json`;
`train_fusion.py` reads the manifest, crops mixed-resolution drives to a common
size for batching, and checkpoints the best-val model to `outputs/fusion/`. The
ablation scripts under `scripts/` reproduce the classical-baseline and
pose-ladder comparisons from that manifest.

## Results

Dense-GT AbsRel on three held-out drives of increasing distribution shift, 80 m
cap. The fusion network roughly halves AbsRel versus classical inverse-variance
fusion at every level of shift, while producing a fully dense map:

| Drive | Classical fusion | **Fusion CNN** |
|-------|:----------------:|:--------------:|
| in-day (0016)        | 0.093 | **0.038** |
| new scene (10_03_0027) | 0.099 | **0.059** |
| unseen day (09_26_0022) | 0.136 | **0.079** |

CNN inference is ~17 ms/frame (RTX 3060 Laptop, 370x1226); the pipeline is
otherwise dominated by the RAFT flow pass. Flow-estimated (essential-matrix) poses
match the GT/OXTS reference within noise.

## Configuration

`configs/default.toml` groups keys into cosmetic sections (`[sequence]`, `[flow]`,
`[raft]`, `[net]`, `[pose]`, ...); only the leaf keys matter and each maps to a CLI
flag. Precedence is **CLI flag > config file > built-in default**. Pass `--config`
more than once to layer files (later overrides earlier). Uncomment exactly one
`[sequence]` block.

## Notes

- **Scale.** Depth is metric because the relative-pose translation magnitude comes
  from GT/OXTS poses. Estimated (essential) poses recover rotation and translation
  *direction* from the flow; the magnitude is rescaled to the reference (monocular
  vision cannot recover absolute scale on its own).
- **Refinement hurts here.** Flow-reprojection pose refinement is included for
  completeness but consistently degrades accuracy on KITTI, because the initial
  GT/OXTS/essential pose is already near-optimal and the optimizer only adds noise.
  It is off by default.
- **First frame is slow.** The first evaluated frame includes RAFT/CUDA warm-up
  (cuDNN autotune); steady-state timing is reached from the second frame on.
- The fusion CNN was trained on the **color camera (image_02)** with **RAFT** flow.
  Evaluate on `image_02` with `flow_method = "raft"` for in-distribution inputs.
