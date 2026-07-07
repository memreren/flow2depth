#!/usr/bin/env python3
r"""
Online flow-to-depth proposal viewer for KITTI (Xie et al., Sec. III-A/III-B).

Unlike viewer.py (which scrubs a precomputed cache), this computes proposals
*online* as you step through frames, so you can watch the flow -> depth ->
(optional) pose-refinement pipeline frame by frame and see where time goes.

Two OpenCV windows, mirroring the sparse_depth/sift_lk inspection setup:

  MAIN window  (one canvas):
      top    = depth proposal      (JET, near=warm/red, far=cool/blue)
      bottom = confidence map      (gray; dark = low confidence)
      right  = text dashboard (indices, baseline, timings, refine deltas)
  LIDAR window:
      projected Velodyne depth for the current target frame (click for Z)

Refinement is OPT-IN per frame because it is the slow step on CPU. Step through
fast with Farneback + GT pose; press 'e' to refine the current frame, or 'R' to
auto-refine every newly computed frame.

Controls
--------
  n / d / right : next target frame   (computes if not cached)
  b / a / left  : previous frame      (from local LRU cache)
  e             : refine CURRENT frame now (compute AFTER-refinement maps)
  R             : toggle auto-refine for newly computed frames
  t             : toggle BEFORE <-> AFTER refinement display
  f             : toggle dimming of FB-inconsistent pixels on the depth panel
  g             : toggle highlight of negative/invalid depth (magenta)
  c             : toggle confidence colormap (gray <-> viridis)
  click (main)  : inspect that pixel (depth/conf/err both states + nearest LiDAR)
  click (lidar) : inspect nearest projected LiDAR point
  s             : save screenshot
  h             : print controls
  q / ESC       : quit

Run (from repo root, inside cv-env):
  conda run -n cv-env python flow2depth/online_viewer.py --config configs/flow2depth_seq04.toml
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

# --- path setup so this runs from any cwd -------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)          # repo-root modules (bare imports)

import kitti_io as kio                                   # noqa: E402
from dense_flow import compute_flow_with_fb, fb_consistency_mask, raw_flow  # noqa: E402
from flow_to_depth import flow_to_depth, parallax_map    # noqa: E402
from pose_refinement import refine_pose_adam, refine_pose_lbfgsb  # noqa: E402
from fusion_dataset import assemble_channels             # noqa: E402  (shared net-input builder)
from pose_init import estimate_pose_essential            # noqa: E402

from config_io import load_argparse_defaults              # noqa: E402
from kitti_io import (                                     # noqa: E402  (LiDAR/raw-calib loaders)
    load_odometry_lidar_projection,
    load_raw_kitti_cam_calib,
    load_raw_kitti_velo_to_cam,
    load_velodyne_bin,
    project_velodyne_to_image,
    read_kitti_calib_file,
)


MAIN_WINDOW = "flow2depth online - KITTI"
LIDAR_WINDOW = "Projected LiDAR depth - KITTI"

# OpenCV BGR colors
CLR_WHITE = (235, 235, 235)
CLR_CYAN = (255, 220, 0)
CLR_YELLOW = (0, 220, 255)
CLR_GREEN = (60, 230, 60)
CLR_RED = (40, 40, 255)
CLR_MAGENTA = (255, 0, 255)
CLR_LIME = (60, 255, 60)


# ============================================================
# Config
# ============================================================

@dataclass
class Config:
    # paths
    img_dir: Path = Path("data/2011_09_30_drive_0016_sync/image_00/data")
    calib: Path = Path("data/sequences/04/calib.txt")
    poses: Path = Path("data/data_odometry_poses/dataset/poses/04.txt")
    image_digits: int = 10
    cam: str = "P0"
    # lidar
    velodyne_dir: Optional[Path] = None
    lidar_digits: Optional[int] = None
    calib_velo_to_cam: Optional[Path] = None
    calib_cam_to_cam: Optional[Path] = None
    calib_imu_to_velo: Optional[Path] = None  # day calib for the imu->velo->cam OXTS chain
    oxts_dir: Optional[Path] = None           # KITTI raw oxts/ dir -> enables pose_source="oxts"
    camera: str = "00"
    min_lidar_depth: float = 1.0
    max_lidar_depth: float = 80.0
    max_lidar_vis_points: int = 12000
    lidar_radius_px: float = 5.0
    lidar_click_radius: float = 2.5
    # ground truth source for the comparison window + metrics:
    #   "velodyne"  -> project a single LiDAR scan onto the working camera (sparse)
    #   "annotated" -> KITTI dense GT (image_02/03 only); reprojected to the working
    #                  camera when gt_camera != camera (cam0 case). 16-bit PNG /256.
    gt_source: str = "velodyne"
    gt_depth_dir: Optional[Path] = None      # .../<drive>/proj_depth/groundtruth
    gt_camera: Optional[str] = None          # camera the annotated GT is for (default = `camera`)
    annotated_frame_offset: int = 0          # gt_frame = work_frame + offset (raw vs odometry idx)
    # run range
    start: int = 0
    end_frame: Optional[int] = None
    # source selection (paper Sec IV-A)
    baseline_thresh: float = 0.8
    max_lookback: int = 20
    # how the SINGLE-source view picks its source frame:
    #   "baseline" -> smallest backward k with translation > baseline_thresh (paper).
    #   "gaps"     -> use source_gaps directly. GAP convention, same as fusion_gaps:
    #                 +1 = t-1 (backward), -1 = t+1 (forward); source = target - gap.
    # In "gaps" mode the , and . keys cycle which gap is active (to tune sigma_flow per
    # source pair). This selection also drives which pair the essential-pose view shows.
    source_method: str = "baseline"
    source_gaps: tuple = (1,)
    # flow
    flow_method: str = "farneback"     # farneback | dis | raft
    fb_thresh: float = 1.5
    dis_preset: str = "medium"         # ultrafast | fast | medium (DIS only)
    raft_weights: str = "kitti"        # kitti | sintel | things
    raft_num_updates: int = 12
    raft_scale: float = 1.0            # <1.0 runs RAFT at reduced res (faster on CPU)
    raft_color: bool = True            # feed RAFT real RGB (image_02) vs tripled gray
    # depth / confidence
    sigma: float = 20.0
    min_depth: float = 1.0
    max_depth: float = 80.0
    # parallax (triangulation conditioning)
    parallax_gate_deg: float = 1.0     # below this, depth is treated as unreliable
    parallax_vis_max_deg: float = 3.0  # color-scale top for the parallax panel
    metrics_use_fb_gate: bool = True   # include FB in the "output" trusted set for metrics
    # depth uncertainty: sigma_Z/Z = sigma_flow / (fx * parallax_rad)
    sigma_flow_px: float = 0.5         # assumed optical-flow noise (px); the model's one input
    unc_vis_max: float = 0.30          # color-scale top for the uncertainty panel (fraction)
    unc_gate: float = 0.10             # trusted-output threshold: keep depths predicted < this
    # refinement
    refine_backend: str = "adam"       # adam | lbfgsb
    refine_iters: int = 50
    refine_lr: float = 5e-3
    refine_maxiter: int = 100
    refine_subsample: int = 4000   # optimize the pose on this many sampled pixels (0 = all)
    auto_refine: bool = False
    # pose source: "gt" (read poses.txt), "oxts" (raw GPS/IMU poses, needs oxts_dir +
    # calib_imu_to_velo), or "essential" (RANSAC E from flow, scaled to GT |t|). Toggle live with 'o'.
    pose_source: str = "gt"
    # Frozen-at-init gating of the refinement objective's support (computed once
    # from the initial pose, then held fixed during optimization).
    refine_use_fb_gate: bool = True        # require FB-consistency (pose-independent)
    refine_depth_gate: bool = True         # require depth in [min_depth, max_depth] at init
    refine_use_parallax_gate: bool = True  # require parallax >= parallax_gate_deg at init
    device: str = "auto"                   # auto | cpu | cuda
    # viewer
    resize: float = 1.0
    side_panel_width: int = 380
    mouse_coordinate_mode: str = "raw"  # raw | resize
    inspect_radius: float = 12.0
    cache_size: int = 30
    flow_cache_size: int = 8        # edge cache: how many frame-pair flows to keep
    output_root: Path = Path("outputs/flow2depth_online")
    # multi-source fusion (inverse-variance, weighted by 1/sigma_Z^2)
    fusion: bool = False                       # start in fusion mode
    fusion_method: str = "ivw"                 # "ivw" (inverse-variance) | "select" (best-conditioned source)
    fusion_gaps: tuple = (1, 2)                # source frames = t - each gap
    fusion_sigma_flow: tuple = ()              # per-gap sigma_flow (px); empty -> global for all
    fusion_min_baseline: float = 0.3           # skip a source if baseline below this (m)
    fusion_chi2_tau: float = 3.0               # disagreement: flag if |Z_i-Zf|/sigma_i > tau
    # learned depth-fusion network (the trained CNN) -- enables the 'N' network-fusion mode
    fusion_net_ckpt: Optional[Path] = None     # path to a trained {variant}_best.pt; None disables
    fusion_net_variant: str = "ours"           # fallback if the ckpt doesn't record its variant


# ============================================================
# Per-frame result
# ============================================================

@dataclass
class FrameResult:
    t_idx: int
    s_idx: int
    baseline: float
    flow: np.ndarray            # (H,W,2) target->source
    fb_mask: np.ndarray         # (H,W) bool
    depth_before: np.ndarray
    conf_before: np.ndarray
    err_before: np.ndarray
    parallax_before: np.ndarray
    R_before: np.ndarray
    t_before: np.ndarray
    timings: Dict[str, float] = field(default_factory=dict)
    refined: bool = False
    depth_after: Optional[np.ndarray] = None
    conf_after: Optional[np.ndarray] = None
    err_after: Optional[np.ndarray] = None
    parallax_after: Optional[np.ndarray] = None
    R_after: Optional[np.ndarray] = None
    t_after: Optional[np.ndarray] = None
    # fusion (multi-source) extras; set only when fused=True
    fused: bool = False
    fused_src: Optional[list] = None        # source frame indices that contributed
    n_sources_map: Optional[np.ndarray] = None   # (H,W) #sources valid per pixel
    disagreement_map: Optional[np.ndarray] = None  # (H,W) max normalized residual
    pose_info: Optional[list] = None        # per-source essential-pose diagnostic (or [None])
    fused_refine_info: Optional[list] = None  # per-source refine diagnostic when fused+refined


# ============================================================
# Small geometry helpers (numpy) for the dashboard
# ============================================================

def _rot_angle_deg(R: np.ndarray) -> float:
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def _rel_rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return _rot_angle_deg(Ra @ Rb.T)


def _vec_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a) + 1e-9)
    bn = b / (np.linalg.norm(b) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(an @ bn, -1.0, 1.0))))


def uncertainty_rel(parallax_deg, fx, sigma_flow_px):
    """Predicted RELATIVE depth uncertainty sigma_Z/Z = sigma_flow / (fx * beta_rad)."""
    beta = np.deg2rad(np.maximum(parallax_deg, 0.0))
    return sigma_flow_px / (fx * beta + 1e-9)


def parallax_from_unc(unc_rel, fx, sigma_flow_px):
    """Inverse of uncertainty_rel: the parallax (deg) that reproduces a given
    relative uncertainty. Lets a FUSED uncertainty be stored as an 'effective
    parallax', so the entire existing uncertainty/gate/metric/calibration pipeline
    (which reads the parallax map) works on fused results with zero changes."""
    beta_rad = sigma_flow_px / (fx * np.maximum(unc_rel, 1e-12))
    return np.rad2deg(beta_rad)


# ============================================================
# Compute engine
# ============================================================

class FlowDepthEngine:
    """Owns intrinsics/poses and produces FrameResults on demand."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        if cfg.device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif cfg.device == "auto" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        if self.device.type == "cuda":
            # RAFT runs on fixed-size inputs per sequence; let cuDNN autotune.
            torch.backends.cudnn.benchmark = True

        # Intrinsic K normally comes from the odometry calib. A raw drive with no odometry
        # correspondence (e.g. a 09_26/09_28 test drive) has no odometry calib/poses -> fall
        # back to the raw day calib (P_rect_<camera>) + OXTS poses. Guarded so the odometry
        # path is unchanged.
        self._has_odom_calib = cfg.calib is not None and Path(str(cfg.calib)).exists()
        if self._has_odom_calib:
            self.K = kio.load_calib_K(str(cfg.calib), cam=cfg.cam).to(self.device)
        else:
            P_rect, _ = load_raw_kitti_cam_calib(Path(cfg.calib_cam_to_cam), camera=cfg.camera)
            self.K = torch.as_tensor(P_rect[:3, :3], dtype=torch.float32, device=self.device)
        # cam0 -> working-camera optical-centre offset in the rectified cam0 frame (R0),
        # used to conjugate the GT (cam0) relative pose into the working camera's frame.
        # Zero for cam0; ~6cm for cam2. See notes/kitti-calibration.md S7.
        self.cam_center = self._compute_cam_center()
        self._poses_gt = (kio.load_poses(str(cfg.poses)).to(self.device)
                          if (cfg.poses is not None and Path(str(cfg.poses)).exists()) else None)
        self._poses_oxts = None
        if cfg.oxts_dir is not None and cfg.calib_imu_to_velo is not None:
            from oxts_poses import load_oxts_poses
            self._poses_oxts = load_oxts_poses(
                str(cfg.oxts_dir), str(cfg.calib_imu_to_velo),
                str(cfg.calib_velo_to_cam), str(cfg.calib_cam_to_cam)).to(self.device)
            gt_n = self._poses_gt.shape[0] if self._poses_gt is not None else 0
            print(f"[oxts] loaded {self._poses_oxts.shape[0]} OXTS poses "
                  f"(odometry poses.txt has {gt_n})", flush=True)
        self._apply_pose_source(cfg.pose_source)
        self._last_refine_active = None     # (n_active, n_total, gate_desc) of last refine
        # Edge cache: unordered frame pair (a,b) a<b -> (flow_{a->b}, flow_{b->a}).
        # Flow is the expensive, target-independent part; cache it once per edge and
        # recompute the cheap FB/pose/depth per target. Big win when sources overlap
        # across steps (e.g. forward+backward gaps [1,-1]).
        self._flow_cache: "OrderedDict[tuple, tuple]" = OrderedDict()

        # flow backend (lazy: only import/load RAFT if requested)
        self._raft = None
        if cfg.flow_method == "raft":
            from raft_flow import RaftFlowEstimator
            print(f"[flow] loading RAFT ({cfg.raft_weights} weights, "
                  f"updates={cfg.raft_num_updates}, scale={cfg.raft_scale}) on {self.device} ...")
            self._raft = RaftFlowEstimator(
                self.device, weights=cfg.raft_weights,
                num_updates=cfg.raft_num_updates, scale=cfg.raft_scale,
                fb_thresh=cfg.fb_thresh,
            )

        # learned fusion network (lazy: only if a checkpoint is configured)
        self._net = None
        if cfg.fusion_net_ckpt:
            from fusion_net import FusionDepthNet
            state = torch.load(str(cfg.fusion_net_ckpt), map_location=self.device)
            self._net_in_ch = int(state["in_ch"])
            self._net_variant = state.get("variant", cfg.fusion_net_variant)
            per_src = 3 if self._net_variant == "ours" else 2   # ours: disp+trust+fb ; paper: disp+conf
            self._net_nsrc = (self._net_in_ch - 3) // per_src
            self._net = FusionDepthNet(in_ch=self._net_in_ch).to(self.device).eval()
            self._net.load_state_dict(state["net"])
            for p in self._net.parameters():
                p.requires_grad_(False)
            print(f"[net] loaded {cfg.fusion_net_ckpt.name if hasattr(cfg.fusion_net_ckpt,'name') else cfg.fusion_net_ckpt} "
                  f"| variant={self._net_variant} in_ch={self._net_in_ch} n_src={self._net_nsrc} "
                  f"(epoch {state.get('epoch','?')}, val {state.get('val',{}).get('absrel','?')})")
            if cfg.flow_method != "raft":
                print(f"[net][warn] flow_method='{cfg.flow_method}' but the net was trained on RAFT "
                      f"proposals -> set flow_method='raft' so it sees in-distribution inputs.")

    def _get_pair_flow(self, i: int, j: int):
        """Return (flow_{i->j}, flow_{j->i}) for the frame pair, from the edge cache.
        Both directions are computed once and reused; FB is derived per-target later."""
        a, b = (i, j) if i < j else (j, i)
        key = (a, b)
        if key in self._flow_cache:
            self._flow_cache.move_to_end(key)
            f_ab, f_ba = self._flow_cache[key]
        else:
            if self._raft is not None:
                ld = self.load_color if self.cfg.raft_color else self.load_gray
                img_a, img_b = ld(a), ld(b)
                f_ab, f_ba = self._raft.flow(img_a, img_b), self._raft.flow(img_b, img_a)
            else:
                img_a, img_b = self.load_gray(a), self.load_gray(b)
                f_ab = raw_flow(img_a, img_b, self.cfg.flow_method, self.cfg.dis_preset)
                f_ba = raw_flow(img_b, img_a, self.cfg.flow_method, self.cfg.dis_preset)
            self._flow_cache[key] = (f_ab, f_ba)
            while len(self._flow_cache) > self.cfg.flow_cache_size:
                self._flow_cache.popitem(last=False)
        return (f_ab, f_ba) if i < j else (f_ba, f_ab)

    # ---- image loading (configurable digit count) ----
    def load_gray(self, frame: int) -> np.ndarray:
        path = os.path.join(str(self.cfg.img_dir), f"{frame:0{self.cfg.image_digits}d}.png")
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return img.astype(np.float32)

    def load_color(self, frame: int) -> np.ndarray:
        """Load a frame as float32 RGB [0,255], shape (H,W,3). image_02/03 are
        color; the grayscale image_00/01 just come back as 3 equal channels. Used
        as RAFT input (raft_color) since RAFT is trained on RGB, not gray."""
        path = os.path.join(str(self.cfg.img_dir), f"{frame:0{self.cfg.image_digits}d}.png")
        img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)

    def find_source(self, t_idx: int):
        return kio.find_backward_source(
            self.centers, t_idx, self.cfg.baseline_thresh, self.cfg.max_lookback
        )

    def source_from_gap(self, t_idx: int, gap: int):
        """Source frame from a direct gap (gap convention: source = t - gap, so +1=t-1
        backward, -1=t+1 forward). Returns (s_idx, baseline) or (None, 0.0) if out of range."""
        s = t_idx - int(gap)
        if not (0 <= t_idx < self.n_poses) or s < 0 or s >= self.n_poses:
            return None, 0.0          # target or source frame has no pose
        base = float(torch.norm(self.centers[s] - self.centers[t_idx]))
        return s, base

    def adaptive_source(self, t_idx: int, sign: int):
        """Paper-style adaptive source: nearest frame in `sign` direction (+1 backward,
        -1 forward) whose baseline to t exceeds cfg.baseline_thresh, within cfg.max_lookback.
        Returns (s_idx, baseline) or (None, best_seen). Used by the dataset builder so every
        proposal is well-conditioned regardless of vehicle speed (vs a fixed frame gap)."""
        if not (0 <= t_idx < self.n_poses):
            return None, 0.0
        return kio.find_directional_source(self.centers, t_idx, int(sign),
                                           self.cfg.baseline_thresh, self.cfg.max_lookback)

    def _compute_cam_center(self) -> torch.Tensor:
        """Working-camera optical centre c in the rectified cam0 frame (R0):
        c = -K^-1 * P_work[:,3], where P_work is the projection matrix of the camera
        whose image we run on. Zero for cam0 (P0[:,3]=0). Used to map the GT cam0
        relative pose into the working camera's frame (notes/kitti-calibration.md S7)."""
        try:
            if self._has_odom_calib:
                P = kio.load_calib_P(str(self.cfg.calib), cam=f"P{int(self.cfg.camera)}").to(self.device)
            else:   # raw drive: cam-centre from the raw day calib P_rect_<camera>
                P_rect, _ = load_raw_kitti_cam_calib(Path(self.cfg.calib_cam_to_cam), camera=self.cfg.camera)
                P = torch.as_tensor(P_rect, dtype=torch.float32, device=self.device)
        except Exception:
            return torch.zeros(3, device=self.device)
        base = P[:, 3]
        if torch.allclose(base, torch.zeros_like(base)):
            return torch.zeros(3, device=self.device)
        return -(torch.inverse(self.K) @ base)

    def _apply_pose_source(self, src: str):
        """Point self.poses/centers/n_poses at the pose set for `src`. 'oxts' uses the raw
        GPS/IMU poses (if loaded); 'gt' and 'essential' both use the odometry poses.txt as
        their base ('essential' re-estimates R,t from flow but reads |t| scale from these).
        'essential' on a non-odometry drive (no poses.txt) falls back to OXTS as the base."""
        use_oxts = (src == "oxts" and self._poses_oxts is not None) or \
                   (src == "essential" and self._poses_gt is None and self._poses_oxts is not None)
        self.poses = self._poses_oxts if use_oxts else self._poses_gt
        self.centers = kio.camera_centers(self.poses)
        self.n_poses = self.poses.shape[0]

    def _gt_relpose(self, t_idx: int, s_idx: int):
        """Relative pose from the SLAM odometry poses.txt (the REFERENCE), conjugated to the
        working camera. Numpy (R(3,3), t(3,)). Used to score oxts/essential poses vs GT --
        note self.poses may be the oxts set, so we read _poses_gt explicitly here."""
        Rg, tg = kio.relative_pose(self._poses_gt, t_idx, s_idx)
        Rg, tg = Rg.to(self.device), tg.to(self.device)
        if torch.any(self.cam_center != 0):
            tg = tg + (Rg - torch.eye(3, device=self.device)) @ self.cam_center
        return Rg.cpu().numpy(), tg.cpu().numpy()

    def _refine_props(self, props, srcs, t_idx):
        """Refine EACH source's pose with its own flow, in place: adds depth_ref/parallax_ref/
        err_ref/R_ref/t_ref to each prop. Returns (per-source vs-GT info, total_ms). Shared by
        classical fusion refine and net-mode refine."""
        cfg = self.cfg
        info = []
        t0 = time.perf_counter()
        for i, p in enumerate(props):
            R0t = torch.as_tensor(p["R"], dtype=torch.float32, device=self.device)
            t0t = torch.as_tensor(p["t"], dtype=torch.float32, device=self.device)
            R1, t1, _ = self._refine_pose(p["flow"], R0t, t0t, p["depth"], p["parallax"], p["fb"])
            flowt = torch.as_tensor(p["flow"], dtype=torch.float32, device=self.device)
            d1, _, e1 = flow_to_depth(self.K, self.K, R1, t1, flowt, sigma=cfg.sigma)
            par1 = parallax_map(self.K, R1, t1, d1)
            p["depth_ref"] = d1.detach().cpu().numpy()
            p["parallax_ref"] = par1.detach().cpu().numpy()
            p["err_ref"] = e1.detach().cpu().numpy()
            R1n, t1n = R1.detach().cpu().numpy(), t1.detach().cpu().numpy()
            p["R_ref"], p["t_ref"] = R1n, t1n
            if self._poses_gt is not None:      # vs-GT diagnostic needs odometry poses (absent for oxts drives)
                Rg, tg = self._gt_relpose(t_idx, srcs[i][0])
                info.append(dict(
                    src=srcs[i][0],
                    rot_b=_rel_rot_angle_deg(p["R"], Rg), rot_a=_rel_rot_angle_deg(R1n, Rg),
                    tdir_b=_vec_angle_deg(p["t"], tg), tdir_a=_vec_angle_deg(t1n, tg)))
        return info, 1000.0 * (time.perf_counter() - t0)

    def _relative_pose(self, t_idx: int, s_idx: int, flow_np, fb_mask):
        """Relative pose (R_ts, t_ts) for the pair, from the configured source.

        "gt"        -> read directly from poses.txt.
        "essential" -> RANSAC essential matrix on FB-consistent flow correspondences
                       (R + unit t), then rescale t to the KNOWN |t| from GT (the
                       monocular scale ambiguity; in practice |t| comes from
                       odometry/IMU). Falls back to GT if estimation fails.
        Returns (R, t, info) where info is a per-pair diagnostic dict (essential
        mode) or None (gt mode).
        """
        R_gt, t_gt = kio.relative_pose(self.poses, t_idx, s_idx)
        R_gt = R_gt.to(self.device); t_gt = t_gt.to(self.device)
        # The poses are the cam0 (R0) trajectory. When we run on another rectified
        # camera (e.g. image_02), conjugate the relative pose into that camera's frame:
        # rotation unchanged, t -> t + (R - I) c, with c = working-cam centre in R0.
        # c=0 for cam0 (no-op). Sub-mm on straight driving, up to ~mm in sharp turns.
        if torch.any(self.cam_center != 0):
            t_gt = t_gt + (R_gt - torch.eye(3, device=self.device)) @ self.cam_center
        if self.cfg.pose_source != "essential":
            info = None
            if (self.cfg.pose_source == "oxts" and self._poses_oxts is not None
                    and self._poses_gt is not None):
                # score the OXTS relative pose (== R_gt,t_gt here, since self.poses is oxts)
                # against the SLAM poses.txt reference (only when odometry GT exists).
                Rref, tref = self._gt_relpose(t_idx, s_idx)
                to = t_gt.cpu().numpy()
                info = dict(src=int(s_idx),
                            rot_err=_rel_rot_angle_deg(R_gt.cpu().numpy(), Rref),
                            tdir_err=_vec_angle_deg(to, tref),
                            t_err_cm=abs(float(np.linalg.norm(to)) - float(np.linalg.norm(tref))) * 100.0)
            return R_gt, t_gt, info

        out = None
        if int(fb_mask.sum()) >= 50:
            p_pix, flow_pix = self._sample_points(fb_mask, flow_np, 8000)
            out = estimate_pose_essential(p_pix.cpu().numpy(), flow_pix.cpu().numpy(),
                                          self.K.cpu().numpy())
        if out is None:
            return R_gt, t_gt, dict(src=int(s_idx), failed=True)
        R_e, t_unit, n_in = out
        tg = t_gt.cpu().numpy(); tgn = float(np.linalg.norm(tg))
        if t_unit @ (tg / (tgn + 1e-9)) < 0:        # align sign to the known direction
            t_unit = -t_unit
        t_e = t_unit * tgn                          # rescale to known |t|
        info = dict(src=int(s_idx), failed=False, n_inliers=int(n_in),
                    rot_err=_rel_rot_angle_deg(R_e, R_gt.cpu().numpy()),
                    tdir_err=_vec_angle_deg(t_e, tg))
        return (torch.as_tensor(R_e, dtype=torch.float32, device=self.device),
                torch.as_tensor(t_e, dtype=torch.float32, device=self.device), info)

    def _proposal(self, t_idx: int, s_idx: int) -> dict:
        """Core flow->depth for ONE (target, source) pair. Returns numpy maps + timings."""
        t0 = time.perf_counter()
        flow_np, flow_st = self._get_pair_flow(t_idx, s_idx)   # edge-cached
        t_flow = time.perf_counter()
        fb_mask = fb_consistency_mask(flow_np, flow_st, fb_thresh=self.cfg.fb_thresh)
        flow = torch.as_tensor(flow_np, dtype=torch.float32, device=self.device)
        R0, t0v, pose_info = self._relative_pose(t_idx, s_idx, flow_np, fb_mask)
        d0, c0, e0 = flow_to_depth(self.K, self.K, R0, t0v, flow, sigma=self.cfg.sigma)
        par0 = parallax_map(self.K, R0, t0v, d0)
        t_depth = time.perf_counter()
        return dict(
            flow=flow_np, fb=fb_mask, pose_info=pose_info,
            depth=d0.detach().cpu().numpy(), conf=c0.detach().cpu().numpy(),
            err=e0.detach().cpu().numpy(), parallax=par0.detach().cpu().numpy(),
            R=R0.detach().cpu().numpy(), t=t0v.detach().cpu().numpy(),
            timings=dict(load_ms=0.0, flow_ms=1000.0 * (t_flow - t0),
                         depth_ms=1000.0 * (t_depth - t_flow)),
        )

    def compute(self, t_idx: int, gap: Optional[int] = None) -> Optional[FrameResult]:
        """Single-source flow + depth BEFORE refinement. None if no valid source.
        gap=None -> baseline source-search; gap given -> direct source = t - gap."""
        if gap is None:
            s_idx, baseline = self.find_source(t_idx)
        else:
            s_idx, baseline = self.source_from_gap(t_idx, gap)
        if s_idx is None:
            return None
        p = self._proposal(t_idx, s_idx)
        tm = p["timings"]
        return FrameResult(
            t_idx=t_idx, s_idx=int(s_idx), baseline=float(baseline),
            flow=p["flow"], fb_mask=p["fb"],
            depth_before=p["depth"], conf_before=p["conf"], err_before=p["err"],
            parallax_before=p["parallax"], R_before=p["R"], t_before=p["t"],
            pose_info=[p["pose_info"]],
            timings=dict(load_ms=tm["load_ms"], flow_ms=tm["flow_ms"],
                         depth_before_ms=tm["depth_ms"], refine_ms=0.0, depth_after_ms=0.0),
        )

    def _gather_sources(self, t_idx: int):
        """Per-source proposals for cfg.fusion_gaps (skip out-of-range / low-baseline sources).
        Returns (props, srcs, sflows) or (None, None, None). Shared by fusion + net modes."""
        cfg = self.cfg
        props, srcs, sflows = [], [], []
        for gi, g in enumerate(cfg.fusion_gaps):
            s = t_idx - int(g)
            if s < 0 or s >= self.n_poses:           # forward gaps (e.g. -1) need bounds both ways
                continue
            base = float(torch.norm(self.centers[s] - self.centers[t_idx]))
            if base < cfg.fusion_min_baseline:
                continue
            props.append(self._proposal(t_idx, s))
            srcs.append((int(s), base))
            sflows.append(cfg.fusion_sigma_flow[gi] if gi < len(cfg.fusion_sigma_flow)
                          else cfg.sigma_flow_px)
        return (props, srcs, sflows) if props else (None, None, None)

    def compute_net(self, t_idx: int, refine: bool = False) -> Optional[FrameResult]:
        """Network-fusion: run the trained CNN on the per-source proposals -> dense depth.
        depth_before = net output; the side panels (conf/parallax) carry the CLASSICAL fused
        maps for context. None if the net isn't loaded, or the frame doesn't have exactly the
        trained number of sources (e.g. car stopped -> a source dropped for low baseline).

        refine=True: refine EACH source's pose (own flow), recompute its proposal, and RE-RUN
        the net on the refined proposals -> depth_after (stays dense; it's the net, not the
        sparse classical map). This is the meaningful 'refine' in net mode -- especially with
        pose_source='oxts', where it pulls noisy-pose proposals back toward the net's
        clean-pose training distribution. Per-source vs-GT pose gain in fused_refine_info."""
        if self._net is None:
            return None
        props, srcs, sflows = self._gather_sources(t_idx)
        if props is None or len(props) != self._net_nsrc:
            return None
        fx = float(self.K[0, 0])
        rgb = self.load_color(t_idx) / 255.0                       # (H,W,3) in [0,1]
        fb = np.stack([p["fb"].astype(np.float32) for p in props])

        def run_net(depth_key, err_key, par_key):
            x = assemble_channels(rgb,
                                  np.stack([p[depth_key] for p in props]),
                                  np.stack([p[err_key] for p in props]),
                                  np.stack([p[par_key] for p in props]),
                                  fb, self._net_variant, fx, self.cfg.sigma, self.cfg.sigma_flow_px)
            t0 = time.perf_counter()
            with torch.no_grad():
                disp = self._net(torch.from_numpy(x).unsqueeze(0).to(self.device))[0]
            d = (1.0 / disp.clamp(min=1e-6))[0, 0].detach().cpu().numpy().astype(np.float32)
            return d, 1000.0 * (time.perf_counter() - t0)

        net_depth, net_ms = run_net("depth", "err", "parallax")
        tc0 = time.perf_counter()
        before = self._combine(props, fx, sflows, "depth", "parallax")   # classical, for panels
        combine_ms = 1000.0 * (time.perf_counter() - tc0)

        refine_info, refine_ms, net_after_ms = [], 0.0, 0.0
        net_depth_after = after = None
        if refine:
            refine_info, refine_ms = self._refine_props(props, srcs, t_idx)
            net_depth_after, net_after_ms = run_net("depth_ref", "err_ref", "parallax_ref")
            after = self._combine(props, fx, sflows, "depth_ref", "parallax_ref")

        timings = dict(load_ms=0.0, flow_ms=sum(p["timings"]["flow_ms"] for p in props),
                       depth_before_ms=sum(p["timings"]["depth_ms"] for p in props) + combine_ms,
                       net_ms=net_ms, refine_ms=refine_ms, depth_after_ms=net_after_ms)
        res = FrameResult(
            t_idx=t_idx, s_idx=srcs[0][0], baseline=float(np.mean([b for _, b in srcs])),
            flow=props[0]["flow"], fb_mask=np.ones_like(net_depth, dtype=bool),
            depth_before=net_depth, conf_before=before["agree"].astype(np.float32),
            err_before=before["disagree"].astype(np.float32),
            parallax_before=before["beta_eff"].astype(np.float32),
            R_before=props[0]["R"], t_before=props[0]["t"], timings=timings,
            fused=True, fused_src=[s for s, _ in srcs],
            n_sources_map=before["n_src"], disagreement_map=before["disagree"].astype(np.float32),
            pose_info=[p["pose_info"] for p in props],
        )
        if refine:
            res.refined = True
            res.depth_after = net_depth_after
            res.conf_after = after["agree"].astype(np.float32)
            res.err_after = after["disagree"].astype(np.float32)
            res.parallax_after = after["beta_eff"].astype(np.float32)
            res.R_after = props[0]["R_ref"]
            res.t_after = props[0]["t_ref"]
            res.fused_refine_info = refine_info
        return res

    def compute_fused(self, t_idx: int, refine: bool = False) -> Optional[FrameResult]:
        """Inverse-variance fusion of several backward sources (cfg.fusion_gaps).

        Each source gives a depth Z_i and an uncertainty sigma_i (= sigma_Z from
        the parallax model) at every target pixel. We combine them with weights
        1/sigma_i^2 (trust the certain ones more); the fused variance is
        1/sum(1/sigma_i^2) -> smaller than any input. A chi-squared check flags
        pixels where sources DISAGREE beyond their error bars (moving objects /
        occlusion / flow blunders) and excludes them.

        The fused uncertainty is stored as an 'effective parallax' so the whole
        existing uncertainty/gate/metric/calibration pipeline works unchanged.
        """
        cfg = self.cfg
        fx = float(self.K[0, 0])
        props, srcs, sflows = self._gather_sources(t_idx)
        if props is None:
            return None

        t_fuse0 = time.perf_counter()
        before = self._combine(props, fx, sflows, "depth", "parallax")
        t_fuse1 = time.perf_counter()

        # Per-source refinement: refine EACH pair's pose with its OWN flow, recompute
        # that source's depth, then re-fuse (gives before/after fused maps). This is
        # the coherent multi-source refinement -- each proposal lives in its own pair.
        after = None
        refine_info = []
        refine_ms = 0.0
        if refine:
            refine_info, refine_ms = self._refine_props(props, srcs, t_idx)
            after = self._combine(props, fx, sflows, "depth_ref", "parallax_ref")

        timings = dict(
            load_ms=0.0, flow_ms=sum(p["timings"]["flow_ms"] for p in props),
            depth_before_ms=sum(p["timings"]["depth_ms"] for p in props) + 1000.0 * (t_fuse1 - t_fuse0),
            refine_ms=refine_ms, depth_after_ms=0.0,
        )
        res = FrameResult(
            t_idx=t_idx, s_idx=srcs[0][0], baseline=float(np.mean([b for _, b in srcs])),
            flow=props[0]["flow"], fb_mask=before["valid_fused"],
            depth_before=before["Zf"].astype(np.float32), conf_before=before["agree"].astype(np.float32),
            err_before=before["disagree"].astype(np.float32),
            parallax_before=before["beta_eff"].astype(np.float32),
            R_before=props[0]["R"], t_before=props[0]["t"], timings=timings,
            fused=True, fused_src=[s for s, _ in srcs],
            n_sources_map=before["n_src"], disagreement_map=before["disagree"].astype(np.float32),
            pose_info=[p["pose_info"] for p in props],
        )
        if refine:
            res.refined = True
            res.depth_after = after["Zf"].astype(np.float32)
            res.conf_after = after["agree"].astype(np.float32)
            res.err_after = after["disagree"].astype(np.float32)
            res.parallax_after = after["beta_eff"].astype(np.float32)
            res.R_after = props[0]["R_ref"]
            res.t_after = props[0]["t_ref"]
            res.fused_refine_info = refine_info
        return res

    def _combine(self, props, fx, sflows, depth_key, par_key):
        """Per-pixel fusion of source proposals (using depth_key/par_key maps) ->
        dict(Zf, beta_eff, agree, disagree, n_src, valid_fused)."""
        cfg = self.cfg
        H, W = props[0][depth_key].shape
        K = len(props)
        Z = np.zeros((K, H, W), np.float64)
        sa = np.zeros((K, H, W), np.float64)
        valid = np.zeros((K, H, W), bool)
        for i, p in enumerate(props):
            d = p[depth_key].astype(np.float64)
            ur = uncertainty_rel(p[par_key], fx, sflows[i])
            sig = ur * d
            v = (d > 0) & p["fb"] & np.isfinite(sig) & (sig > 0)
            Z[i], sa[i], valid[i] = d, sig, v
        has = valid.any(0)
        n_src = valid.sum(0).astype(np.int16)
        if cfg.fusion_method == "select":
            sa_v = np.where(valid, sa, np.inf)
            isel = np.argmin(sa_v, 0)
            Zf = np.where(has, np.take_along_axis(Z, isel[None], 0)[0], 0.0)
            sigf_abs = np.where(has, np.take_along_axis(sa, isel[None], 0)[0], 0.0)
        else:
            w = np.where(valid, 1.0 / np.maximum(sa, 1e-6) ** 2, 0.0)
            W_sum = w.sum(0)
            Zf = np.where(has, (w * Z).sum(0) / np.maximum(W_sum, 1e-12), 0.0)
            sigf_abs = np.where(has, np.sqrt(1.0 / np.maximum(W_sum, 1e-12)), 0.0)
        sigf_rel = np.where(has & (Zf > 0), sigf_abs / np.maximum(Zf, 1e-6), 0.0)
        resid = np.where(valid, np.abs(Z - Zf[None]) / np.maximum(sa, 1e-6), 0.0)
        disagree = resid.max(0)
        disputed = (n_src >= 2) & (disagree > cfg.fusion_chi2_tau)
        valid_fused = has & (~disputed)
        Zf = np.where(valid_fused, Zf, 0.0)
        sigf_rel = np.where(valid_fused, sigf_rel, 0.0)
        beta_eff = np.where(valid_fused, parallax_from_unc(sigf_rel, fx, cfg.sigma_flow_px), 0.0)
        agree = np.where(valid_fused, np.exp(-disagree), 0.0)
        return dict(Zf=Zf, beta_eff=beta_eff, agree=agree, disagree=disagree,
                    n_src=n_src, valid_fused=valid_fused)

    def _sample_points(self, active: np.ndarray, flow_np: np.ndarray, n: int):
        """Pick up to n pixels from the active mask -> (p_pix (N,3), flow_pix (N,2)) tensors."""
        idx = np.flatnonzero(active.ravel())
        if len(idx) > n:
            idx = np.random.default_rng(0).choice(idx, n, replace=False)
        ys, xs = np.unravel_index(idx, active.shape)
        p_pix = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float32)
        flow_pix = flow_np[ys, xs].astype(np.float32)
        return (torch.as_tensor(p_pix, device=self.device),
                torch.as_tensor(flow_pix, device=self.device))

    def _refine_pose(self, flow_np, R0_t, t0_t, depth_np, parallax_np, fb_np):
        """Refine ONE relative pose by maximizing flow-to-depth confidence over a
        frozen, subsampled support built from that pair's own maps. Returns
        (R1, t1) torch tensors + support-info tuple. Used by single-source refine
        and by per-source fusion refine."""
        cfg = self.cfg
        flow_t = torch.as_tensor(flow_np, dtype=torch.float32, device=self.device)
        active = depth_np > 0
        gates = ["depth>0"]
        if cfg.refine_depth_gate:
            active = active & (depth_np > cfg.min_depth) & (depth_np < cfg.max_depth)
            gates.append(f"depth[{cfg.min_depth:.0f},{cfg.max_depth:.0f}]")
        if cfg.refine_use_fb_gate:
            active = active & fb_np
            gates.append("fb")
        if cfg.refine_use_parallax_gate:
            active = active & (parallax_np >= cfg.parallax_gate_deg)
            gates.append(f"par>={cfg.parallax_gate_deg:.1f}")
        points = None
        n_sup = int(active.sum())
        if cfg.refine_subsample and n_sup > cfg.refine_subsample:
            points = self._sample_points(active, flow_np, cfg.refine_subsample)
            n_sup = points[0].shape[0]
        info = (n_sup, active.size, "+".join(gates) + (f"+sub{cfg.refine_subsample}" if points else ""))
        if cfg.refine_backend == "lbfgsb":
            active_mask = torch.as_tensor(active, dtype=torch.bool, device=self.device)
            R1, t1, _ = refine_pose_lbfgsb(self.K, self.K, R0_t, t0_t, flow_t, sigma=cfg.sigma,
                                           maxiter=cfg.refine_maxiter, active_mask=active_mask)
        else:
            active_mask = None if points else torch.as_tensor(active, dtype=torch.bool, device=self.device)
            R1, t1, _ = refine_pose_adam(self.K, self.K, R0_t, t0_t, flow_t, sigma=cfg.sigma,
                                         iters=cfg.refine_iters, lr=cfg.refine_lr,
                                         active_mask=active_mask, points=points)
        return R1, t1, info

    def refine(self, res: FrameResult) -> None:
        """Fill the AFTER-refinement maps on `res` in place (single-source)."""
        cfg = self.cfg
        flow = torch.as_tensor(res.flow, dtype=torch.float32, device=self.device)
        R0 = torch.as_tensor(res.R_before, dtype=torch.float32, device=self.device)
        t0v = torch.as_tensor(res.t_before, dtype=torch.float32, device=self.device)

        t0 = time.perf_counter()
        R1, t1, info = self._refine_pose(res.flow, R0, t0v,
                                         res.depth_before, res.parallax_before, res.fb_mask)
        self._last_refine_active = info
        t_ref = time.perf_counter()
        d1, c1, e1 = flow_to_depth(self.K, self.K, R1, t1, flow, sigma=cfg.sigma)
        par1 = parallax_map(self.K, R1, t1, d1)
        t_depth = time.perf_counter()

        res.refined = True
        res.depth_after = d1.detach().cpu().numpy()
        res.conf_after = c1.detach().cpu().numpy()
        res.err_after = e1.detach().cpu().numpy()
        res.parallax_after = par1.detach().cpu().numpy()
        res.R_after = R1.detach().cpu().numpy()
        res.t_after = t1.detach().cpu().numpy()
        res.timings["refine_ms"] = 1000.0 * (t_ref - t0)
        res.timings["depth_after_ms"] = 1000.0 * (t_depth - t_ref)


# ============================================================
# LiDAR projection setup (reused from sparse_depth)
# ============================================================

def prepare_lidar_projection(cfg: Config):
    if cfg.velodyne_dir is None:
        return None
    if not Path(cfg.velodyne_dir).exists():
        print(f"[warn] Velodyne dir not found, LiDAR window disabled: {cfg.velodyne_dir}")
        return None
    try:
        if cfg.calib_velo_to_cam is not None and cfg.calib_cam_to_cam is not None:
            T_cam0_velo = load_raw_kitti_velo_to_cam(Path(cfg.calib_velo_to_cam))
            # KITTI velodyne->image uses P_rect_<cam> with the REFERENCE rectification
            # R_rect_00 (not R_rect_<cam>): points are rotated into cam0's rectified
            # frame, then P_rect_<cam> carries the per-camera baseline. For cam2 the two
            # R_rects differ ~0.44deg (~5px at 10m), so R_rect_00 is required for image_02.
            P_rect, _ = load_raw_kitti_cam_calib(Path(cfg.calib_cam_to_cam), camera=cfg.camera)
            _, R_rect_4 = load_raw_kitti_cam_calib(Path(cfg.calib_cam_to_cam), camera="00")
        else:
            T_cam0_velo, R_rect_4, P_rect = load_odometry_lidar_projection(Path(cfg.calib))
    except Exception as e:
        print(f"[warn] LiDAR projection unavailable: {e}")
        return None
    return T_cam0_velo, R_rect_4, P_rect


# ============================================================
# Drawing helpers
# ============================================================

def put_text_lines(img, lines, x, y, color=CLR_WHITE, scale=0.42, dy=17, max_chars=70,
                   max_width=None):
    """Draw text lines top-down. If `max_width` (pixels) is given, word-wrap each line to
    fit within it (continuation lines get a 2-space hanging indent), measuring with
    cv2.getTextSize so nothing overflows the panel. Without max_width, fall back to the
    old char-count truncation at `max_chars`."""
    font = cv2.FONT_HERSHEY_SIMPLEX

    def textw(s):
        return cv2.getTextSize(s, font, scale, 1)[0][0]

    def wrap(line):
        if line == "":
            return [""]
        if max_width is None:
            return [line if len(line) <= max_chars else line[: max_chars - 1] + "..."]
        if textw(line) <= max_width:
            return [line]
        out, cur, cont = [], "", ""
        for word in line.split(" "):
            trial = word if cur == "" else cur + " " + word
            if textw(cont + trial) <= max_width or cur == "":
                cur = trial
            else:
                out.append(cont + cur); cur = word; cont = "  "
        if cur:
            out.append(cont + cur)
        fixed = []                                   # hard-break any over-long single token
        for s in out:
            while textw(s) > max_width and len(s) > 1:
                k = len(s)
                while k > 1 and textw(s[:k]) > max_width:
                    k -= 1
                fixed.append(s[:k]); s = "  " + s[k:]
            fixed.append(s)
        return fixed

    yy = y
    for line in lines:
        for seg in wrap(line):
            cv2.putText(img, seg, (x, yy), font, scale, color, 1, cv2.LINE_AA)
            yy += dy
    return yy


def colorize_depth(depth, dmin, dmax, highlight_negative=False):
    """JET colormap, near=warm. Invalid depth (<=0) -> black or magenta."""
    invalid = depth <= 0
    z = np.clip((depth - dmin) / max(1e-6, dmax - dmin), 0.0, 1.0)
    code = (255.0 * (1.0 - z)).astype(np.uint8)        # near=warm/red
    bgr = cv2.applyColorMap(code, cv2.COLORMAP_JET)
    bgr[invalid] = (255, 0, 255) if highlight_negative else (0, 0, 0)
    return bgr


def colorize_conf(conf, use_colormap=False):
    code = np.clip(conf * 255.0, 0, 255).astype(np.uint8)
    if use_colormap:
        return cv2.applyColorMap(code, cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)


def colorize_parallax(par, depth, vis_max, gate_deg):
    """Viridis on [0,vis_max] deg; pixels failing the gate tinted red; invalid black."""
    invalid = depth <= 0
    z = np.clip(par / max(1e-6, vis_max), 0.0, 1.0)
    bgr = cv2.applyColorMap((z * 255.0).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    fail = (par < gate_deg) & (~invalid)
    bgr[fail] = (0, 0, 160)        # below-gate = unreliable -> red
    bgr[invalid] = (0, 0, 0)
    return bgr


def colorize_uncertainty(unc, depth, vis_max):
    """Predicted relative depth uncertainty sigma_Z/Z. JET on [0,vis_max]:
    blue = low uncertainty (trust), red = high (don't). Invalid depth black."""
    invalid = depth <= 0
    z = np.clip(unc / max(1e-6, vis_max), 0.0, 1.0)
    bgr = cv2.applyColorMap((z * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    bgr[invalid] = (0, 0, 0)
    return bgr


def _metric_block(pred, gt):
    """AbsRel, RMSE, delta<1.25 over a 1-D set of matched (pred, gt) depths."""
    if pred.size == 0:
        return dict(n=0, absrel=float("nan"), rmse=float("nan"), d1=float("nan"))
    absrel = float(np.mean(np.abs(pred - gt) / gt))
    rmse = float(np.sqrt(np.mean((pred - gt) ** 2)))
    ratio = np.maximum(pred / gt, gt / pred)
    d1 = float(np.mean(ratio < 1.25))
    return dict(n=int(pred.size), absrel=absrel, rmse=rmse, d1=d1)


# ============================================================
# Viewer
# ============================================================

class OnlineViewer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.engine = FlowDepthEngine(cfg)
        self.lidar_projection = prepare_lidar_projection(cfg)

        # frame range
        self.n_frames = min(self._count_images(), self.engine.n_poses)
        self.frame = cfg.start

        # display state
        self.show_after = False
        self.dim_fb = False
        self.highlight_negative = False
        self.conf_colormap = False
        self.show_parallax = True
        self.cond_mode = "uncertainty"   # 3rd panel: "uncertainty" | "parallax"
        self.mask_untrusted = False      # blank depth pixels above the uncertainty gate
        self.fusion_mode = cfg.fusion    # multi-source inverse-variance fusion
        self.net_mode = False            # learned network fusion (the trained CNN)
        self.auto_refine = cfg.auto_refine
        self.active_src = 0              # index into cfg.source_gaps (source_method="gaps")
        if cfg.source_method == "gaps" and set(cfg.source_gaps) != set(cfg.fusion_gaps):
            print(f"[warn] source_gaps {list(cfg.source_gaps)} (inspection) != "
                  f"fusion_gaps {list(cfg.fusion_gaps)} (fusion). Intentional if tuning per-pair; "
                  f"otherwise align them.")

        # LRU cache of FrameResult by t_idx
        self.cache: "OrderedDict[int, FrameResult]" = OrderedDict()

        # inspection / lidar state
        self.marker_uv: Optional[Tuple[int, int]] = None
        self.last_lidar_uv = np.empty((0, 2), dtype=np.float64)
        self.last_lidar_z = np.empty((0,), dtype=np.float64)
        self.inspect_lines = []
        self.last_main_shape: Optional[Tuple[int, int]] = None
        self.last_lidar_shape: Optional[Tuple[int, int]] = None
        self.selected_lidar_index: Optional[int] = None
        self.sep_h = 6  # separator strip between stacked panels
        self.img_hw: Optional[Tuple[int, int]] = None
        self.panels_y0: list = []      # top y of each stacked panel, for click mapping
        self.last_metrics: Optional[dict] = None

        cfg.output_root.mkdir(parents=True, exist_ok=True)

    def _count_images(self) -> int:
        d = str(self.cfg.img_dir)
        return len([f for f in os.listdir(d) if f.endswith(".png")])

    def _active_gap(self) -> int:
        """The currently selected source gap (source_method='gaps')."""
        gaps = self.cfg.source_gaps
        return int(gaps[self.active_src % len(gaps)])

    def _switch_source(self, delta: int):
        """Cycle the active source gap (only in source_method='gaps', single-source view)."""
        if self.cfg.source_method != "gaps":
            print("[source] source_method != 'gaps' -> direct source selection disabled")
            return
        if self.fusion_mode:
            print("[source] in fusion mode; [ ] select sources only in single-source view")
            return
        self.active_src = (self.active_src + delta) % len(self.cfg.source_gaps)
        self.cache.clear()                # different source -> recompute
        self.show_after = False
        g = self._active_gap()
        sign = "t-" if g >= 0 else "t+"
        print(f"[source] active gap {g} ({sign}{abs(g)})  [{self.active_src + 1}/{len(self.cfg.source_gaps)}]")
        self.refresh()

    # ---- cache ----
    def _get_result(self, t_idx: int) -> Optional[FrameResult]:
        if t_idx in self.cache:
            self.cache.move_to_end(t_idx)
            return self.cache[t_idx]
        if self.net_mode:
            res = self.engine.compute_net(t_idx)
        elif self.fusion_mode:
            res = self.engine.compute_fused(t_idx)
        elif self.cfg.source_method == "gaps":
            res = self.engine.compute(t_idx, gap=self._active_gap())
        else:
            res = self.engine.compute(t_idx)
        if res is None:
            return None
        if self.auto_refine and not res.fused:   # refinement is single-pose only
            self.engine.refine(res)
        self.cache[t_idx] = res
        while len(self.cache) > self.cfg.cache_size:
            self.cache.popitem(last=False)
        self._print_timing(res)
        return res

    def _print_timing(self, res: FrameResult):
        tm = res.timings
        print(
            f"[timing] frame {res.t_idx:06d} src={res.s_idx:06d} baseline={res.baseline:.3f}m  "
            f"load={tm['load_ms']:.1f} flow={tm['flow_ms']:.1f} "
            f"depth_before={tm['depth_before_ms']:.1f} "
            + (f"net={tm['net_ms']:.1f} " if tm.get('net_ms') else "")
            + f"refine={tm['refine_ms']:.1f} depth_after={tm['depth_after_ms']:.1f} ms  "
            f"meanConf {res.conf_before.mean():.3f}"
            + (f"->{res.conf_after.mean():.3f}" if res.refined else "")
        )
        if res.refined and self.engine._last_refine_active is not None:
            na, nt, desc = self.engine._last_refine_active
            print(f"           refine support: {na}/{nt} px ({100.0 * na / nt:.1f}%) gates=[{desc}]")
        if res.fused:
            nmap = res.n_sources_map
            disputed = 100.0 * ((res.disagreement_map > self.cfg.fusion_chi2_tau) & (nmap >= 2)).mean()
            print(f"           FUSED sources={res.fused_src}  meanN={nmap[nmap > 0].mean():.2f}  disputed={disputed:.1f}%")

    # ---- run loop ----
    def run(self):
        flags = cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0)
        cv2.namedWindow(MAIN_WINDOW, flags)
        cv2.setMouseCallback(MAIN_WINDOW, self._on_main_mouse)
        if self.lidar_projection is not None or self.cfg.gt_source == "annotated":
            cv2.namedWindow(LIDAR_WINDOW, flags)
            cv2.setMouseCallback(LIDAR_WINDOW, self._on_lidar_mouse)
        print_controls()

        self.refresh()
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key in (ord('n'), ord('d'), 83):
                self._step(+1)
            elif key in (ord('b'), ord('a'), 81):
                self._step(-1)
            elif key == ord('e'):
                self._refine_current()
            elif key == ord('R'):
                self.auto_refine = not self.auto_refine
                print(f"[mode] auto-refine = {self.auto_refine}")
                self.refresh()
            elif key == ord('t'):
                self._toggle_after()
            elif key == ord('f'):
                self.dim_fb = not self.dim_fb
                self.refresh()
            elif key == ord('g'):
                self.highlight_negative = not self.highlight_negative
                self.refresh()
            elif key == ord('c'):
                self.conf_colormap = not self.conf_colormap
                self.refresh()
            elif key == ord('P'):
                self.show_parallax = not self.show_parallax
                self.refresh()
            elif key == ord('u'):
                self.cond_mode = "parallax" if self.cond_mode == "uncertainty" else "uncertainty"
                print(f"[mode] 3rd panel = {self.cond_mode}")
                self.refresh()
            elif key == ord('m'):
                self.mask_untrusted = not self.mask_untrusted
                print(f"[mode] trusted-depth mask (unc<{self.cfg.unc_gate*100:.0f}%) = {self.mask_untrusted}")
                self.refresh()
            elif key == ord('F'):
                self.fusion_mode = not self.fusion_mode
                if self.fusion_mode:
                    self.net_mode = False
                self.cache.clear()           # fused vs single-source differ; recompute
                self.show_after = False
                print(f"[mode] fusion = {self.fusion_mode} (sources t-{list(self.cfg.fusion_gaps)})")
                self.refresh()
            elif key == ord('N'):
                if self.engine._net is None:
                    print("[net] no fusion_net_ckpt configured -- set it in the config to enable")
                else:
                    self.net_mode = not self.net_mode
                    if self.net_mode:
                        self.fusion_mode = False
                    self.cache.clear()
                    self.show_after = False
                    print(f"[mode] network fusion = {self.net_mode} "
                          f"({self.engine._net_variant} net, sources t-{list(self.cfg.fusion_gaps)})")
                    self.refresh()
            elif key == ord('o'):
                order = (["gt", "oxts", "essential"] if self.engine._poses_oxts is not None
                         else ["gt", "essential"])
                i = order.index(self.cfg.pose_source) if self.cfg.pose_source in order else 0
                self.cfg.pose_source = order[(i + 1) % len(order)]
                self.engine.cfg.pose_source = self.cfg.pose_source
                self.engine._apply_pose_source(self.cfg.pose_source)  # swap the pose set (oxts<->gt)
                self.cache.clear()           # pose changed -> recompute
                self.show_after = False
                print(f"[mode] pose source = {self.cfg.pose_source}")
                self.refresh()
            elif key in (ord(','), ord('[')):       # < : previous source
                self._switch_source(-1)
            elif key in (ord('.'), ord(']')):       # > : next source
                self._switch_source(+1)
            elif key == ord('s'):
                self._screenshot()
            elif key == ord('h'):
                print_controls()
        cv2.destroyAllWindows()

    def _step(self, d: int):
        nf = self.frame + d
        if nf < 0:
            print("At first frame")
            return
        if self.cfg.end_frame is not None and nf > self.cfg.end_frame:
            print("Reached end_frame")
            return
        if nf >= self.n_frames:
            print("Reached end of sequence")
            return
        self.frame = nf
        self.marker_uv = None
        self.inspect_lines = []
        self.selected_lidar_index = None
        self.refresh()

    def _toggle_after(self):
        res = self.cache.get(self.frame)
        if res is None or not res.refined:
            print("[info] no refined result yet - press 'e' to refine this frame")
            return
        self.show_after = not self.show_after
        self.refresh()

    def _refine_current(self):
        res = self._get_result(self.frame)
        if res is None:
            print("[info] no valid source for this frame")
            return
        if res.refined:
            print("[info] already refined")
        elif self.net_mode:
            # Refine each source pose, then RE-RUN the net on the refined proposals.
            print(f"[refine] frame {res.t_idx} net-refine (refine poses -> re-run net) ...")
            new = self.engine.compute_net(self.frame, refine=True)
            if new is not None:
                self.cache[self.frame] = new
                self._print_timing(new)
        elif res.fused:
            # Refine EACH source pair independently, then re-fuse (before/after).
            print(f"[refine] frame {res.t_idx} fusing {res.fused_src} per-source ...")
            new = self.engine.compute_fused(self.frame, refine=True)
            if new is not None:
                self.cache[self.frame] = new
                self._print_timing(new)
        else:
            print(f"[refine] frame {res.t_idx} ({self.cfg.refine_backend}) ...")
            self.engine.refine(res)
            self._print_timing(res)
        self.show_after = True
        self.refresh()

    # ---- rendering ----
    def refresh(self):
        res = self._get_result(self.frame)
        uv = np.empty((0, 2), dtype=np.float64)
        z = np.empty((0,), dtype=np.float64)
        if res is not None:
            self.img_hw = res.depth_before.shape
            if self.lidar_projection is not None or self.cfg.gt_source == "annotated":
                uv, z = self._load_lidar(self.frame, self.img_hw)
        self.last_lidar_uv, self.last_lidar_z = uv, z
        self.last_metrics = self._compute_lidar_metrics(res, uv, z) if res is not None else None
        self._show_main(res)
        self._show_lidar(res, uv, z)

    def _unc_rel(self, parallax_deg):
        """Predicted RELATIVE depth uncertainty sigma_Z/Z from the parallax map.

        Derivation: depth error comes from the along-epipolar component of the
        flow error. A flow error of sigma_flow px shifts the along-epipolar
        displacement delta = fx * beta (the parallax in pixels), and
        Z = fx*B_perp/delta, so dZ/Z = -d(delta)/delta. Hence
            sigma_Z / Z  =  sigma_flow / delta  =  sigma_flow / (fx * beta_rad).
        beta is the parallax ANGLE (this map, in degrees). Pixels with beta->0
        (focus of expansion, far points, matched-speed car ahead) blow up -> the
        depth there is unconstrained, which is exactly correct.
        """
        fx = float(self.engine.K[0, 0])
        return uncertainty_rel(parallax_deg, fx, self.cfg.sigma_flow_px)

    def _state_maps(self, res: FrameResult):
        """Return (depth, conf, err, parallax, state) for the displayed state."""
        if self.show_after and res.refined:
            return (res.depth_after, res.conf_after, res.err_after,
                    res.parallax_after, "AFTER")
        return (res.depth_before, res.conf_before, res.err_before,
                res.parallax_before, "BEFORE")

    def _compute_lidar_metrics(self, res: FrameResult, uv, z) -> Optional[dict]:
        """Read the dense depth/parallax at each projected LiDAR pixel and report
        error, both over ALL matched points and over the PARALLAX-GATED subset
        (the conceptual sparse output: dense depth filtered by the parallax gate)."""
        if res is None or len(z) == 0:
            return None
        depth, _, _, parallax, state = self._state_maps(res)
        H, W = depth.shape
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
        pred = depth[vi, ui]
        par = parallax[vi, ui]
        fbp = res.fb_mask[vi, ui]
        z = np.asarray(z, dtype=np.float64)
        n = max(1, len(z))

        unc_pred = self._unc_rel(par)
        valid = pred > 0                                       # positive depth only
        par_set = valid & (par >= self.cfg.parallax_gate_deg)   # + parallax gate
        parfb_set = par_set & fbp                               # + FB-consistency gate
        unc_set = valid & (unc_pred < self.cfg.unc_gate)        # uncertainty-gated (the output)
        uncfb_set = unc_set & fbp                               # + FB (the trusted deliverable)

        def blk(mask):
            m = _metric_block(pred[mask], z[mask])
            m["coverage"] = 100.0 * mask.sum() / n
            return m

        # --- uncertainty calibration: does predicted sigma_Z/Z track actual error? ---
        # Computed on FB-consistent valid points (so flow is non-outlier ~Gaussian),
        # spanning ALL uncertainty levels (NOT parallax-gated -- we want the curve).
        unc = self._unc_rel(par)                  # predicted relative uncertainty
        cal = valid & fbp
        rel_err = np.abs(pred - z) / np.maximum(z, 1e-6)
        edges = [0.0, 0.02, 0.05, 0.10, 0.20, np.inf]
        labels = ["0-2%", "2-5%", "5-10%", "10-20%", ">20%"]
        calib = []
        for i in range(len(edges) - 1):
            b = cal & (unc >= edges[i]) & (unc < edges[i + 1])
            calib.append((labels[i], int(b.sum()),
                          float(np.median(rel_err[b])) if b.any() else float("nan")))
        # coverage: actual abs error within predicted 1-sigma (sigma_Z = unc * Z_pred)
        within = cal & (np.abs(pred - z) <= unc * pred)
        coverage1 = 100.0 * within.sum() / max(1, int(cal.sum()))

        # IMAGE coverage (output density): fraction of ALL image pixels for which OUR
        # (gated) depth is produced -- complementary to the GT coverage above, which is
        # the fraction of GT points we cover/evaluate. Computed over the full dense maps.
        unc_full = self._unc_rel(parallax)
        iv = depth > 0
        ip = iv & (parallax >= self.cfg.parallax_gate_deg)
        iu = iv & (unc_full < self.cfg.unc_gate)
        npx = float(depth.size)
        img_cov = dict(all=100.0 * iv.sum() / npx, par=100.0 * ip.sum() / npx,
                       parfb=100.0 * (ip & res.fb_mask).sum() / npx,
                       unc=100.0 * iu.sum() / npx, uncfb=100.0 * (iu & res.fb_mask).sum() / npx)

        return dict(state=state, n_lidar=int(len(z)),
                    all=blk(valid), par=blk(par_set), parfb=blk(parfb_set),
                    unc=blk(unc_set), uncfb=blk(uncfb_set), unc_gate=self.cfg.unc_gate,
                    headline=("parfb" if self.cfg.metrics_use_fb_gate else "par"),
                    img_cov=img_cov,
                    calib=calib, coverage1=coverage1, n_cal=int(cal.sum()))

    def _compose_left(self, res: FrameResult):
        """Build the stacked image panels (depth, confidence, [parallax]).
        Returns (left_canvas, panels_y0). Sets img_hw."""
        depth, conf, _, parallax, state = self._state_maps(res)
        H, W = depth.shape
        self.img_hw = (H, W)

        depth_bgr = colorize_depth(depth, self.cfg.min_depth, self.cfg.max_depth,
                                   highlight_negative=self.highlight_negative)
        depth_title = f"DEPTH [{state}]  ({self.cfg.min_depth:.0f}-{self.cfg.max_depth:.0f}m, near=red)"
        if self.mask_untrusted:
            # Trusted output: keep only pixels predicted better than the gate.
            untrusted = (self._unc_rel(parallax) >= self.cfg.unc_gate) | (depth <= 0)
            depth_bgr[untrusted] = (0, 0, 0)
            kept = 100.0 * (~untrusted).mean()
            depth_title = (f"TRUSTED DEPTH [{state}]  (unc<{self.cfg.unc_gate*100:.0f}%, "
                           f"{kept:.0f}% of px kept) -- this is the output")
        if self.dim_fb:
            dim = (~res.fb_mask)[:, :, None]
            depth_bgr = np.where(dim, (depth_bgr * 0.35).astype(np.uint8), depth_bgr)
        conf_bgr = colorize_conf(conf, use_colormap=self.conf_colormap)

        if res.fused:
            conf_label = f"SOURCE AGREEMENT [{state}]  (white=agree/1-src, dark=sources disagree)"
        else:
            conf_label = f"CONFIDENCE [{state}]  (dark=low)  -- blind to parallax!"
        panels = [
            (depth_title, depth_bgr),
            (conf_label, conf_bgr),
        ]
        if self.show_parallax:
            if self.cond_mode == "uncertainty":
                unc = self._unc_rel(parallax)
                cond_bgr = colorize_uncertainty(unc, depth, self.cfg.unc_vis_max)
                cond_label = (f"DEPTH UNCERTAINTY sigma_Z/Z [{state}]  "
                              f"(0-{self.cfg.unc_vis_max * 100:.0f}%, blue=trust red=distrust, "
                              f"sigma_flow={self.cfg.sigma_flow_px:.2f}px)")
            else:
                cond_bgr = colorize_parallax(parallax, depth, self.cfg.parallax_vis_max_deg,
                                             self.cfg.parallax_gate_deg)
                cond_label = (f"PARALLAX [{state}]  (0-{self.cfg.parallax_vis_max_deg:.0f}deg, "
                              f"red=below gate {self.cfg.parallax_gate_deg:.1f}deg)")
            panels.append((cond_label, cond_bgr))

        for label, img in panels:
            cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLR_WHITE, 1, cv2.LINE_AA)
            if self.marker_uv is not None:
                cv2.drawMarker(img, self.marker_uv, CLR_LIME, cv2.MARKER_TILTED_CROSS, 16, 2)

        sep = np.zeros((self.sep_h, W, 3), np.uint8)
        stack, panels_y0, y = [], [], 0
        for i, (_, img) in enumerate(panels):
            if i > 0:
                stack.append(sep)
                y += self.sep_h
            panels_y0.append(y)
            stack.append(img)
            y += H
        return np.vstack(stack), panels_y0

    def _show_main(self, res: Optional[FrameResult]):
        if res is None:
            H, W = (self.img_hw or (370, 1226))
            left = np.zeros((H, W, 3), np.uint8)
            cv2.putText(left, f"frame {self.frame}: no valid source (insufficient baseline)",
                        (20, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, CLR_YELLOW, 2, cv2.LINE_AA)
            self.panels_y0 = []
        else:
            left, self.panels_y0 = self._compose_left(res)
        out = np.hstack([left, self._make_panel(left.shape[0], res)])
        self.last_main_shape = out.shape[:2]
        cv2.imshow(MAIN_WINDOW, out)

    def _make_panel(self, height: int, res: Optional[FrameResult]) -> np.ndarray:
        w = self.cfg.side_panel_width
        mw = w - 14                                   # text wrap width (px), leaves a right margin
        panel = np.zeros((height, w, 3), np.uint8)
        cv2.rectangle(panel, (0, 0), (w - 1, height - 1), (15, 15, 15), -1)
        y = 24
        mode = (f"NET-FUSION ({self.engine._net_variant}) t-{list(self.cfg.fusion_gaps)}"
                if self.net_mode else
                f"FUSION/{self.cfg.fusion_method} t-{list(self.cfg.fusion_gaps)}"
                if self.fusion_mode else "single-source")
        y = put_text_lines(panel, [
            f"flow2depth online | frame {self.frame}/{self.n_frames - 1} | {mode}",
            f"flow={self.cfg.flow_method} pose={self.cfg.pose_source} "
            f"refine={self.cfg.refine_backend} dev={self.engine.device.type}",
        ], 8, y, CLR_CYAN, scale=0.46, dy=20, max_width=mw)
        y += 8

        if res is None:
            put_text_lines(panel, ["no valid source frame", "(car too slow / start of seq)"],
                           8, y, CLR_YELLOW, max_width=mw)
            return panel

        depth, conf, err, parallax, state = self._state_maps(res)
        valid = depth > 0
        valid_pct = 100.0 * valid.mean()
        fb_pct = 100.0 * res.fb_mask.mean()
        gate_pct = 100.0 * ((parallax >= self.cfg.parallax_gate_deg) & valid).mean()
        tm = res.timings

        src_label = (f"sources t{[s - res.t_idx for s in res.fused_src]}" if res.fused
                     else f"source={res.s_idx}")
        pose_lines = [f"pose: {self.cfg.pose_source}"]
        for info in (res.pose_info or []):            # one per source (essential mode)
            if info is None:
                continue
            tag = f"t{info['src'] - res.t_idx:+d}"
            if info.get("failed"):
                pose_lines.append(f"  {tag}: E failed -> GT")
            else:
                extra = (f" inl {info['n_inliers']}" if "n_inliers" in info
                         else f" |t|d {info['t_err_cm']:.1f}cm" if "t_err_cm" in info else "")
                pose_lines.append(f"  {tag} vs GT: rot {info['rot_err']:.3f} "
                                  f"tdir {info['tdir_err']:.3f}deg{extra}")
        if not res.fused and self.cfg.source_method == "gaps":
            g = self._active_gap()
            sel_line = (f"src sel: gaps  active {g} ({'t-' if g >= 0 else 't+'}{abs(g)})  "
                        f"[{self.active_src + 1}/{len(self.cfg.source_gaps)}]  (, . to switch)")
        else:
            sel_line = f"src sel: {self.cfg.source_method}"
        lines = [
            f"target={res.t_idx}  {src_label}  baseline={res.baseline:.3f} m",
            sel_line,
            f"display state: {state}   refined: {'yes' if res.refined else 'no'}",
            *pose_lines,
            "",
            "--- timings (ms) ---",
            f"load {tm['load_ms']:.1f} | flow {tm['flow_ms']:.1f} | depth {tm['depth_before_ms']:.1f}",
            *( [f"net (CNN) {tm['net_ms']:.1f}"] if tm.get('net_ms') else [] ),
            f"refine {tm['refine_ms']:.1f} | depth_after {tm['depth_after_ms']:.1f}",
            "",
            "--- proposal stats ---",
            f"mean conf: before {res.conf_before.mean():.3f}"
            + (f"  after {res.conf_after.mean():.3f}" if res.refined else ""),
            f"valid depth (>0): {valid_pct:.1f}%   FB-consistent: {fb_pct:.1f}%",
            f"median depth: {np.median(depth[valid]) if valid.any() else float('nan'):.1f} m",
            f"parallax-gated (>={self.cfg.parallax_gate_deg:.1f}deg): {gate_pct:.1f}% of px",
        ]
        if res.fused:
            nmap = res.n_sources_map
            multi = nmap >= 2
            disputed = 100.0 * ((res.disagreement_map > self.cfg.fusion_chi2_tau) & multi).mean()
            lines += [
                "",
                f"--- fusion (sources t-{res.fused_src}) ---",
                f"pixels with >=2 sources: {100.0 * multi.mean():.1f}%  (rest single-source)",
                f"disputed (sources disagree >{self.cfg.fusion_chi2_tau:.0f}sigma): {disputed:.1f}%  -> dropped",
            ]
        m = self.last_metrics
        if m is not None:
            a, pp, pf = m["all"], m["par"], m["parfb"]
            ug = m["unc"]
            ugf = m["uncfb"]
            gate_pct_lbl = f"{m['unc_gate'] * 100:.0f}%"
            ic = m["img_cov"]
            gt_src = "annotated GT" if self.cfg.gt_source == "annotated" else "LiDAR"
            matched_pct = 100.0 * a["n"] / max(1, m["n_lidar"])
            # per-gate % here = GT coverage (of the GT points, how many survive the gate).
            lines += [
                "",
                f"--- depth error vs {gt_src} [{m['state']}] ---",
                f"GT pts w/ valid depth: {a['n']}/{m['n_lidar']} ({matched_pct:.0f}% of GT)",
                "(per-gate % = of GT points)",
                f"all      GT{a['coverage']:.0f}%: AbsRel {a['absrel']:.3f} RMSE {a['rmse']:.2f}m d1 {a['d1']:.3f}",
                f"par      GT{pp['coverage']:.0f}%: AbsRel {pp['absrel']:.3f} RMSE {pp['rmse']:.2f}m d1 {pp['d1']:.3f}",
                f"par+fb   GT{pf['coverage']:.0f}%: AbsRel {pf['absrel']:.3f} RMSE {pf['rmse']:.2f}m d1 {pf['d1']:.3f}",
                f"unc<{gate_pct_lbl} GT{ug['coverage']:.0f}%: AbsRel {ug['absrel']:.3f} RMSE {ug['rmse']:.2f}m d1 {ug['d1']:.3f}",
                f"*OUT(unc+fb) GT{ugf['coverage']:.0f}%: AbsRel {ugf['absrel']:.3f} RMSE {ugf['rmse']:.2f}m d1 {ugf['d1']:.3f}",
                "",
                "--- output density (% of IMAGE) ---",
                f"valid {ic['all']:.0f}%  par {ic['par']:.0f}%  par+fb {ic['parfb']:.0f}%",
                f"unc<{gate_pct_lbl} {ic['unc']:.0f}%  *OUT(unc+fb) {ic['uncfb']:.0f}%",
            ]
            if "calib" in m:
                lines += ["", f"--- uncertainty calibration (FB, n={m['n_cal']}) ---",
                          "predicted -> actual median rel.err"]
                for label, cnt, act in m["calib"]:
                    act_s = f"{act * 100:5.1f}%" if np.isfinite(act) else "  n/a"
                    lines.append(f"  pred {label:>6}: actual {act_s}  (n={cnt})")
                lines.append(f"coverage within 1sigma: {m['coverage1']:.0f}%  (ideal ~68%)")
        if res.refined and res.fused and res.fused_refine_info:
            # per-source refinement: each pair refined independently (vs GT, before->after)
            lines += ["", "--- per-source refine (vs GT) ---"]
            for ri in res.fused_refine_info:
                lines.append(f"  t{ri['src'] - res.t_idx:+d}: rot {ri['rot_b']:.3f}->{ri['rot_a']:.3f}  "
                             f"tdir {ri['tdir_b']:.3f}->{ri['tdir_a']:.3f}deg")
        elif res.refined:
            rot = _rel_rot_angle_deg(res.R_after, res.R_before)
            tdir = _vec_angle_deg(res.t_after, res.t_before)
            # error vs GT, before -> after refinement (does it get CLOSER to truth?)
            R_gt, t_gt = kio.relative_pose(self.engine.poses, res.t_idx, res.s_idx)
            R_gt = R_gt.cpu().numpy(); t_gt = t_gt.cpu().numpy()
            rb = _rel_rot_angle_deg(res.R_before, R_gt); ra = _rel_rot_angle_deg(res.R_after, R_gt)
            tb = _vec_angle_deg(res.t_before, t_gt); ta = _vec_angle_deg(res.t_after, t_gt)
            lines += [
                "",
                "--- refinement delta ---",
                f"rotation moved {rot:.4f} deg",
                f"transl. dir moved {tdir:.4f} deg",
                f"|t| {np.linalg.norm(res.t_before):.3f} -> {np.linalg.norm(res.t_after):.3f} m",
                f"vs GT: rot {rb:.3f}->{ra:.3f}  tdir {tb:.3f}->{ta:.3f} deg",
            ]
            if self.engine._last_refine_active is not None:
                na, nt, desc = self.engine._last_refine_active
                lines.append(f"frozen support {na} px ({100.0 * na / nt:.0f}%) [{desc}]")
        y = put_text_lines(panel, lines, 8, y, CLR_WHITE, scale=0.40, dy=17, max_width=mw)
        y += 8

        if self.inspect_lines:
            cv2.rectangle(panel, (4, y - 14), (w - 6, min(height - 4, y + 14 + 16 * len(self.inspect_lines))),
                          (35, 35, 35), -1)
            y = put_text_lines(panel, ["--- inspected pixel ---"] + self.inspect_lines,
                               8, y, CLR_MAGENTA, scale=0.38, dy=16, max_width=mw)

        put_text_lines(panel, [
            "n/b step  , . source  o pose  F fusion  N net-fusion  m trusted  u unc/par",
            "e refine  t before/after  f fb-dim  g neg  c conf-cmap  P panel  q quit",
        ], 8, height - 30, CLR_CYAN, scale=0.38, dy=15, max_width=mw)
        return panel

    # ---- GT (LiDAR / dense annotated) ----
    def _gt_P_rect(self):
        """Cached {camera_id: P_rect} for the cameras involved in GT transfer.
        Only needed when reprojecting annotated GT to a different working camera."""
        cache = getattr(self, "_gt_prect_cache", None)
        if cache is None:
            cache = {}
            if self.cfg.calib_cam_to_cam is not None:
                gt_cam = self.cfg.gt_camera or self.cfg.camera
                for cam in {"00", self.cfg.camera, gt_cam}:
                    P, _ = load_raw_kitti_cam_calib(Path(self.cfg.calib_cam_to_cam), camera=cam)
                    cache[cam] = P
            self._gt_prect_cache = cache
        return cache

    def _load_annotated_uvz(self, frame: int, image_shape):
        """KITTI dense annotated GT as (uv, z) points in the WORKING camera frame,
        so the existing metric/window/inspection machinery applies unchanged but with
        dense, cleaned GT. Reprojects cam2->work_camera when they differ."""
        from gt_depth import load_gt_for_camera
        if self.cfg.gt_depth_dir is None:
            return np.empty((0, 2)), np.empty((0,))
        gt_cam = self.cfg.gt_camera or self.cfg.camera
        depth = load_gt_for_camera(
            Path(self.cfg.gt_depth_dir), gt_cam, self.cfg.camera, frame,
            self._gt_P_rect(), digits=self.cfg.image_digits,
            offset=self.cfg.annotated_frame_offset,
        )
        if depth is None:
            return np.empty((0, 2)), np.empty((0,))
        H, W = image_shape[:2]
        if depth.shape[:2] != (H, W):
            depth = depth[:H, :W]
        valid = (depth > self.cfg.min_lidar_depth) & (depth < self.cfg.max_lidar_depth)
        vs, us = np.nonzero(valid)
        z = depth[vs, us].astype(np.float64)
        uv = np.stack([us.astype(np.float64), vs.astype(np.float64)], axis=1)
        return uv, z

    def _load_lidar(self, frame: int, image_shape):
        if self.cfg.gt_source == "annotated":
            return self._load_annotated_uvz(frame, image_shape)
        if self.lidar_projection is None or self.cfg.velodyne_dir is None:
            return np.empty((0, 2)), np.empty((0,))
        digits = self.cfg.lidar_digits if self.cfg.lidar_digits is not None else self.cfg.image_digits
        path = Path(self.cfg.velodyne_dir) / f"{frame:0{digits}d}.bin"
        if not path.exists():
            return np.empty((0, 2)), np.empty((0,))
        T_cam0_velo, R_rect_4, P_rect = self.lidar_projection
        velo = load_velodyne_bin(path)
        uv, z, _ = project_velodyne_to_image(
            velo, T_cam0_velo, R_rect_4, P_rect, image_shape,
            min_depth_m=self.cfg.min_lidar_depth, max_depth_m=self.cfg.max_lidar_depth,
        )
        return uv, z

    def _show_lidar(self, res: Optional[FrameResult], uv, z):
        if self.lidar_projection is None and self.cfg.gt_source != "annotated":
            return
        img = self.engine.load_gray(self.frame)
        canvas = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        n = len(z)
        if n > 0:
            step = max(1, n // self.cfg.max_lidar_vis_points)
            idx = np.arange(0, n, step)
            z_norm = np.clip((z[idx] - self.cfg.min_lidar_depth)
                             / max(1e-6, self.cfg.max_lidar_depth - self.cfg.min_lidar_depth), 0, 1)
            code = (255 * (1.0 - z_norm)).astype(np.uint8).reshape(-1, 1)
            cols = cv2.applyColorMap(code, cv2.COLORMAP_JET).reshape(-1, 3)
            for p, col in zip(uv[idx], cols):
                cv2.circle(canvas, (int(round(p[0])), int(round(p[1]))), 2,
                           tuple(int(c) for c in col), -1, cv2.LINE_AA)
        if self.selected_lidar_index is not None and 0 <= self.selected_lidar_index < n:
            p = uv[self.selected_lidar_index]
            x, y = int(round(p[0])), int(round(p[1]))
            cv2.circle(canvas, (x, y), 7, CLR_MAGENTA, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{z[self.selected_lidar_index]:.2f}m", (x + 8, max(14, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, CLR_MAGENTA, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 24), (0, 0, 0), -1)
        src = "Dense annotated GT" if self.cfg.gt_source == "annotated" else "Projected LiDAR"
        cv2.putText(canvas, f"{src} | frame {self.frame} | points {n} | near=red",
                    (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, CLR_WHITE, 1, cv2.LINE_AA)
        self.last_lidar_shape = canvas.shape[:2]
        cv2.imshow(LIDAR_WINDOW, canvas)

    # ---- mouse ----
    def _map_click(self, x, y, disp_shape):
        if disp_shape is None:
            return float(x), float(y)
        if self.cfg.mouse_coordinate_mode == "resize":
            s = max(self.cfg.resize, 1e-6)
            return float(x) / s, float(y) / s
        return float(x), float(y)

    def _on_main_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.img_hw is None or not self.panels_y0:
            return
        cx, cy = self._map_click(x, y, self.last_main_shape)
        H, W = self.img_hw
        if cx >= W:  # in the side dashboard panel
            return
        u = int(round(cx))
        v = None
        for y0 in self.panels_y0:          # find which stacked panel was clicked
            if y0 <= cy < y0 + H:
                v = int(round(cy - y0))
                break
        if v is None or not (0 <= u < W and 0 <= v < H):
            return
        self._inspect(u, v)

    def _on_lidar_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.last_lidar_uv.size == 0:
            return
        cx, cy = self._map_click(x, y, self.last_lidar_shape)
        d = np.linalg.norm(self.last_lidar_uv - np.array([[cx, cy]]), axis=1)
        k = int(np.argmin(d))
        rad = max(self.cfg.lidar_radius_px, self.cfg.lidar_click_radius)
        if d[k] <= rad:
            self.selected_lidar_index = k
            u, v = self.last_lidar_uv[k]
            print(f"\n[LiDAR] frame={self.frame} idx={k} u={u:.1f} v={v:.1f} "
                  f"Z={self.last_lidar_z[k]:.2f}m dist={d[k]:.2f}px\n")
            self.refresh()

    def _inspect(self, u, v):
        res = self.cache.get(self.frame)
        if res is None:
            return
        flow = res.flow
        du, dv = flow[v, u, 0], flow[v, u, 1]
        fb_ok = bool(res.fb_mask[v, u])
        depth, conf, err, parallax, state = self._state_maps(res)
        par = float(parallax[v, u])
        gate_ok = par >= self.cfg.parallax_gate_deg and depth[v, u] > 0
        u_rel = float(self._unc_rel(np.array([par]))[0]) if depth[v, u] > 0 else float("nan")
        sig_m = u_rel * depth[v, u] if depth[v, u] > 0 else float("nan")

        # nearest LiDAR
        lidar_str = "n/a"
        if self.last_lidar_uv.size > 0:
            d = np.linalg.norm(self.last_lidar_uv - np.array([[u, v]]), axis=1)
            k = int(np.argmin(d))
            if d[k] <= self.cfg.lidar_radius_px:
                lz = float(self.last_lidar_z[k])
                dd = depth[v, u]
                rel = abs(dd - lz) / max(lz, 1e-6) if dd > 0 else float("nan")
                lidar_str = f"{lz:.2f}m (d={d[k]:.1f}px) diff {dd - lz:+.2f}m ({rel:.0%})"
                self.selected_lidar_index = k

        print("=" * 64)
        print(f"pixel (u,v)=({u},{v})  [{state}]  target {res.t_idx} -> source {res.s_idx}")
        print(f"  flow (du,dv)=({du:+.2f},{dv:+.2f}) -> p'=({u + du:.1f},{v + dv:.1f})  FB-consistent={fb_ok}")
        print(f"  depth d*={depth[v, u]:+.3f} m{'  (NEGATIVE/invalid)' if depth[v, u] <= 0 else ''}")
        print(f"  reproj err={err[v, u]:.3f} px   confidence={conf[v, u]:.3f}")
        print(f"  parallax={par:.3f} deg   gate({self.cfg.parallax_gate_deg:.1f}deg) {'PASS' if gate_ok else 'FAIL'}"
              + ("  (effective, fused)" if res.fused else ""))
        print(f"  predicted uncertainty: +/-{u_rel * 100:.1f}%  (+/-{sig_m:.2f} m)   <- compare to LiDAR diff below")
        if res.fused:
            print(f"  FUSED: {int(res.n_sources_map[v, u])} sources, disagreement={res.disagreement_map[v, u]:.2f} sigma"
                  f"{'  (DISPUTED->dropped)' if res.disagreement_map[v, u] > self.cfg.fusion_chi2_tau and res.n_sources_map[v, u] >= 2 else ''}")
        if res.refined:
            print(f"  before: depth={res.depth_before[v, u]:+.3f} conf={res.conf_before[v, u]:.3f} par={res.parallax_before[v, u]:.3f}")
            print(f"  after : depth={res.depth_after[v, u]:+.3f} conf={res.conf_after[v, u]:.3f} par={res.parallax_after[v, u]:.3f}")
        print(f"  nearest LiDAR: {lidar_str}")
        print("=" * 64)

        self.marker_uv = (u, v)
        self.inspect_lines = [
            f"(u,v)=({u},{v}) [{state}]",
            f"flow ({du:+.1f},{dv:+.1f}) fb={fb_ok}",
            f"depth {depth[v, u]:+.2f}m err {err[v, u]:.2f}px",
            f"conf {conf[v, u]:.3f}  par {par:.2f}deg {'OK' if gate_ok else 'gated'}",
            f"pred unc +/-{u_rel * 100:.1f}% (+/-{sig_m:.2f}m)",
            f"lidar {lidar_str}",
        ]
        self.refresh()

    def _screenshot(self):
        res = self.cache.get(self.frame)
        if res is None:
            print("[info] nothing to screenshot")
            return
        path = self.cfg.output_root / f"flow2depth_frame{self.frame:06d}_{'after' if self.show_after and res.refined else 'before'}.png"
        left, _ = self._compose_left(res)
        out = np.hstack([left, self._make_panel(left.shape[0], res)])
        cv2.imwrite(str(path), out)
        print(f"[saved] {path}")


# ============================================================
# CLI
# ============================================================

def parse_args() -> Config:
    cfgp = argparse.ArgumentParser(add_help=False)
    cfgp.add_argument("--config", type=Path, action="append", default=[])
    cfg_ns, remaining = cfgp.parse_known_args()

    p = argparse.ArgumentParser(description=__doc__, parents=[cfgp],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Config()
    p.add_argument("--img-dir", type=Path, default=d.img_dir)
    p.add_argument("--calib", type=Path, default=d.calib)
    p.add_argument("--poses", type=Path, default=d.poses)
    p.add_argument("--image-digits", type=int, default=d.image_digits)
    p.add_argument("--cam", type=str, default=d.cam)
    p.add_argument("--velodyne-dir", type=Path, default=d.velodyne_dir)
    p.add_argument("--lidar-digits", type=int, default=d.lidar_digits)
    p.add_argument("--calib-velo-to-cam", type=Path, default=d.calib_velo_to_cam)
    p.add_argument("--calib-cam-to-cam", type=Path, default=d.calib_cam_to_cam)
    p.add_argument("--camera", type=str, default=d.camera)
    p.add_argument("--gt-source", choices=["velodyne", "annotated"], default=d.gt_source)
    p.add_argument("--gt-depth-dir", type=Path, default=d.gt_depth_dir)
    p.add_argument("--gt-camera", type=str, default=d.gt_camera)
    p.add_argument("--annotated-frame-offset", type=int, default=d.annotated_frame_offset)
    p.add_argument("--min-lidar-depth", type=float, default=d.min_lidar_depth)
    p.add_argument("--max-lidar-depth", type=float, default=d.max_lidar_depth)
    p.add_argument("--max-lidar-vis-points", type=int, default=d.max_lidar_vis_points)
    p.add_argument("--lidar-radius-px", type=float, default=d.lidar_radius_px)
    p.add_argument("--lidar-click-radius", type=float, default=d.lidar_click_radius)
    p.add_argument("--start", type=int, default=d.start)
    p.add_argument("--end-frame", type=int, default=d.end_frame)
    p.add_argument("--baseline-thresh", type=float, default=d.baseline_thresh)
    p.add_argument("--max-lookback", type=int, default=d.max_lookback)
    p.add_argument("--source-method", choices=["baseline", "gaps"], default=d.source_method)
    p.add_argument("--source-gaps", type=int, nargs="+", default=list(d.source_gaps))
    p.add_argument("--flow-method", choices=["farneback", "dis", "raft"], default=d.flow_method)
    p.add_argument("--fb-thresh", type=float, default=d.fb_thresh)
    p.add_argument("--dis-preset", choices=["ultrafast", "fast", "medium"], default=d.dis_preset)
    p.add_argument("--raft-weights", choices=["kitti", "sintel", "things"], default=d.raft_weights)
    p.add_argument("--raft-num-updates", type=int, default=d.raft_num_updates)
    p.add_argument("--raft-scale", type=float, default=d.raft_scale)
    p.add_argument("--raft-color", dest="raft_color", action="store_true", default=d.raft_color)
    p.add_argument("--no-raft-color", dest="raft_color", action="store_false")
    p.add_argument("--sigma", type=float, default=d.sigma)
    p.add_argument("--min-depth", type=float, default=d.min_depth)
    p.add_argument("--max-depth", type=float, default=d.max_depth)
    p.add_argument("--parallax-gate-deg", type=float, default=d.parallax_gate_deg)
    p.add_argument("--parallax-vis-max-deg", type=float, default=d.parallax_vis_max_deg)
    p.add_argument("--no-metrics-fb-gate", dest="metrics_use_fb_gate", action="store_false", default=d.metrics_use_fb_gate)
    p.add_argument("--sigma-flow-px", type=float, default=d.sigma_flow_px)
    p.add_argument("--unc-vis-max", type=float, default=d.unc_vis_max)
    p.add_argument("--unc-gate", type=float, default=d.unc_gate)
    p.add_argument("--fusion", action="store_true", default=d.fusion)
    p.add_argument("--fusion-method", choices=["ivw", "select"], default=d.fusion_method)
    p.add_argument("--fusion-gaps", type=int, nargs="+", default=list(d.fusion_gaps))
    p.add_argument("--fusion-sigma-flow", type=float, nargs="+", default=list(d.fusion_sigma_flow))
    p.add_argument("--fusion-min-baseline", type=float, default=d.fusion_min_baseline)
    p.add_argument("--fusion-chi2-tau", type=float, default=d.fusion_chi2_tau)
    p.add_argument("--fusion-net-ckpt", type=Path, default=d.fusion_net_ckpt)
    p.add_argument("--fusion-net-variant", choices=["paper", "ours"], default=d.fusion_net_variant)
    p.add_argument("--refine-backend", choices=["adam", "lbfgsb"], default=d.refine_backend)
    p.add_argument("--refine-iters", type=int, default=d.refine_iters)
    p.add_argument("--refine-lr", type=float, default=d.refine_lr)
    p.add_argument("--refine-maxiter", type=int, default=d.refine_maxiter)
    p.add_argument("--refine-subsample", type=int, default=d.refine_subsample)
    p.add_argument("--auto-refine", action="store_true", default=d.auto_refine)
    p.add_argument("--pose-source", choices=["gt", "oxts", "essential"], default=d.pose_source)
    p.add_argument("--oxts-dir", type=Path, default=d.oxts_dir)
    p.add_argument("--calib-imu-to-velo", type=Path, default=d.calib_imu_to_velo)
    p.add_argument("--no-fb-gate", dest="refine_use_fb_gate", action="store_false", default=d.refine_use_fb_gate)
    p.add_argument("--no-depth-gate", dest="refine_depth_gate", action="store_false", default=d.refine_depth_gate)
    p.add_argument("--no-parallax-gate", dest="refine_use_parallax_gate", action="store_false", default=d.refine_use_parallax_gate)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default=d.device)
    p.add_argument("--resize", type=float, default=d.resize)
    p.add_argument("--side-panel-width", type=int, default=d.side_panel_width)
    p.add_argument("--mouse-coordinate-mode", choices=["raw", "resize"], default=d.mouse_coordinate_mode)
    p.add_argument("--inspect-radius", type=float, default=d.inspect_radius)
    p.add_argument("--cache-size", type=int, default=d.cache_size)
    p.add_argument("--output-root", type=Path, default=d.output_root)

    if cfg_ns.config:
        p.set_defaults(**load_argparse_defaults(cfg_ns.config))
    a = p.parse_args(remaining)

    return Config(
        img_dir=a.img_dir, calib=a.calib, poses=a.poses, image_digits=a.image_digits, cam=a.cam,
        velodyne_dir=a.velodyne_dir, lidar_digits=a.lidar_digits,
        calib_velo_to_cam=a.calib_velo_to_cam, calib_cam_to_cam=a.calib_cam_to_cam,
        calib_imu_to_velo=a.calib_imu_to_velo, oxts_dir=a.oxts_dir, camera=a.camera,
        gt_source=a.gt_source, gt_depth_dir=a.gt_depth_dir, gt_camera=a.gt_camera,
        annotated_frame_offset=a.annotated_frame_offset,
        min_lidar_depth=a.min_lidar_depth, max_lidar_depth=a.max_lidar_depth,
        max_lidar_vis_points=a.max_lidar_vis_points, lidar_radius_px=a.lidar_radius_px,
        lidar_click_radius=a.lidar_click_radius,
        start=a.start, end_frame=a.end_frame,
        baseline_thresh=a.baseline_thresh, max_lookback=a.max_lookback,
        source_method=a.source_method,
        source_gaps=(tuple(a.source_gaps) if isinstance(a.source_gaps, (list, tuple))
                     else (int(a.source_gaps),)),
        flow_method=a.flow_method, fb_thresh=a.fb_thresh, dis_preset=a.dis_preset,
        raft_weights=a.raft_weights, raft_num_updates=a.raft_num_updates, raft_scale=a.raft_scale,
        raft_color=a.raft_color,
        sigma=a.sigma, min_depth=a.min_depth, max_depth=a.max_depth,
        parallax_gate_deg=a.parallax_gate_deg, parallax_vis_max_deg=a.parallax_vis_max_deg,
        metrics_use_fb_gate=a.metrics_use_fb_gate,
        sigma_flow_px=a.sigma_flow_px, unc_vis_max=a.unc_vis_max, unc_gate=a.unc_gate,
        fusion=a.fusion, fusion_method=a.fusion_method, fusion_gaps=tuple(a.fusion_gaps),
        fusion_sigma_flow=tuple(a.fusion_sigma_flow),
        fusion_min_baseline=a.fusion_min_baseline, fusion_chi2_tau=a.fusion_chi2_tau,
        fusion_net_ckpt=a.fusion_net_ckpt, fusion_net_variant=a.fusion_net_variant,
        refine_backend=a.refine_backend, refine_iters=a.refine_iters, refine_lr=a.refine_lr,
        refine_maxiter=a.refine_maxiter, refine_subsample=a.refine_subsample, auto_refine=a.auto_refine,
        pose_source=a.pose_source,
        refine_use_fb_gate=a.refine_use_fb_gate, refine_depth_gate=a.refine_depth_gate,
        refine_use_parallax_gate=a.refine_use_parallax_gate,
        device=a.device,
        resize=a.resize, side_panel_width=a.side_panel_width,
        mouse_coordinate_mode=a.mouse_coordinate_mode, inspect_radius=a.inspect_radius,
        cache_size=a.cache_size, output_root=a.output_root,
    )


def print_controls():
    print("""
Controls:
  n/d/right  next frame        b/a/left  previous frame
  , / .      prev/next source  (the < > keys; source_method='gaps', single-source view)
  o          cycle pose source (gt / oxts / essential)   F  toggle fusion (classical)
  N          toggle network fusion (the trained CNN; needs fusion_net_ckpt)
  e          refine current    R         toggle auto-refine
  t          before/after      f         dim FB-inconsistent
  g          highlight neg     c         confidence colormap
  P          parallax panel    m         trusted-depth mask    u  unc/par panel
  s          screenshot        h         help                  q/ESC  quit
  click main : inspect pixel   click lidar : inspect LiDAR point
""")


def main():
    cfg = parse_args()
    print("\n=============== flow2depth ONLINE viewer ===============")
    print("img_dir:", cfg.img_dir)
    print("calib  :", cfg.calib)
    print("poses  :", cfg.poses)
    print("flow   :", cfg.flow_method,
          (f"({cfg.raft_weights}, scale={cfg.raft_scale})" if cfg.flow_method == "raft" else ""),
          "| refine:", cfg.refine_backend, "| auto_refine:", cfg.auto_refine)
    print("refine support gates: fb=%s depth=%s parallax=%s (frozen at init)"
          % (cfg.refine_use_fb_gate, cfg.refine_depth_gate, cfg.refine_use_parallax_gate))
    print("=======================================================\n")
    OnlineViewer(cfg).run()


if __name__ == "__main__":
    main()
