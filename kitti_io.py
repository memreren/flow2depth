"""
KITTI odometry I/O + source-frame selection.

Handles the three on-disk formats you have:
  - poses/04.txt   : one line per frame, 12 floats = top 3 rows of a 4x4
                     camera-to-world matrix (row-major). X_world = T @ X_cam.
  - sequences/04/calib.txt : P0..P3 (3x4 rectified projection matrices) + Tr.
                     For image_00 (cam0, the reference grayscale camera),
                     intrinsics are simply K = P0[:3,:3].
  - image_00/data/0000000000.png ... : the grayscale frames.

Also implements the paper's source-frame selection (Sec IV-A): for a target
frame t, walk backward and pick the SMALLEST k such that the camera has
translated more than `baseline_thresh` meters (0.8 m for KITTI). Because we
use GT poses, that distance is in real metres, so triangulated depth comes
out in real metric scale.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch


# --------------------------------------------------------------------------
# Poses
# --------------------------------------------------------------------------

def load_poses(poses_path: str) -> torch.Tensor:
    """
    Returns (N,4,4) tensor of camera-to-world matrices, one per frame.
    Each line of the file is 12 floats (3x4), we append [0,0,0,1].
    """
    raw = np.loadtxt(poses_path).reshape(-1, 3, 4)
    N = raw.shape[0]
    T = np.tile(np.eye(4, dtype=np.float64), (N, 1, 1))
    T[:, :3, :4] = raw
    return torch.tensor(T, dtype=torch.float32)


def camera_centers(poses: torch.Tensor) -> torch.Tensor:
    """Camera center in world coords for each frame = translation col of c2w."""
    return poses[:, :3, 3]  # (N,3)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def load_calib_K(calib_path: str, cam: str = "P0") -> torch.Tensor:
    """
    Parse calib.txt and return the (3,3) intrinsic matrix for the chosen
    projection matrix (default P0 = cam0 = image_00, the reference camera).
    """
    K = None
    with open(calib_path, "r") as f:
        for line in f:
            if line.startswith(cam + ":"):
                vals = np.array(line.split()[1:], dtype=np.float64).reshape(3, 4)
                K = vals[:3, :3]
                break
    if K is None:
        raise ValueError(f"{cam} not found in {calib_path}")
    return torch.tensor(K, dtype=torch.float32)


def load_calib_P(calib_path: str, cam: str = "P2") -> torch.Tensor:
    """
    Parse calib.txt and return the FULL (3,4) projection matrix for `cam`.
    Needed (vs load_calib_K) for the 4th column = baseline, which is what the
    cam0->cam_xx pose conjugation uses (c = -K^-1 P[:,3]).
    """
    with open(calib_path, "r") as f:
        for line in f:
            if line.startswith(cam + ":"):
                vals = np.array(line.split()[1:], dtype=np.float64).reshape(3, 4)
                return torch.tensor(vals, dtype=torch.float32)
    raise ValueError(f"{cam} not found in {calib_path}")


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------

def image_path(image_dir: str, frame_idx: int) -> str:
    """KITTI raw frames are zero-padded to 10 digits: 0000000000.png ..."""
    return os.path.join(image_dir, f"{frame_idx:010d}.png")


def load_gray(image_dir: str, frame_idx: int) -> np.ndarray:
    """Load a frame as a float32 grayscale array in [0,255]. Uses cv2."""
    import cv2
    path = image_path(image_dir, frame_idx)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img.astype(np.float32)


def count_frames(image_dir: str) -> int:
    """Number of NNNNNNNNNN.png frames present in the image dir."""
    return len([f for f in os.listdir(image_dir) if f.endswith(".png")])


# --------------------------------------------------------------------------
# Relative pose target -> source  (X_s = R_ts X_t + t_ts)
# --------------------------------------------------------------------------

def relative_pose(poses: torch.Tensor, t_idx: int, s_idx: int):
    """
    Given the (N,4,4) camera-to-world poses, return (R_ts, t_ts) mapping a
    point from target-cam frame into source-cam frame:
        X_s = (T_w_s^{-1} @ T_w_t) @ X_t
    """
    T_w_t = poses[t_idx]
    T_w_s = poses[s_idx]
    T_ts = torch.inverse(T_w_s) @ T_w_t
    return T_ts[:3, :3], T_ts[:3, 3]


# --------------------------------------------------------------------------
# Source-frame selection (paper Sec IV-A)
# --------------------------------------------------------------------------

def find_backward_source(
    centers: torch.Tensor,
    t_idx: int,
    baseline_thresh: float = 0.8,
    max_lookback: int = 20,
):
    """
    Walk backward from t_idx and return the smallest k>=1 such that
    ||O_{t-k} - O_t|| > baseline_thresh.

    Returns (s_idx, baseline) or (None, best_baseline_seen) if no frame within
    max_lookback clears the threshold (e.g. the car is stopped/slow).
    """
    O_t = centers[t_idx]
    best = 0.0
    for k in range(1, max_lookback + 1):
        s = t_idx - k
        if s < 0:
            break
        baseline = torch.norm(centers[s] - O_t).item()
        best = max(best, baseline)
        if baseline > baseline_thresh:
            return s, baseline
    return None, best


def find_directional_source(
    centers: torch.Tensor,
    t_idx: int,
    sign: int,
    baseline_thresh: float = 0.8,
    max_lookback: int = 20,
):
    """Generalization of find_backward_source to either direction (paper Sec IV-A, but
    applied forward too for our symmetric one-past-one-future setup).

    sign follows the gap convention (source = t_idx - sign*k):
        sign = +1 -> walk BACKWARD (past frames  t-1, t-2, ...)
        sign = -1 -> walk FORWARD  (future frames t+1, t+2, ...)
    Returns the nearest frame whose baseline to t exceeds baseline_thresh, as
    (s_idx, baseline), or (None, best_baseline_seen) if none within max_lookback clears it.
    """
    O_t = centers[t_idx]
    n = centers.shape[0]
    best = 0.0
    for k in range(1, max_lookback + 1):
        s = t_idx - sign * k
        if s < 0 or s >= n:
            break
        baseline = torch.norm(centers[s] - O_t).item()
        best = max(best, baseline)
        if baseline > baseline_thresh:
            return s, baseline
    return None, best


# --------------------------------------------------------------------------
# LiDAR projection + raw-calib loaders (vendored from sparse_depth.kitti_io so
# this repo is self-contained). Used by the viewer's projected-LiDAR window and
# by the raw-drive (non-odometry) calibration fallback.
# --------------------------------------------------------------------------

def read_kitti_calib_file(path: Path):
    """Parse numeric entries from a KITTI calibration text file (key: v0 v1 ...)."""
    data = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            vals = value.strip().split()
            if vals:
                try:
                    data[key] = np.array([float(v) for v in vals], dtype=np.float64)
                except ValueError:
                    continue    # raw KITTI files also carry metadata (dates, etc.)
    return data


def make_4x4_from_R_T(R_flat, T_flat) -> np.ndarray:
    """Build a homogeneous 4x4 transform from flattened KITTI R (9) / T (3) entries."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R_flat, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(T_flat, dtype=np.float64).reshape(3)
    return T


def load_raw_kitti_velo_to_cam(calib_velo_to_cam_path: Path) -> np.ndarray:
    """Load raw KITTI Velodyne-to-camera-0 transform (from R and T entries)."""
    data = read_kitti_calib_file(calib_velo_to_cam_path)
    if "R" not in data or "T" not in data:
        raise KeyError(f"Expected R and T in {calib_velo_to_cam_path}")
    return make_4x4_from_R_T(data["R"], data["T"])


def load_raw_kitti_cam_calib(calib_cam_to_cam_path: Path, camera: str = "00") -> Tuple[np.ndarray, np.ndarray]:
    """Load raw KITTI rectified projection matrix P_rect_<camera> and rectification R_rect."""
    data = read_kitti_calib_file(calib_cam_to_cam_path)
    p_key_candidates = [f"P_rect_{camera}", f"P{int(camera)}", f"P{camera}"]
    r_key_candidates = [f"R_rect_{camera}", "R_rect_00", "R_rect"]

    P_rect = None
    for key in p_key_candidates:
        if key in data:
            P_rect = np.asarray(data[key], dtype=np.float64).reshape(3, 4)
            break
    if P_rect is None:
        raise KeyError(f"Could not find projection matrix for camera {camera}")

    R_rect_3 = None
    for key in r_key_candidates:
        if key in data:
            R_rect_3 = np.asarray(data[key], dtype=np.float64).reshape(3, 3)
            break
    if R_rect_3 is None:
        R_rect_3 = np.eye(3, dtype=np.float64)

    R_rect_4 = np.eye(4, dtype=np.float64)
    R_rect_4[:3, :3] = R_rect_3
    return P_rect, R_rect_4


def load_odometry_lidar_projection(calib_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (T_cam0_velo, R_rect_4, P_rect) from an odometry calib file that carries Tr."""
    data = read_kitti_calib_file(calib_path)
    if "P0" not in data:
        raise KeyError(f"Could not find P0 in {calib_path}")
    P_rect = np.asarray(data["P0"], dtype=np.float64).reshape(3, 4)
    R_rect_4 = np.eye(4, dtype=np.float64)

    tr_key = None
    for key in ("Tr", "Tr_velo_to_cam", "Tr_velo_cam"):
        if key in data:
            tr_key = key
            break
    if tr_key is None:
        raise KeyError(
            f"{calib_path} has no Tr/Tr_velo_to_cam. Provide raw calib files "
            "with --calib-velo-to-cam and --calib-cam-to-cam, or skip LiDAR."
        )

    vals = np.asarray(data[tr_key], dtype=np.float64)
    T_cam0_velo = np.eye(4, dtype=np.float64)
    T_cam0_velo[:3, :] = vals.reshape(3, 4)
    return T_cam0_velo, R_rect_4, P_rect


def load_velodyne_bin(path: Path) -> np.ndarray:
    """Load one KITTI Velodyne .bin as an (N,4) float64 array of x,y,z,reflectance."""
    pts = np.fromfile(str(path), dtype=np.float32)
    if pts.size % 4 != 0:
        raise ValueError(f"Velodyne file has invalid size: {path}")
    return pts.reshape(-1, 4).astype(np.float64)


def project_velodyne_to_image(
    velo_points: np.ndarray,
    T_cam0_velo: np.ndarray,
    R_rect_4: np.ndarray,
    P_rect: np.ndarray,
    image_shape,
    min_depth_m: float = 1.0,
    max_depth_m: float = 120.0,
):
    """Project Velodyne points into a rectified camera image.

    Returns (uv (M,2), z (M,), rect_xyz (M,3)) for the points that fall in front
    of the camera, within [min_depth_m, max_depth_m], and inside the image."""
    h, w = image_shape[:2]
    xyz = velo_points[:, :3]
    xyz_h = np.hstack([xyz, np.ones((xyz.shape[0], 1), dtype=np.float64)]).T
    rect_h = R_rect_4 @ (T_cam0_velo @ xyz_h)
    rect_xyz = rect_h[:3, :].T
    z_rect = rect_xyz[:, 2]
    proj = P_rect @ rect_h
    u = proj[0, :] / (proj[2, :] + 1e-12)
    v = proj[1, :] / (proj[2, :] + 1e-12)
    valid = (
        np.isfinite(u) & np.isfinite(v) & np.isfinite(z_rect)
        & (z_rect > min_depth_m) & (z_rect < max_depth_m)
        & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    )
    return np.vstack([u[valid], v[valid]]).T, z_rect[valid], rect_xyz[valid]
