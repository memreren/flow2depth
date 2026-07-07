"""oxts_poses.py -- camera-to-world poses from KITTI raw OXTS (GPS/IMU).

Reproduces KITTI's devkit `convertOxtsToPose`: each raw frame's oxts/data/*.txt holds
30 fields; lat/lon/alt -> Mercator metric position, roll/pitch/yaw -> rotation, giving
T_world_imu per frame (frame 0 re-referenced to the origin). Chained through the day's
calib (imu->velo->cam0, then R_rect_00) this yields rectified-cam0 camera-to-world poses
in the SAME (N,4,4) convention as `kitti_io.load_poses` (poses.txt), so it drops straight
into the viewer as an alternative `pose_source`.

Raw GPS/IMU (heading/yaw especially) is noisier than the SLAM-refined odometry poses.txt:
the intended use is an A/B in the viewer (OXTS vs GT poses) + the pose-refinement ablation
(OXTS-raw vs OXTS+refine vs GT). See notes/kitti-calibration.md for the extrinsic chain.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_ER = 6378137.0  # earth radius (m) for the KITTI Mercator projection


def _read_rt(path) -> np.ndarray:
    """4x4 [R|T] from a KITTI calib file with 'R:' (9 vals) and 'T:' (3 vals) lines."""
    R = T = None
    for line in open(path):
        if line.startswith("R:"):
            R = np.array(line.split()[1:], float).reshape(3, 3)
        elif line.startswith("T:"):
            T = np.array(line.split()[1:], float)
    if R is None or T is None:
        raise ValueError(f"R:/T: not found in {path}")
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, T
    return M


def _read_key(path, key) -> np.ndarray:
    for line in open(path):
        if line.startswith(key + ":"):
            return np.array(line.split()[1:], float)
    raise KeyError(f"{key} not in {path}")


def _mercator(lat, lon, scale):
    x = scale * np.deg2rad(lon) * _ER
    y = scale * _ER * np.log(np.tan(np.deg2rad(90.0 + lat) / 2.0))
    return x, y


def _rpy_to_R(roll, pitch, yaw):
    Rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
    Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def load_oxts_poses(oxts_dir, calib_imu_to_velo, calib_velo_to_cam, calib_cam_to_cam) -> torch.Tensor:
    """(N,4,4) float32 rectified-cam0 camera-to-world poses, frame 0 = identity.

    Same shape/convention as kitti_io.load_poses -> usable interchangeably in the engine.
    """
    files = sorted(Path(oxts_dir).glob("data/*.txt"))
    if not files:
        raise FileNotFoundError(f"no OXTS packets under {oxts_dir}/data")
    packets = np.stack([np.loadtxt(f) for f in files])          # (N, 30)
    scale = np.cos(np.deg2rad(packets[0, 0]))                   # Mercator scale from lat0

    T_w_imu = np.tile(np.eye(4), (len(files), 1, 1))
    for i, p in enumerate(packets):
        lat, lon, alt, roll, pitch, yaw = p[:6]
        x, y = _mercator(lat, lon, scale)
        T_w_imu[i, :3, :3] = _rpy_to_R(roll, pitch, yaw)
        T_w_imu[i, :3, 3] = (x, y, alt)

    # imu -> rectified cam0 : R_rect_00 @ (velo->cam0) @ (imu->velo)
    T_cam_imu = np.eye(4)
    T_cam_imu[:3, :3] = _read_key(calib_cam_to_cam, "R_rect_00").reshape(3, 3)
    T_cam_imu = T_cam_imu @ _read_rt(calib_velo_to_cam) @ _read_rt(calib_imu_to_velo)

    # cam0 -> world, then re-reference so frame 0 is the origin (matches poses.txt).
    T_w_cam = T_w_imu @ np.linalg.inv(T_cam_imu)
    T_w_cam = np.linalg.inv(T_w_cam[0]) @ T_w_cam
    return torch.tensor(T_w_cam, dtype=torch.float32)
