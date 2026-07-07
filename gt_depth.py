"""
Dense ground-truth depth (KITTI annotated / Uhrig split) loading + camera transfer.

The KITTI `data_depth_annotated` GT is a 16-bit PNG (depth_m = px/256, 0 = invalid),
semi-dense (~30%, 11-scan accumulate + SGM clean), and exists ONLY for the color
cameras image_02 / image_03 -- never the grayscale image_00 / image_01.

So GT usability depends on which camera the flow-to-depth pipeline runs on:

  * Working on cam2 (image_02): the GT is NATIVE. Load and use directly.
  * Working on cam0 (image_00): there is no cam0 GT. Reproject the cam2 depth map
    into cam0's rectified frame. In the KITTI rectified setup all cameras share the
    reference orientation (cam0-rect) and differ only by a horizontal baseline
    encoded in P_rect_xx[0,3], so transferring a depth map between two rectified
    cameras is exact (the depth value Z is identical in both frames; only the pixel
    column shifts by the disparity fu*b/Z). `reproject_rectified_depth` does this
    with a forward warp + nearest-Z z-buffer; disoccluded pixels stay 0 (holes),
    which a masked loss ignores.

Frame numbering: the annotated GT is keyed by RAW drive frame number. When the
images you load are the raw `_sync` frames (image_02), the working frame index IS
the GT index (offset 0). When you instead index by ODOMETRY frame number, pass
`offset = odometry_sequence_start_frame` (e.g. 0 for seq04, 1100 for seq08) so
gt_frame = working_frame + offset.

Everything here is numpy (CPU); GT handling is not on the hot path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def annotated_gt_path(gt_root: Path, camera: str, frame: int, digits: int = 10,
                      offset: int = 0) -> Path:
    """Path to image_{camera}/{frame+offset}.png under a proj_depth/groundtruth root."""
    return Path(gt_root) / f"image_{camera}" / f"{frame + offset:0{digits}d}.png"


def load_annotated_depth(gt_root: Path, camera: str, frame: int, digits: int = 10,
                         offset: int = 0) -> Optional[np.ndarray]:
    """Load KITTI annotated dense GT depth (metres) for image_{camera}.

    Returns (H,W) float32 with 0 = invalid/no-GT, or None if the file is absent
    (the first/last 5 frames of every drive have no GT -- caller treats None as
    "skip this frame"). 16-bit PNG read with IMREAD_ANYDEPTH, divided by 256.
    """
    path = annotated_gt_path(gt_root, camera, frame, digits, offset)
    if not path.exists():
        return None
    raw = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)  # uint16, preserves full range
    if raw is None:
        return None
    return raw.astype(np.float32) / 256.0


def reproject_rectified_depth(depth_src: np.ndarray,
                              P_src: np.ndarray,
                              P_dst: np.ndarray) -> np.ndarray:
    """Transfer a rectified depth map from camera `src` to camera `dst`.

    Both projection matrices are KITTI rectified P_rect_xx (3x4) that map a point in
    the COMMON rectified reference frame (cam0-rect) into their image. A valid pixel
    (u,v) with depth Z in `src` corresponds to the reference-frame point recovered
    from P_src, which is then projected by P_dst. Z (the reference-frame z, identical
    across rectified cameras since they differ only by a horizontal translation) is
    carried over unchanged. Forward warp with a nearest-Z z-buffer.

    Args:
        depth_src: (H,W) float32 depth in `src` frame, 0 = invalid.
        P_src, P_dst: (3,4) rectified projection matrices.
    Returns:
        (H,W) float32 depth in `dst` frame, 0 = invalid / disocclusion hole.
    """
    P_src = np.asarray(P_src, dtype=np.float64)
    P_dst = np.asarray(P_dst, dtype=np.float64)
    H, W = depth_src.shape
    vs, us = np.nonzero(depth_src > 0)
    if us.size == 0:
        return np.zeros((H, W), np.float32)
    Z = depth_src[vs, us].astype(np.float64)
    u = us.astype(np.float64)
    v = vs.astype(np.float64)

    fu, fv = P_src[0, 0], P_src[1, 1]
    cu, cv = P_src[0, 2], P_src[1, 2]
    # Back-project image_src pixel + depth -> reference-frame (cam0-rect) point.
    # KITTI P third row ~ [0,0,1,t]; homogeneous scale w = Z + P[2,3].
    w_src = Z + P_src[2, 3]
    X = (u * w_src - cu * Z - P_src[0, 3]) / fu
    Y = (v * w_src - cv * Z - P_src[1, 3]) / fv

    # Project the reference-frame point into image_dst.
    w_dst = Z + P_dst[2, 3]
    ud = (P_dst[0, 0] * X + P_dst[0, 2] * Z + P_dst[0, 3]) / w_dst
    vd = (P_dst[1, 1] * Y + P_dst[1, 2] * Z + P_dst[1, 3]) / w_dst

    ui = np.round(ud).astype(np.int64)
    vi = np.round(vd).astype(np.int64)
    m = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui, vi, Zm = ui[m], vi[m], Z[m]

    out = np.zeros((H, W), np.float32)
    # z-buffer: write far points first so nearer ones overwrite (occlusion wins).
    order = np.argsort(-Zm)
    out[vi[order], ui[order]] = Zm[order].astype(np.float32)
    return out


def load_gt_for_camera(gt_root: Path, gt_camera: str, work_camera: str,
                       frame: int, P_rect: dict, digits: int = 10,
                       offset: int = 0) -> Optional[np.ndarray]:
    """Dense GT depth in the WORKING camera's frame.

    If work_camera == gt_camera (e.g. running on cam2, GT is image_02) the GT is
    native. Otherwise the gt_camera depth map is reprojected into work_camera using
    the rectified projection matrices in `P_rect` (dict keyed by camera id string,
    e.g. {"00": P_rect_00, "02": P_rect_02}).

    Returns (H,W) float32, 0 = invalid, or None if no GT for this frame.
    """
    gt = load_annotated_depth(gt_root, gt_camera, frame, digits, offset)
    if gt is None:
        return None
    if work_camera == gt_camera:
        return gt
    if gt_camera not in P_rect or work_camera not in P_rect:
        raise KeyError(f"need P_rect for cameras {gt_camera} and {work_camera}; got {list(P_rect)}")
    return reproject_rectified_depth(gt, P_rect[gt_camera], P_rect[work_camera])
