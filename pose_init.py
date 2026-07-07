"""
Essential-matrix pose initialization from dense optical flow.

Given the dense flow (target->source) we already compute, take a sample of
FB-consistent correspondences (p, p') and estimate the relative rotation + the
translation DIRECTION via RANSAC on the essential matrix (cv2.findEssentialMat +
recoverPose). This is the "noisy odometry pose" stand-in: a real pose estimate
derived from the images alone, not from GT.

Scale: the essential matrix only determines translation up to scale (the
monocular ambiguity). recoverPose returns a UNIT t. Caller rescales it to a known
|t| (here from GT poses; in practice from wheel odometry / IMU). The downstream
flow-to-depth refinement objective is scale-invariant, so once t is at the right
magnitude it stays there during refinement -- no |t| regularizer needed.

Convention matches flow_to_depth: with points1 in the TARGET image and points2 in
the SOURCE image, recoverPose returns (R, t) such that X_source = R X_target + t,
i.e. exactly (R_ts, t_ts).
"""

from __future__ import annotations
import numpy as np


def estimate_pose_essential(
    p_pix: np.ndarray,
    flow_pix: np.ndarray,
    K: np.ndarray,
    ransac_thresh: float = 1.0,
    prob: float = 0.999,
    max_pts: int = 4000,
    rng: np.random.Generator | None = None,
):
    """
    Args:
        p_pix:    (N,2) or (N,3) target-frame pixels.
        flow_pix: (N,2) target->source flow at those pixels (p' = p + flow).
        K:        (3,3) intrinsics (numpy).
    Returns:
        (R (3,3), t_unit (3,), n_inliers) or None if estimation failed.
        t_unit is a UNIT translation direction (rescale to metric yourself).
    """
    import cv2

    pts1 = np.asarray(p_pix, dtype=np.float64)[:, :2]
    pts2 = pts1 + np.asarray(flow_pix, dtype=np.float64)
    if len(pts1) > max_pts:
        rng = rng or np.random.default_rng(0)
        sel = rng.choice(len(pts1), max_pts, replace=False)
        pts1, pts2 = pts1[sel], pts2[sel]

    Kn = np.asarray(K, dtype=np.float64)
    E, mask = cv2.findEssentialMat(
        pts1, pts2, Kn, method=cv2.RANSAC, prob=prob, threshold=ransac_thresh
    )
    if E is None or E.shape[0] < 3:
        return None
    E = E[:3, :3]
    n_in, R, t, _ = cv2.recoverPose(E, pts1, pts2, Kn, mask=mask)
    return R.astype(np.float64), t.ravel().astype(np.float64), int(n_in)
