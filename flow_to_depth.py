"""
Differentiable flow-to-depth layer.

Implements the closed-form epipolar triangulation described in:
  Xie, Lei, Li, Li, Chen — "Video Depth Estimation by Fusing
  Flow-to-Depth Proposals" (Sec. III-A, Eq. 1-3) and the confidence
  definition that follows it (Sec III-A, "Confidence maps").

Everything here is pure tensor algebra (no network), fully differentiable
w.r.t. the relative pose (R_ts, t_ts), which is what the camera pose
refinement module (Sec III-B) needs.

Convention
----------
World frame == camera frame of the TARGET frame I_t.
A correspondence is (p, p'): p is a pixel in I_t, p' is the matching pixel
in the source frame I_s, given by dense optical flow: p' = p + flow(p).

R_ts, t_ts is the rigid transform that takes a 3D point expressed in I_t's
camera frame into I_s's camera frame:

    X_s = R_ts @ X_t + t_ts

This is exactly the "Tt,s" in the paper. If your poses come from a
poses.txt-style camera-to-world trajectory (KITTI odometry convention),
use `relative_pose_from_world` below to get R_ts, t_ts correctly.
"""

from __future__ import annotations
import torch


def pixel_grid(H: int, W: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Homogeneous pixel grid p = [u, v, 1], shape (H, W, 3)."""
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    ones = torch.ones_like(xs)
    return torch.stack([xs, ys, ones], dim=-1)  # (H, W, 3)


def flow_to_depth(
    K: torch.Tensor,
    K_s: torch.Tensor,
    R_ts: torch.Tensor,
    t_ts: torch.Tensor,
    flow: torch.Tensor,
    sigma: float = 20.0,
    eps: float = 1e-8,
):
    """
    Args:
        K:    (3,3) intrinsics of the target frame I_t.
        K_s:  (3,3) intrinsics of the source frame I_s (often == K).
        R_ts: (3,3) rotation, X_s = R_ts @ X_t + t_ts.
        t_ts: (3,)  translation.
        flow: (H,W,2) optical flow from I_t to I_s, flow[...,0]=du, flow[...,1]=dv,
              such that the matched pixel is p' = p + flow.
        sigma: confidence normalization constant (paper uses 20).
        eps:   numerical floor to avoid div-by-zero.

    Returns:
        depth:      (H,W) depth proposal D_{t,s} in I_t's camera frame; 0 marks a
                    geometrically invalid pixel (see validity note below), so
                    depth > 0 is a full validity flag.
        confidence: (H,W) confidence map C_{t,s} in [0,1]; 0 where invalid.
        reproj_err: (H,W) raw reprojection error epsilon(d*) in pixels (kept even
                    for invalid pixels, for diagnostics).
    """
    device = flow.device
    dtype = flow.dtype
    H, W = flow.shape[:2]

    p = pixel_grid(H, W, device=device, dtype=dtype)          # (H,W,3) = [u,v,1]
    p_prime = p.clone()
    p_prime[..., :2] = p[..., :2] + flow                      # (H,W,3), 3rd coord unused below

    # M' = K_s [R_ts | t_ts]   (3x4), split into rotation part and translation part
    M_rot = K_s @ R_ts                  # (3,3)
    M_t = K_s @ t_ts                    # (3,)

    K_inv = torch.inverse(K)            # (3,3)

    # ray = K^{-1} p   for every pixel -> (H,W,3)
    ray = torch.einsum("ij,hwj->hwi", K_inv, p)

    # a = M_rot @ ray  (per pixel)   -> (H,W,3)
    a = torch.einsum("ij,hwj->hwi", M_rot, ray)
    b = M_t  # (3,), broadcast over the image

    p2 = p_prime[..., :2]               # (H,W,2)

    m = a[..., :2] - a[..., 2:3] * p2                 # (H,W,2)
    n = b[2] * p2 - b[:2]                              # (H,W,2), b[:2]/b[2] broadcast

    denom = (m * m).sum(-1) + eps
    depth = (m * n).sum(-1) / denom                    # (H,W)  -- this is d*

    # Reprojection error at d*, computed directly from Eq. (2), not approximated.
    proj = depth.unsqueeze(-1) * a + b                 # (H,W,3) = K_s @ X_s
    Z_s = proj[..., 2]                                 # source-camera depth (X_s.z)
    proj2 = proj[..., :2] / (proj[..., 2:3] + eps)
    reproj_err = torch.norm(proj2 - p2, dim=-1)        # (H,W)

    # Geometric validity (hard). The triangulated point must be in front of BOTH
    # cameras -- two-view cheirality: d* > 0 (target) AND Z_s > 0 (source) -- and
    # the flow correspondence p' must land inside the source image. A pixel that
    # fails any of these has no meaningful triangulation, so we zero both depth and
    # confidence. This makes (depth > 0) a single full-validity flag that every
    # downstream consumer (refinement support, LiDAR metrics, display, parallax)
    # inherits for free, instead of impossible geometry scoring a confidence.
    in_bounds = (
        (p2[..., 0] >= 0) & (p2[..., 0] <= W - 1)
        & (p2[..., 1] >= 0) & (p2[..., 1] <= H - 1)
    )
    valid = (depth > 0) & (Z_s > 0) & in_bounds

    confidence = torch.where(valid, torch.exp(-reproj_err / sigma),
                             torch.zeros_like(reproj_err))
    depth = torch.where(valid, depth, torch.zeros_like(depth))

    return depth, confidence, reproj_err


def flow_to_depth_points(
    K: torch.Tensor,
    K_s: torch.Tensor,
    R_ts: torch.Tensor,
    t_ts: torch.Tensor,
    p: torch.Tensor,
    flow: torch.Tensor,
    sigma: float = 20.0,
    eps: float = 1e-8,
):
    """Sparse version of flow_to_depth: same closed-form depth + confidence, but
    evaluated only at a list of N pixels instead of the full H*W grid. This is what
    makes pose refinement cheap -- the pose is 6 DOF, so a few thousand
    well-conditioned points pin it just as well as the whole image, at ~N cost.

    Args:
        p:    (N,3) homogeneous pixels [u,v,1] in the target frame.
        flow: (N,2) target->source flow at those pixels (so p' = p[:, :2] + flow).
    Returns:
        depth (N,), confidence (N,)  -- confidence is 0 where cheirality fails.
    """
    p2 = p[:, :2] + flow                                  # (N,2) matched source pixel
    M_rot = K_s @ R_ts                                    # (3,3)
    M_t = K_s @ t_ts                                      # (3,)
    ray = (torch.inverse(K) @ p.T).T                      # (N,3)
    a = (M_rot @ ray.T).T                                 # (N,3)
    b = M_t                                               # (3,)
    m = a[:, :2] - a[:, 2:3] * p2                         # (N,2)
    n = b[2] * p2 - b[:2]                                 # (N,2)
    depth = (m * n).sum(-1) / ((m * m).sum(-1) + eps)     # (N,)
    proj = depth[:, None] * a + b                         # (N,3) = K_s X_s
    Z_s = proj[:, 2]
    proj2 = proj[:, :2] / (proj[:, 2:3] + eps)
    reproj = torch.norm(proj2 - p2, dim=-1)               # (N,)
    conf = torch.exp(-reproj / sigma)
    valid = (depth > 0) & (Z_s > 0)                       # two-view cheirality
    conf = torch.where(valid, conf, torch.zeros_like(conf))
    return depth, conf


def parallax_map(
    K: torch.Tensor,
    R_ts: torch.Tensor,
    t_ts: torch.Tensor,
    depth: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    """
    Triangulation-conditioning map: the parallax angle (degrees) between the two
    viewing rays to each triangulated 3D point.

    This is the quantity the paper's confidence is BLIND to. The closed-form
    depth is the least-squares fit to the epipolar geometry, so reprojection
    error (hence confidence) can be small even when depth is essentially
    unconstrained -- which happens exactly when parallax is tiny: near the
    focus of expansion (ray ~parallel to translation) or for far points (small
    perpendicular baseline / depth). Parallax angle captures both degeneracies
    in one scalar: well-conditioned triangulation needs parallax >> flow noise.

    World frame == target camera frame, so the target camera center is the
    origin and the source camera center is C_s = -R_ts^T t_ts. For a pixel with
    depth d, the 3D point is X = d * K^{-1}[u,v,1] (K^{-1}[u,v,1] has z=1, so d
    is the camera-z depth). The parallax is the angle between (X - 0) and
    (X - C_s). Pixels with non-positive depth are returned as 0.

    Returns: (H,W) parallax angle in degrees.
    """
    H, W = depth.shape
    p = pixel_grid(H, W, device=depth.device, dtype=depth.dtype)   # (H,W,3)
    K_inv = torch.inverse(K)
    ray = torch.einsum("ij,hwj->hwi", K_inv, p)                    # (H,W,3), z=1
    X = depth.unsqueeze(-1) * ray                                  # point in target frame
    C_s = -(R_ts.transpose(0, 1) @ t_ts)                          # source center in target frame

    v1 = X                                                         # from target center (origin)
    v2 = X - C_s                                                   # from source center
    cos = (v1 * v2).sum(-1) / (torch.norm(v1, dim=-1) * torch.norm(v2, dim=-1) + eps)
    cos = torch.clamp(cos, -1.0, 1.0)
    deg = torch.acos(cos) * (180.0 / 3.141592653589793)
    return torch.where(depth > 0, deg, torch.zeros_like(deg))


def relative_pose_from_world(T_w_t: torch.Tensor, T_w_s: torch.Tensor):
    """
    Convert two camera-to-world poses (KITTI odometry poses.txt convention:
    each row is a 3x4 [R | t] with X_world = R @ X_cam + t) into the
    target->source relative pose (R_ts, t_ts) needed by flow_to_depth.

    Args:
        T_w_t, T_w_s: (4,4) camera-to-world matrices for the target / source frame.
    Returns:
        R_ts (3,3), t_ts (3,)
    """
    T_t_w = torch.inverse(T_w_t)
    T_ts = T_t_w  # placeholder, real composition below
    T_s_w = torch.inverse(T_w_s)
    T_ts = T_s_w @ T_w_t   # X_s = T_s_w @ X_w = T_s_w @ T_w_t @ X_t
    return T_ts[:3, :3], T_ts[:3, 3]
