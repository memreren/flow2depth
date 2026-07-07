"""
Camera pose refinement (Sec III-B of Xie et al.).

Objective (Eq. 4):
    L(T_ts) = sum_{p in S} C_ts(p),   S = pixels with positive proposed depth

maximized w.r.t. the relative pose T_ts. Rotation is parameterized as an
axis-angle vector r in R^3 (so unconstrained optimizers naturally stay near
small, well-conditioned rotations; the paper bounds each component of the
rotation parameterization to [-pi, pi] when using L-BFGS-B, which we mirror
in the scipy backend below).

Two backends are provided:
  - `refine_pose_adam`:    quick, dependency-light, good for prototyping / GPU.
  - `refine_pose_lbfgsb`:  faithful to the paper (uses scipy's L-BFGS-B with
                            explicit bounds on the rotation vector).
Both backends optimize the *same* objective through the *same* differentiable
flow_to_depth layer; pick whichever fits your pipeline.
"""

from __future__ import annotations
import torch
import numpy as np

from flow_to_depth import flow_to_depth, flow_to_depth_points


# --------------------------------------------------------------------------
# Axis-angle <-> rotation matrix (Rodrigues), implemented directly in torch
# so this has no extra dependency (no kornia/pytorch3d required).
# --------------------------------------------------------------------------

def axis_angle_to_matrix(r: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """r: (3,) axis-angle vector -> R: (3,3) rotation matrix."""
    theta = torch.norm(r) + eps
    axis = r / theta
    x, y, z = axis[0], axis[1], axis[2]
    K = torch.stack([
        torch.stack([torch.zeros_like(x), -z, y]),
        torch.stack([z, torch.zeros_like(x), -x]),
        torch.stack([-y, x, torch.zeros_like(x)]),
    ])
    I = torch.eye(3, device=r.device, dtype=r.dtype)
    R = I + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)
    return R


def matrix_to_axis_angle(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Inverse of axis_angle_to_matrix, for initializing r from a known R."""
    cos_theta = torch.clamp((torch.trace(R) - 1) / 2, -1.0, 1.0)
    theta = torch.acos(cos_theta)
    if theta.abs() < eps:
        return torch.zeros(3, device=R.device, dtype=R.dtype)
    axis = torch.stack([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ]) / (2 * torch.sin(theta) + eps)
    return axis * theta


# --------------------------------------------------------------------------
# Backend 1: Adam (simple, differentiable end-to-end, runs happily on GPU)
# --------------------------------------------------------------------------

def _active_mask(depth, gate_mask, depth_min, depth_max):
    """Dynamic fallback: pixels included in the objective, recomputed per pose.

    Kept for backward compatibility / callers that do not pass a frozen
    `active_mask`. Prefer the frozen-at-init mask (see refine_pose_adam's
    `active_mask`): recomputing the support every iteration lets the optimizer
    raise the masked mean by changing *which* pixels are in the set (e.g. pushing
    a weak pixel's depth negative to drop it) instead of by genuinely improving
    confidence. Freezing the support at the initial (near-GT) pose removes that
    membership-gaming and makes pose-dependent gates (depth range, parallax)
    safe to use, since a near-GT init estimates each pixel's parallax/depth
    closely enough to decide inclusion once.
    """
    mask = depth > 0
    if depth_min is not None:
        mask = mask & (depth > depth_min)
    if depth_max is not None:
        mask = mask & (depth < depth_max)
    if gate_mask is not None:
        mask = mask & gate_mask
    return mask


def refine_pose_adam(
    K, K_s, R_init, t_init, flow,
    sigma: float = 20.0,
    iters: int = 200,
    lr: float = 5e-3,
    clamp_rotation_norm: float | None = np.pi,
    active_mask=None,
    gate_mask=None,
    depth_min: float | None = None,
    depth_max: float | None = None,
    points=None,
    verbose: bool = False,
):
    """
    Returns refined (R_ts, t_ts) and the loss history.
    flow: (H,W,2) optical flow from target to source frame.
    active_mask: optional (H,W) bool, a FROZEN support computed once at the
        initial pose. When given, the objective is maximized over this fixed set
        (recommended). When None, falls back to the dynamic gate_mask/depth_min/
        depth_max recomputed each iteration.
    points: optional (p_pix (N,3), flow_pix (N,2)) tensors. When given, the
        objective is evaluated SPARSELY at those N pre-selected pixels instead of
        the full image -- ~N cost per iteration instead of H*W, so refinement runs
        in well under a second. The N points ARE the frozen support.
    """
    r = matrix_to_axis_angle(R_init).clone().detach().requires_grad_(True)
    t = t_init.clone().detach().requires_grad_(True)
    if active_mask is not None and not torch.is_tensor(active_mask):
        active_mask = torch.as_tensor(active_mask, device=flow.device, dtype=torch.bool)
    if gate_mask is not None and not torch.is_tensor(gate_mask):
        gate_mask = torch.as_tensor(gate_mask, device=flow.device, dtype=torch.bool)
    n_frozen = active_mask.sum().clamp(min=1) if active_mask is not None else None
    if points is not None:
        p_pix, flow_pix = points
        n_pts = p_pix.shape[0]
    opt = torch.optim.Adam([r, t], lr=lr)

    history = []
    for i in range(iters):
        opt.zero_grad()
        R = axis_angle_to_matrix(r)
        if points is not None:
            _, conf = flow_to_depth_points(K, K_s, R, t, p_pix, flow_pix, sigma=sigma)
            loss = -conf.sum() / n_pts          # frozen subset; conf==0 where invalid
        else:
            depth, conf, _ = flow_to_depth(K, K_s, R, t, flow, sigma=sigma)
            if active_mask is not None:
                mask, n_valid = active_mask, n_frozen
            else:
                mask = _active_mask(depth, gate_mask, depth_min, depth_max)
                n_valid = mask.sum().clamp(min=1)
            # Maximize sum of confidence over the support == minimize negative sum.
            # Normalize by #pixels so lr doesn't depend on image resolution.
            loss = -conf[mask].sum() / n_valid
        loss.backward()
        opt.step()

        if clamp_rotation_norm is not None:
            with torch.no_grad():
                norm = torch.norm(r)
                if norm > clamp_rotation_norm:
                    r.mul_(clamp_rotation_norm / norm)

        history.append(loss.item())
        if verbose and (i % max(1, iters // 10) == 0):
            print(f"iter {i:4d}  loss {loss.item():.6f}")

    R_ref = axis_angle_to_matrix(r).detach()
    t_ref = t.detach()
    return R_ref, t_ref, history


# --------------------------------------------------------------------------
# Backend 2: scipy L-BFGS-B (matches the paper's optimizer, Eq. 4 + [35])
# --------------------------------------------------------------------------

def refine_pose_lbfgsb(
    K, K_s, R_init, t_init, flow,
    sigma: float = 20.0,
    maxiter: int = 100,
    active_mask=None,
    gate_mask=None,
    depth_min: float | None = None,
    depth_max: float | None = None,
):
    """
    Same objective as refine_pose_adam, optimized with scipy's L-BFGS-B and
    rotation-vector bounds of [-pi, pi] per component, as in the paper.
    Gradients are obtained via torch autograd and handed to scipy.
    `active_mask`: frozen support (see refine_pose_adam). Falls back to dynamic
    gating when None.
    """
    from scipy.optimize import minimize

    device, dtype = flow.device, flow.dtype
    if active_mask is not None and not torch.is_tensor(active_mask):
        active_mask = torch.as_tensor(active_mask, device=device, dtype=torch.bool)
    if gate_mask is not None and not torch.is_tensor(gate_mask):
        gate_mask = torch.as_tensor(gate_mask, device=device, dtype=torch.bool)
    n_frozen = active_mask.sum().clamp(min=1) if active_mask is not None else None
    r0 = matrix_to_axis_angle(R_init).detach().cpu().numpy()
    t0 = t_init.detach().cpu().numpy()
    x0 = np.concatenate([r0, t0]).astype(np.float64)

    def unpack(x):
        x = torch.tensor(x, device=device, dtype=dtype, requires_grad=True)
        r, t = x[:3], x[3:]
        return x, r, t

    def loss_and_grad(x_np):
        x, r, t = unpack(x_np)
        R = axis_angle_to_matrix(r)
        depth, conf, _ = flow_to_depth(K, K_s, R, t, flow, sigma=sigma)
        if active_mask is not None:
            mask, n_valid = active_mask, n_frozen
        else:
            mask = _active_mask(depth, gate_mask, depth_min, depth_max)
            n_valid = mask.sum().clamp(min=1)
        loss = -conf[mask].sum() / n_valid
        loss.backward()
        grad = x.grad.detach().cpu().numpy().astype(np.float64)
        return loss.item(), grad

    bounds = [(-np.pi, np.pi)] * 3 + [(None, None)] * 3
    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B",
                    bounds=bounds, options={"maxiter": maxiter})

    x_opt = torch.tensor(res.x, device=device, dtype=dtype)
    R_ref = axis_angle_to_matrix(x_opt[:3]).detach()
    t_ref = x_opt[3:].detach()
    return R_ref, t_ref, res
