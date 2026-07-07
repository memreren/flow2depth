import torch
import numpy as np
from flow_to_depth import flow_to_depth, pixel_grid
from pose_refinement import (
    axis_angle_to_matrix, matrix_to_axis_angle,
    refine_pose_adam,
)

torch.manual_seed(0)
H, W = 60, 80
fx = fy = 70.0
cx, cy = W / 2, H / 2
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])

# ---- ground-truth relative pose: small rotation + sideways translation ----
true_axis_angle = torch.tensor([0.02, -0.05, 0.01])
R_true = axis_angle_to_matrix(true_axis_angle)
t_true = torch.tensor([0.3, 0.0, 0.05])  # 30cm sideways baseline

# ---- synthetic depth map / 3D points in target camera frame ----
true_depth = 5.0 + 3.0 * torch.rand(H, W)  # depths in [5,8]
p = pixel_grid(H, W)  # (H,W,3) = [u,v,1]
K_inv = torch.inverse(K)
ray = torch.einsum("ij,hwj->hwi", K_inv, p)         # (H,W,3)
X_t = true_depth.unsqueeze(-1) * ray                 # (H,W,3) 3D points in target frame

# project into source frame to get *exact* correspondences -> exact flow
X_s = torch.einsum("ij,hwj->hwi", R_true, X_t) + t_true
proj = torch.einsum("ij,hwj->hwi", K, X_s)
p_prime = proj[..., :2] / proj[..., 2:3]
flow_exact = p_prime - p[..., :2]

# =========================================================================
# Test 1: closed-form depth recovery with the EXACT pose
# =========================================================================
depth_est, conf, err = flow_to_depth(K, K, R_true, t_true, flow_exact)
# depth==0 marks geometrically invalid pixels (correspondence left the source
# frame under the sideways baseline, or failed cheirality); evaluate recovery
# only where the layer reports a valid triangulation.
valid = depth_est > 0
max_depth_err = (depth_est[valid] - true_depth[valid]).abs().max().item()
mean_conf = conf[valid].mean().item()
print(f"[Test 1] valid pixels                = {100.0 * valid.float().mean().item():.1f}% "
      f"(rest: correspondence left frame / cheirality)")
print(f"[Test 1] max |depth_est - depth_gt| = {max_depth_err:.6e}  (over valid)")
print(f"[Test 1] mean confidence            = {mean_conf:.6f}  (over valid)")
print(f"[Test 1] max reprojection error      = {err.max().item():.6e} px")
assert max_depth_err < 1e-3, "depth recovery failed"
assert mean_conf > 0.99, "confidence should be ~1 with exact correspondences+pose"

# =========================================================================
# Test 2: with a WRONG (perturbed) pose, depth should be off and confidence low
# =========================================================================
r_bad = true_axis_angle + torch.tensor([0.15, -0.1, 0.08])
R_bad = axis_angle_to_matrix(r_bad)
t_bad = t_true + torch.tensor([0.05, 0.04, -0.03])
depth_bad, conf_bad, err_bad = flow_to_depth(K, K, R_bad, t_bad, flow_exact)
print(f"[Test 2] mean confidence with perturbed pose = {conf_bad.mean().item():.6f}")
print(f"[Test 2] mean reprojection error              = {err_bad.mean().item():.4f} px")
assert conf_bad.mean().item() < mean_conf, "perturbed pose should reduce confidence"

# =========================================================================
# Test 3: pose refinement should recover the true pose by maximizing confidence
# =========================================================================
R_ref, t_ref, history = refine_pose_adam(
    K, K, R_bad, t_bad, flow_exact, iters=300, lr=1e-2, verbose=False
)
depth_ref, conf_ref, err_ref = flow_to_depth(K, K, R_ref, t_ref, flow_exact)

rot_err_before = torch.norm(matrix_to_axis_angle(R_bad @ R_true.T)).item()
rot_err_after = torch.norm(matrix_to_axis_angle(R_ref @ R_true.T)).item()
# Translation has a monocular scale ambiguity: scaling t and the recovered
# depth by the same factor leaves the reprojection error (hence confidence)
# unchanged. So we check direction, not magnitude.
t_dir_cos_before = torch.dot(t_bad / t_bad.norm(), t_true / t_true.norm()).item()
t_dir_cos_after = torch.dot(t_ref / t_ref.norm(), t_true / t_true.norm()).item()

print(f"[Test 3] loss before/after refinement: {history[0]:.4f} -> {history[-1]:.4f}")
print(f"[Test 3] rotation error (rad)        : before={rot_err_before:.4f} after={rot_err_after:.4f}")
print(f"[Test 3] translation DIRECTION cos-sim: before={t_dir_cos_before:.4f} after={t_dir_cos_after:.4f}")
print(f"[Test 3] translation magnitude (|t|) : true={t_true.norm():.4f} before={t_bad.norm():.4f} after={t_ref.norm():.4f}  <- scale is NOT constrained by confidence alone")
print(f"[Test 3] mean confidence             : before={conf_bad.mean().item():.4f} after={conf_ref.mean().item():.4f}")

assert rot_err_after < rot_err_before
assert t_dir_cos_after > t_dir_cos_before
assert conf_ref.mean().item() > conf_bad.mean().item()

print("\nALL SYNTHETIC TESTS PASSED")
