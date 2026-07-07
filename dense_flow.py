"""
Dense optical flow (Farneback) + forward-backward consistency.

For the stage-2 debug pass we use OpenCV's Farneback flow: classical, no
training, no GPU, ships in cv2. It is deliberately mediocre -- that is useful
for debugging, because the confidence map SHOULD distrust exactly the regions
where Farneback fails (textureless road, image center near the focus-of-
expansion, occlusion boundaries). If confidence is high where the flow is
visibly wrong, that points to a bug in the geometry, not the flow.

Forward-backward (FB) consistency: compute flow t->s and s->t; a pixel is
reliable only if following it forward then back lands within `fb_thresh`
pixels of where it started. This is the cheapest, highest-value way to flag
occlusions / flow blunders that brightness-constancy methods cannot detect on
their own. The returned mask feeds the viewer's reliability reasoning
alongside the reprojection-error confidence.

The flow convention matches flow_to_depth: flow[...,0]=du, flow[...,1]=dv,
so the match of pixel (u,v) in the target is (u+du, v+dv) in the source.
"""

from __future__ import annotations
import numpy as np


_FARNEBACK_KW = dict(
    pyr_scale=0.5, levels=5, winsize=21, iterations=5,
    poly_n=7, poly_sigma=1.5, flags=0,
)


def farneback_flow(img_from: np.ndarray, img_to: np.ndarray) -> np.ndarray:
    """
    Dense flow from img_from -> img_to. Inputs are float32 grayscale [0,255].
    Returns (H,W,2) float32 flow, flow[...,0]=du, flow[...,1]=dv.
    """
    import cv2
    a = img_from.astype(np.uint8)
    b = img_to.astype(np.uint8)
    flow = cv2.calcOpticalFlowFarneback(a, b, None, **_FARNEBACK_KW)
    return flow.astype(np.float32)


# DIS (Dense Inverse Search) optical flow. Classical, CPU-only, ships in cv2 main.
# Much stronger than Farneback on textureless asphalt and larger motion (patch
# inverse-search + variational refinement + spatial propagation), while staying
# fast. Presets: "ultrafast", "fast", "medium" (default; best quality of the three).
# We cache one solver per preset because creating it allocates internal buffers.
_DIS_PRESETS = {"ultrafast": 0, "fast": 1, "medium": 2}
_DIS_SOLVERS: dict = {}


def _get_dis(preset: str = "medium"):
    import cv2
    if preset not in _DIS_PRESETS:
        raise ValueError(f"Unknown DIS preset '{preset}', choose from {list(_DIS_PRESETS)}")
    if preset not in _DIS_SOLVERS:
        dis = cv2.DISOpticalFlow_create(_DIS_PRESETS[preset])
        # Spatial propagation helps coherence on low-texture regions; on by
        # default for FAST/MEDIUM but set explicitly so behavior is stable.
        dis.setUseSpatialPropagation(True)
        _DIS_SOLVERS[preset] = dis
    return _DIS_SOLVERS[preset]


def dis_flow(img_from: np.ndarray, img_to: np.ndarray, preset: str = "medium") -> np.ndarray:
    """
    Dense flow from img_from -> img_to via DIS. Inputs float32 grayscale [0,255].
    Returns (H,W,2) float32 flow, flow[...,0]=du, flow[...,1]=dv.
    """
    a = img_from.astype(np.uint8)
    b = img_to.astype(np.uint8)
    flow = _get_dis(preset).calc(a, b, None)
    return flow.astype(np.float32)


def fb_consistency_mask(
    flow_ts: np.ndarray, flow_st: np.ndarray, fb_thresh: float = 1.5
) -> np.ndarray:
    """
    Forward-backward consistency mask.
      flow_ts: target->source flow (H,W,2)
      flow_st: source->target flow (H,W,2)
    A target pixel p is consistent if  p + flow_ts(p) + flow_st(p + flow_ts(p))
    is within fb_thresh of p. Returns (H,W) bool mask.
    """
    H, W = flow_ts.shape[:2]
    xs, ys = np.meshgrid(np.arange(W), np.arange(H))
    # forward landing point in source
    fx = xs + flow_ts[..., 0]
    fy = ys + flow_ts[..., 1]
    # sample backward flow at the (rounded, clamped) landing point
    fxi = np.clip(np.round(fx).astype(int), 0, W - 1)
    fyi = np.clip(np.round(fy).astype(int), 0, H - 1)
    bx = flow_st[fyi, fxi, 0]
    by = flow_st[fyi, fxi, 1]
    # round-trip error
    err = np.sqrt((flow_ts[..., 0] + bx) ** 2 + (flow_ts[..., 1] + by) ** 2)
    return err <= fb_thresh


def raw_flow(img_from: np.ndarray, img_to: np.ndarray,
             method: str = "farneback", dis_preset: str = "medium") -> np.ndarray:
    """One-directional dense flow (no FB), dispatched by method. Used by the
    edge-cache: both directions are computed/stored per frame-pair, and the FB
    mask is derived per-target from the cached pair."""
    if method == "dis":
        return dis_flow(img_from, img_to, preset=dis_preset)
    return farneback_flow(img_from, img_to)


def compute_flow_with_fb(
    img_t: np.ndarray, img_s: np.ndarray, fb_thresh: float = 1.5,
    method: str = "farneback", dis_preset: str = "medium",
):
    """
    Convenience: returns (flow_ts, fb_mask) for a classical CPU flow backend.
    method: "farneback" or "dis". flow_ts is target->source; fb_mask is the
    forward-backward consistency mask (same routine for both backends, so they
    are directly comparable).
    """
    if method == "dis":
        flow_ts = dis_flow(img_t, img_s, preset=dis_preset)
        flow_st = dis_flow(img_s, img_t, preset=dis_preset)
    else:
        flow_ts = farneback_flow(img_t, img_s)
        flow_st = farneback_flow(img_s, img_t)
    mask = fb_consistency_mask(flow_ts, flow_st, fb_thresh=fb_thresh)
    return flow_ts, mask
