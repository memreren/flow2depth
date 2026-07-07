"""
Depth metrics (KITTI / Eigen-style, paper Table I).

Computed per image over the pixels that have valid ground truth, then averaged
across images (an unweighted per-image mean, matching how the paper reports).
Shared by the headless evaluator (evaluate_kitti.py) and the research scripts.
"""
from __future__ import annotations

import numpy as np
import torch


def metrics_one(pred, gt, cap: float = 80.0):
    """pred, gt: 1-D torch tensors of aligned per-pixel depths (metres).

    Masks to pixels with valid GT (0 < gt < cap) and a positive prediction.
    Returns a dict of the standard metrics, or None if no pixel is valid.
    """
    m = (gt > 1e-3) & (gt < cap) & (pred > 1e-3)
    if m.sum() == 0:
        return None
    p, g = pred[m], gt[m]
    thr = torch.maximum(p / g, g / p)
    return dict(
        abs_rel=float((torch.abs(p - g) / g).mean()),
        sq_rel=float((((p - g) ** 2) / g).mean()),
        rms=float(torch.sqrt(((p - g) ** 2).mean())),
        log_rms=float(torch.sqrt(((torch.log(p) - torch.log(g)) ** 2).mean())),
        d1=float((thr < 1.25).float().mean()),
        d2=float((thr < 1.25 ** 2).float().mean()),
        d3=float((thr < 1.25 ** 3).float().mean()),
        n_valid=int(m.sum()),
    )


def mean_metrics(rows):
    """Average a list of per-image metric dicts (None entries dropped).

    Adds abs_rel_med (median per-image AbsRel, robust to a few hard frames) and
    n_img (number of scored images).
    """
    rows = [r for r in rows if r is not None]
    if not rows:
        return dict(n_img=0)
    keys = [k for k in rows[0] if k != "n_valid"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["abs_rel_med"] = float(np.median([r["abs_rel"] for r in rows]))
    out["n_img"] = len(rows)
    return out


def fmt(name, m):
    """One-line human-readable summary of a mean_metrics dict."""
    if m.get("n_img", 0) == 0:
        return f"{name:18s} (no valid frames)"
    return (f"{name:18s} absRel {m['abs_rel']:.3f}  medAbsRel {m['abs_rel_med']:.3f}  "
            f"sqRel {m['sq_rel']:.3f}  rms {m['rms']:.2f}  logRms {m['log_rms']:.3f}  "
            f"d1 {m['d1']:.3f}  d2 {m['d2']:.3f}  d3 {m['d3']:.3f}  (n={m['n_img']})")
