"""
RAFT dense optical flow (torchvision), drop-in replacement for Farneback.

Returns the SAME contract as dense_flow.compute_flow_with_fb:
    (flow_ts, fb_mask)
where flow_ts is (H,W,2) float32 target->source with flow[...,0]=du, flow[...,1]=dv,
and fb_mask is the forward-backward consistency mask (computed with the exact
same routine Farneback uses, so the two flow backends are directly comparable).

Why RAFT here: Farneback collapses on KITTI's low-texture asphalt; RAFT's
all-pairs correlation + recurrent updates propagate matches from textured into
textureless regions, so the depth proposals on road surfaces are far less
degenerate. We use the KITTI-finetuned weights (C_T_SKHT_K_V2). Note seq04
(raw drive 2011_09_30_drive_0016) is NOT in the KITTI-2015 flow training split,
and proposals are scored against LiDAR rather than RAFT's own labels, so this is
not a self-evaluation leak.

CPU note: torch in cv-env is CPU-only, so RAFT is slow (~seconds per pass, two
passes per frame for FB). Use `scale < 1.0` to run RAFT at reduced resolution
and bilinearly upsample the flow (displacements rescaled accordingly) -- a good
trade for large smooth regions like road.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from dense_flow import fb_consistency_mask


_WEIGHTS = {
    "kitti": "C_T_SKHT_K_V2",    # Chairs+Things+Sintel/HD1K+KITTI (recommended for KITTI)
    "sintel": "C_T_SKHT_V2",     # no KITTI finetune (zero-shot-ish baseline)
    "things": "C_T_V2",          # Chairs+Things only
}


class RaftFlowEstimator:
    def __init__(
        self,
        device: torch.device,
        weights: str = "kitti",
        num_updates: int = 12,
        scale: float = 1.0,
        fb_thresh: float = 1.5,
    ):
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights

        if weights not in _WEIGHTS:
            raise ValueError(f"Unknown RAFT weights '{weights}', choose from {list(_WEIGHTS)}")
        self.weight_enum = getattr(Raft_Large_Weights, _WEIGHTS[weights])
        self.model = raft_large(weights=self.weight_enum, progress=True).eval().to(device)
        self.device = device
        self.num_updates = int(num_updates)
        self.scale = float(scale)
        self.fb_thresh = float(fb_thresh)
        for p in self.model.parameters():
            p.requires_grad_(False)

    # --- preprocessing ---
    def _prep(self, img: np.ndarray) -> torch.Tensor:
        """(H,W) gray OR (H,W,3) RGB, float32 [0,255] -> normalized (1,3,h,w) at
        working scale. RAFT is trained on RGB, so when given a real 3-channel
        image (image_02 color) we feed the true channels instead of tripling gray."""
        a = np.asarray(img, dtype=np.float32)
        if a.ndim == 2:                                   # gray -> replicate to 3 ch
            t = torch.from_numpy(a).to(self.device)[None, None].repeat(1, 3, 1, 1)
        else:                                             # (H,W,3) RGB -> (1,3,H,W)
            t = torch.from_numpy(np.ascontiguousarray(a)).to(self.device).permute(2, 0, 1)[None]
        if self.scale != 1.0:
            t = F.interpolate(t, scale_factor=self.scale, mode="bilinear", align_corners=False)
        t = t / 255.0
        return (t - 0.5) / 0.5  # RAFT expects [-1,1]

    @staticmethod
    def _pad8(t: torch.Tensor):
        _, _, h, w = t.shape
        hp, wp = (h + 7) // 8 * 8, (w + 7) // 8 * 8
        return F.pad(t, (0, wp - w, 0, hp - h), mode="replicate"), (h, w)

    @torch.no_grad()
    def _flow_once(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ap, (h, w) = self._pad8(a)
        bp, _ = self._pad8(b)
        preds = self.model(ap, bp, num_flow_updates=self.num_updates)
        return preds[-1][:, :, :h, :w]  # (1,2,h,w), last recurrent iterate

    @torch.no_grad()
    def flow(self, img_from: np.ndarray, img_to: np.ndarray) -> np.ndarray:
        """One-directional full-res flow (no FB), for the edge cache. NOTE: FB is
        then computed at full resolution by the caller; at raft_scale<1 that loses
        the native-scale FB calibration (use scale=1.0, the default, to avoid it)."""
        H, W = img_from.shape[:2]
        f = self._flow_once(self._prep(img_from), self._prep(img_to))
        if f.shape[-2:] != (H, W):
            f = F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False) * (1.0 / self.scale)
        return f[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def __call__(self, img_t: np.ndarray, img_s: np.ndarray):
        H, W = img_t.shape[:2]
        a, b = self._prep(img_t), self._prep(img_s)
        f_ts = self._flow_once(a, b)                       # (1,2,h,w) at native (scaled) res
        f_st = self._flow_once(b, a)

        # FB consistency is computed at RAFT's NATIVE resolution: the threshold is
        # in native pixels, so it is not inflated by the upsampling rescale. The
        # boolean mask is then nearest-upsampled to full image resolution.
        fn_ts = f_ts[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
        fn_st = f_st[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
        mask_native = fb_consistency_mask(fn_ts, fn_st, fb_thresh=self.fb_thresh)

        if f_ts.shape[-2:] != (H, W):
            inv = 1.0 / self.scale
            f_full = F.interpolate(f_ts, size=(H, W), mode="bilinear", align_corners=False) * inv
            flow_ts = f_full[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            m = torch.as_tensor(mask_native, dtype=torch.float32)[None, None]
            mask = F.interpolate(m, size=(H, W), mode="nearest")[0, 0].bool().numpy()
        else:
            flow_ts = fn_ts
            mask = mask_native
        return flow_ts, mask
