"""
fusion_dataset.py -- torch Dataset for the depth-fusion network.

Reads the precomputed proposal tensors (build_dataset.py output) + the target
image_02 PNG + the dense annotated GT PNG, and assembles the network's input
channel stack + the supervised target.

Two input variants (same dump, chosen at load time):
  "paper" : [ rgb(3), per-src disparity, per-src confidence ]              -> 3 + 2*2 = 7 ch
  "ours"  : [ rgb(3), per-src disparity, per-src trust, per-src fb ]       -> 3 + 2*3 = 9 ch
where
  disparity  = 1/depth        (0 where invalid; bounded, CNN-friendly)
  confidence = exp(-reproj/sigma)               (the paper's C_{t,s})
  trust      = exp(-sigma_Z),  sigma_Z = sigma_flow/(fx*deg2rad(parallax))  (our honest one)

Target: dense annotated GT depth (metres) + a valid mask (GT>0). The depth loss is
applied only on the mask = masked loss.

sigma / sigma_flow_px are loader ARGS (not baked into the dump) -> tune freely, no re-dump.

Splits: "train"/"val" come from the manifest's train drives (val = contiguous tail
fraction of each); "test" = the manifest's test drives.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# --------------------------------------------------------------------------
# Shared channel assembly -- used by BOTH the training Dataset and the online
# viewer's network-fusion mode, so the net is fed byte-identical inputs.
# --------------------------------------------------------------------------
def disparity_map(depth, min_depth=0.5):
    disp = np.zeros_like(depth, dtype=np.float32)
    v = depth > 0
    disp[v] = 1.0 / depth[v]
    return np.clip(disp, 0.0, 1.0 / min_depth)            # cap near end (0.5 m -> disp 2.0)


def confidence_map(reproj, valid, sigma):
    c = np.exp(-reproj.astype(np.float32) / sigma)        # paper C_{t,s}
    c[~valid] = 0.0
    return c


def trust_map(parallax, fx, sigma_flow, valid):
    par_rad = np.deg2rad(parallax.astype(np.float32))
    sigma_Z = sigma_flow / (fx * np.maximum(par_rad, 1e-6))   # relative depth uncertainty
    t = np.exp(-sigma_Z)                                   # bounded "trust" (1 good -> 0 bad)
    t[~valid] = 0.0
    return t


def assemble_channels(rgb01, depth, reproj, parallax, fb, variant, fx, sigma, sigma_flow):
    """Build the network input stack (C,H,W) from per-source proposal maps.
    rgb01: (H,W,3) in [0,1]. depth/reproj/parallax/fb: (n_src,H,W). Order of sources
    must match training (= source_gaps order). 'paper' -> 7ch, 'ours' -> 9ch."""
    chans = [rgb01.transpose(2, 0, 1)]
    for s in range(depth.shape[0]):
        v = depth[s] > 0
        chans.append(disparity_map(depth[s].astype(np.float32))[None])
        if variant == "paper":
            chans.append(confidence_map(reproj[s], v, sigma)[None])
        else:
            chans.append(trust_map(parallax[s], fx, sigma_flow, v)[None])
            chans.append(fb[s].astype(np.float32)[None])
    return np.concatenate(chans, axis=0).astype(np.float32)


class FusionDataset(Dataset):
    def __init__(self, manifest_path, split: str = "train", variant: str = "ours",
                 sigma: float = 20.0, sigma_flow_px: float = 0.9,
                 max_depth: float = 120.0, root: Path = None, drives=None,
                 uniform_crop: bool = False):
        assert split in ("train", "val", "test")
        assert variant in ("paper", "ours")
        self.split, self.variant = split, variant
        self.sigma, self.sigma_flow = float(sigma), float(sigma_flow_px)
        self.max_depth = float(max_depth)
        drives = set(drives) if drives else None       # optional restrict to these drive names
        manifest_path = Path(manifest_path)
        self.root = Path(root) if root else manifest_path.parent.parent  # repo root (data/.. )
        with open(manifest_path) as f:
            self.manifest = json.load(f)

        # collect (drive_meta, frame, npz_path) samples for the requested split.
        # split is now scene-level: each drive belongs entirely to train/val/test
        # (val = held-out drive 0033), so no within-drive carving / leakage.
        self.samples: List[Tuple[dict, int, Path]] = []
        for drv in self.manifest["drives"]:
            if drv["split"] != split or (drives is not None and drv["name"] not in drives):
                continue
            npz = sorted(Path(drv["out_dir"]).glob("*.npz"))
            self._add(drv, [int(p.stem) for p in npz], npz)
        if not self.samples:
            raise RuntimeError(f"no samples for split={split}"
                               + (f" drives={drives}" if drives else "") + f" in {manifest_path}")

        # KITTI rectified resolution varies by day (09_30 = 370x1226, 10_03 = 376x1241).
        # For BATCHED training every sample must share H,W or the default collate's torch.stack
        # crashes. uniform_crop -> crop every sample to the MIN (H,W) across the loaded drives:
        # bottom rows kept (drop top sky, no GT there), cols centre-cropped. Eval leaves this off
        # (per-sample, bs=1, fully-conv net handles any size -> full-res metrics).
        self.crop_hw = None
        if uniform_crop:
            hws = []
            for od in {drv["out_dir"] for drv, _, _ in self.samples}:
                p = next(Path(od).glob("*.npz"))
                hws.append(np.load(p)["depth"].shape[1:])
            self.crop_hw = (min(h for h, _ in hws), min(w for _, w in hws))

    def _add(self, drv, frames, npzs):
        for fr, p in zip(frames, npzs):
            self.samples.append((drv, fr, p))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        drv, frame, npz_path = self.samples[i]
        d = np.load(npz_path)
        depth, reproj, parallax, fb = d["depth"], d["reproj"], d["parallax"], d["fb"]
        n_src = depth.shape[0]
        fx = float(drv["fx"])
        H, W = depth.shape[1:]

        # target RGB image_02 (read from disk, not dumped)
        img_path = self.root / drv["img_dir"] / f"{frame:0{drv['image_digits']}d}.png"
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0  # H,W,3
        x = assemble_channels(rgb, depth, reproj, parallax, fb, self.variant, fx,
                              self.sigma, self.sigma_flow)                      # C,H,W

        # dense GT depth (read from disk), valid mask
        off = drv["annotated_frame_offset"]
        gt_path = (self.root / drv["gt_depth_dir"] / f"image_{drv['gt_camera']}"
                   / f"{frame + off:0{drv['image_digits']}d}.png")
        gt16 = cv2.imread(str(gt_path), cv2.IMREAD_ANYDEPTH)
        gt = (gt16.astype(np.float32) / 256.0) if gt16 is not None else np.zeros((H, W), np.float32)
        mask = ((gt > 0) & (gt < self.max_depth)).astype(np.float32)

        if self.crop_hw is not None:                       # uniform crop for batched training
            ch, cw = self.crop_hw
            r0, c0 = H - ch, (W - cw) // 2                  # keep bottom rows, centre cols
            x = x[:, r0:r0 + ch, c0:c0 + cw]
            gt = gt[r0:r0 + ch, c0:c0 + cw]
            mask = mask[r0:r0 + ch, c0:c0 + cw]

        return dict(
            input=torch.from_numpy(x),
            gt_depth=torch.from_numpy(gt[None]),
            mask=torch.from_numpy(mask[None]),
            frame=frame, drive=drv["name"],
        )


def masked_logL1(pred_depth, gt_depth, mask, eps=1e-3):
    """Paper Eq.5: mean |log pred - log gt| over GT-valid pixels (masked loss)."""
    m = mask > 0.5
    if m.sum() == 0:
        return pred_depth.sum() * 0.0
    p = torch.clamp(pred_depth, min=eps)
    g = torch.clamp(gt_depth, min=eps)
    return (torch.abs(torch.log(p) - torch.log(g)) * m).sum() / m.sum()


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parent.parent
    man = root / "data/fusion_dataset/manifest.json"
    for variant in ("paper", "ours"):
        ds = FusionDataset(man, split="test", variant=variant, root=root)
        s = ds[0]
        print(f"[{variant}] samples={len(ds)} input={tuple(s['input'].shape)} "
              f"gt={tuple(s['gt_depth'].shape)} maskfrac={s['mask'].mean():.2f} "
              f"in[min,max]=[{s['input'].min():.3f},{s['input'].max():.3f}]")
