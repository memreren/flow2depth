"""
eval_fusion.py -- evaluate trained fusion nets on the TEST drive (seq04/0016),
and compare against the classical no-network baseline (per-pixel best-source select).

Metrics (paper Table I), per-image then averaged, masked to GT, depth cap (80 m default):
  abs_rel, sq_rel, rms, log_rms, d1/d2/d3 (delta<1.25^i).

Reports:
  baseline (select)  -- per-pixel pick the source with highest trust (= our classical fusion)
  paper net          -- if outputs/fusion/paper_best.pt exists
  ours net           -- if outputs/fusion/ours_best.pt exists
Optional --dump K saves K qualitative stacks [rgb | net depth | GT | error] as PNGs.

Run:
  conda run -n cv-env python flow2depth/eval_fusion.py [--cap 80] [--dump 8]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import sys
HERE = Path(__file__).resolve().parent           # repo/scripts
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))   # scripts + repo root

from fusion_dataset import FusionDataset                  # noqa: E402
from fusion_net import FusionDepthNet, disp_to_depth      # noqa: E402
from gt_depth import load_annotated_depth                 # noqa: E402
from metrics import metrics_one, mean_metrics, fmt        # noqa: E402  (shared metric defs)


# ---- classical baseline: per-pixel best-source select (no network) ----
def baseline_select(manifest, root, cap, sigma_flow=0.9, drive_name=None):
    rows = []
    for drv in manifest["drives"]:
        if drv["split"] != "test":
            continue
        if drive_name is not None and drv["name"] != drive_name:
            continue
        fx = float(drv["fx"])
        for npz in sorted(Path(drv["out_dir"]).glob("*.npz")):
            frame = int(npz.stem)
            d = np.load(npz)
            depth, parallax = d["depth"].astype(np.float32), d["parallax"].astype(np.float32)
            par_rad = np.deg2rad(np.maximum(parallax, 1e-6))
            sigma_Z = sigma_flow / (fx * par_rad)
            trust = np.where(depth > 0, np.exp(-sigma_Z), -1.0)        # invalid -> -1 (never picked)
            sel = np.argmax(trust, axis=0)                            # (H,W) best source
            H, W = depth.shape[1:]
            ij = (sel, np.arange(H)[:, None], np.arange(W)[None, :])
            pred = depth[ij]                                          # (H,W) selected depth
            gt16 = load_annotated_depth(root / drv["gt_depth_dir"], drv["gt_camera"],
                                        frame, drv["image_digits"], drv["annotated_frame_offset"])
            if gt16 is None:
                continue
            rows.append(metrics_one(torch.from_numpy(pred.reshape(-1)),
                                    torch.from_numpy(gt16.reshape(-1)), cap))
    return mean_metrics(rows)


@torch.no_grad()
def eval_net(variant, ckpt, manifest_path, root, dev, cap, dump=0, out=None, drives=None):
    ds = FusionDataset(manifest_path, split="test", variant=variant, root=root, drives=drives)
    state = torch.load(ckpt, map_location=dev)
    net = FusionDepthNet(in_ch=state["in_ch"]).to(dev).eval()
    net.load_state_dict(state["net"])
    rows = []
    for i in range(len(ds)):
        s = ds[i]
        x = s["input"].unsqueeze(0).to(dev)
        gt = s["gt_depth"].to(dev).reshape(-1)
        depth = disp_to_depth(net(x)[0])[0, 0].reshape(-1)
        rows.append(metrics_one(depth, gt, cap))
        if dump and i < dump and out is not None:
            _dump_stack(out / f"{variant}_{s['frame']:010d}.png", s, depth, cap)
    return mean_metrics(rows)


def _colorize(depth_hw, cap):
    z = np.clip(depth_hw / cap, 0, 1)
    bgr = cv2.applyColorMap((255 * (1 - z)).astype(np.uint8), cv2.COLORMAP_JET)
    bgr[depth_hw <= 0] = 0
    return bgr


def _dump_stack(path, sample, depth_flat, cap):
    H, W = sample["gt_depth"].shape[-2:]
    rgb = (sample["input"][:3].permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1]
    net_d = depth_flat.detach().cpu().numpy().reshape(H, W)
    gt = sample["gt_depth"][0].numpy()
    err = np.zeros((H, W), np.float32)
    v = gt > 0
    err[v] = np.abs(net_d[v] - gt[v]) / gt[v]
    err_bgr = cv2.applyColorMap((np.clip(err / 0.3, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    err_bgr[~v] = 0
    stack = np.vstack([rgb, _colorize(net_d, cap), _colorize(gt, cap), err_bgr])
    cv2.imwrite(str(path), stack)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=HERE.parent / "data/fusion_dataset/manifest.json")
    ap.add_argument("--ckpt-dir", type=Path, default=HERE.parent / "outputs/fusion")
    ap.add_argument("--cap", type=float, default=80.0)
    ap.add_argument("--sigma-flow", type=float, default=0.9)
    ap.add_argument("--dump", type=int, default=0, help="save K qualitative stacks")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.load(open(a.manifest))
    root = HERE.parent
    dump_dir = a.ckpt_dir / "qual"
    if a.dump:
        dump_dir.mkdir(parents=True, exist_ok=True)

    test_drives = [d for d in manifest["drives"] if d["split"] == "test"]
    train_days = {d["name"][:10] for d in manifest["drives"] if d["split"] == "train"}
    print(f"TEST eval @ {a.cap:.0f}m cap  |  training days: {sorted(train_days)}\n" + "=" * 78)
    for drv in test_drives:
        name, day = drv["name"], drv["name"][:10]
        tag = "UNSEEN DAY" if day not in train_days else "seen day, new scene"
        print(f"\n--- {name}  ({tag})  n_npz={len(list(Path(drv['out_dir']).glob('*.npz')))} ---")
        print(fmt("baseline(select)", baseline_select(manifest, root, a.cap, a.sigma_flow, drive_name=name)))
        for variant in ("paper", "ours"):
            ck = a.ckpt_dir / f"{variant}_best.pt"
            if ck.exists():
                print(fmt(f"net({variant})", eval_net(variant, ck, a.manifest, root, dev, a.cap,
                                                       dump=a.dump, out=dump_dir, drives=[name])))
            else:
                print(f"net({variant})      -- no checkpoint at {ck}")
    if a.dump:
        print(f"\nqualitative stacks -> {dump_dir}")


if __name__ == "__main__":
    main()
