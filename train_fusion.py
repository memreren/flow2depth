"""
train_fusion.py -- train the depth-fusion CNN (fusion_net.FusionDepthNet) on the
precomputed dataset (build_dataset.py output), supervised by dense annotated GT.

Loss (paper Sec III-C):
  - multi-scale masked log-depth L1 (Eq.5): each of the 4 output disparities is
    upsampled to full res, converted to depth, and scored in log-depth only where GT
    exists (masked). Coarser scales down-weighted.
  - disparity smoothness (Eq.6): L1 of the Laplacian of the full-res disparity.
  total = depth_loss + lambda_s * smooth_loss   (lambda_s = 0.5)

Variants: "paper" (7ch, confidence) vs "ours" (9ch, sigma_Z trust + FB) -- the in_ch
is set automatically from one sample. Eval: AbsRel/RMSE/delta1, masked, 80m cap.

Run:
  conda run -n cv-env python flow2depth/train_fusion.py --variant ours --epochs 30 --batch 8
  ... --limit-steps 4 --workers 0      # smoke test
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

from fusion_dataset import FusionDataset, masked_logL1   # noqa: E402
from fusion_net import FusionDepthNet, disp_to_depth      # noqa: E402

SCALE_WEIGHTS = (1.0, 0.5, 0.25, 0.125)   # finer scales matter more


def laplacian_l1(disp):
    """L1 of the discrete Laplacian (2nd-order diffs) of disparity -- paper Eq.6."""
    c = disp[..., 1:-1, 1:-1]
    dxx = disp[..., 1:-1, 2:] - 2 * c + disp[..., 1:-1, :-2]
    dyy = disp[..., 2:, 1:-1] - 2 * c + disp[..., :-2, 1:-1]
    return dxx.abs().mean() + dyy.abs().mean()


def compute_loss(disps, gt, mask, lam_s=0.5):
    H, W = gt.shape[-2:]
    dloss = 0.0
    for w, disp in zip(SCALE_WEIGHTS, disps):
        if disp.shape[-2:] != (H, W):
            disp = F.interpolate(disp, size=(H, W), mode="bilinear", align_corners=False)
        dloss = dloss + w * masked_logL1(disp_to_depth(disp), gt, mask)
    sloss = laplacian_l1(disps[0])
    total = dloss + lam_s * sloss
    return total, float(dloss.detach()), float(sloss.detach())


@torch.no_grad()
def evaluate(net, loader, dev, cap=80.0, max_steps=None):
    net.eval()
    ar, rm, d1 = [], [], []
    for i, b in enumerate(loader):
        if max_steps and i >= max_steps:
            break
        x, gt, m = b["input"].to(dev), b["gt_depth"].to(dev), b["mask"].to(dev)
        depth = disp_to_depth(net(x)[0])
        valid = (m > 0.5) & (gt > 0) & (gt < cap)
        if valid.sum() == 0:
            continue
        p, g = depth[valid], gt[valid]
        ar.append((torch.abs(p - g) / g).mean().item())
        rm.append(torch.sqrt(((p - g) ** 2).mean()).item())
        d1.append((torch.maximum(p / g, g / p) < 1.25).float().mean().item())
    net.train()
    return dict(absrel=float(np.mean(ar)), rmse=float(np.mean(rm)), d1=float(np.mean(d1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=HERE.parent / "data/fusion_dataset/manifest.json")
    ap.add_argument("--variant", choices=["paper", "ours"], default="ours")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)   # bs4 = full-res sweet spot on 6GB (bs8 thrashes VRAM -> 3x slower/img)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam-s", type=float, default=0.5)
    ap.add_argument("--sigma", type=float, default=20.0)
    ap.add_argument("--sigma-flow", type=float, default=0.9)
    ap.add_argument("--eval-cap", type=float, default=80.0)
    ap.add_argument("--workers", type=int, default=6)  # keep data loading hidden behind the faster bs4 steps
    ap.add_argument("--patience", type=int, default=8,
                    help="early stop if val AbsRel has not improved for this many epochs (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE.parent / "outputs/fusion")
    ap.add_argument("--limit-steps", type=int, default=None, help="cap train/val steps (smoke test)")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = HERE.parent
    a.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    dkw = dict(manifest_path=a.manifest, variant=a.variant, sigma=a.sigma,
               sigma_flow_px=a.sigma_flow, root=root, uniform_crop=True)
    tr = FusionDataset(split="train", **dkw)
    va = FusionDataset(split="val", **dkw)
    in_ch = tr[0]["input"].shape[0]
    print(f"variant={a.variant} in_ch={in_ch} | train={len(tr)} val={len(va)} | "
          f"crop={tr.crop_hw} | dev={dev}", flush=True)

    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                    pin_memory=(dev.type == "cuda"), drop_last=True)
    vl = DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=a.workers,
                    pin_memory=(dev.type == "cuda"))

    net = FusionDepthNet(in_ch=in_ch).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)

    best, best_ep, no_improve = float("inf"), -1, 0
    for ep in range(a.epochs):
        net.train()
        t0, run = time.time(), 0.0
        for i, b in enumerate(tl):
            if a.limit_steps and i >= a.limit_steps:
                break
            x, gt, m = b["input"].to(dev), b["gt_depth"].to(dev), b["mask"].to(dev)
            loss, dl, sl = compute_loss(net(x), gt, m, lam_s=a.lam_s)
            opt.zero_grad(); loss.backward(); opt.step()
            lv = loss.item()
            run += lv
            if i == 0 or (i + 1) % 25 == 0:      # i==0 = live heartbeat that the epoch started
                its = (i + 1) / (time.time() - t0)
                print(f"  ep{ep} it{i+1}/{len(tl)} loss {lv:.4f} "
                      f"(depth {dl:.4f} smooth {sl:.4f}) | {its:.2f} it/s", flush=True)
        mval = evaluate(net, vl, dev, cap=a.eval_cap, max_steps=a.limit_steps)
        nb = i + 1
        print(f"ep{ep}: train_loss {run/max(1,nb):.4f} | val AbsRel {mval['absrel']:.4f} "
              f"RMSE {mval['rmse']:.2f} d1 {mval['d1']:.4f} | {time.time()-t0:.0f}s", flush=True)
        torch.save({"net": net.state_dict(), "epoch": ep, "val": mval, "variant": a.variant,
                    "in_ch": in_ch}, a.out / f"{a.variant}_last.pt")
        if mval["absrel"] < best:
            best, best_ep, no_improve = mval["absrel"], ep, 0
            torch.save({"net": net.state_dict(), "epoch": ep, "val": mval, "variant": a.variant,
                        "in_ch": in_ch}, a.out / f"{a.variant}_best.pt")
            print(f"  -> new best val AbsRel {best:.4f} (saved {a.variant}_best.pt)")
        else:
            no_improve += 1
            if a.patience and no_improve >= a.patience:
                print(f"early stop: no val improvement for {a.patience} epochs "
                      f"(best {best:.4f} @ ep{best_ep})")
                break
    print(f"DONE. best val AbsRel {best:.4f} @ ep{best_ep} | checkpoints in {a.out}")


if __name__ == "__main__":
    main()
