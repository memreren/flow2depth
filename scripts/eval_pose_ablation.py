"""eval_pose_ablation.py -- `ours` net with ESTIMATED (essential-matrix) poses, +/- refinement,
on the test drives. Adds the "estimated" and "estimated+refine" columns to the pose ladder; the
reference column (GT for odometry drives, OXTS for the non-odometry 0022) is measured elsewhere
(eval_fusion / eval_oxts_refine).

Per (target, source) pair the relative pose is estimated from the FB-consistent optical flow via
the essential matrix (R + translation DIRECTION); |t| is rescaled to the reference magnitude
(GT for odometry drives, OXTS for 0022 -- essential cannot recover metric scale). Frame pairing
uses the reference poses (adaptive baseline>0.8m), so we score the EXACT same frames as the
reference eval. Essential can fail on low-texture frames -> falls back to the reference pose;
we REPORT the fallback rate and KEEP those frames. ours only.

Run (from repo root, inside cv-env):
  conda run --no-capture-output -n cv-env python -u flow2depth/eval_pose_ablation.py [--limit N]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent           # repo/scripts
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))   # scripts + repo root

from online_viewer import Config, FlowDepthEngine       # noqa: E402
from fusion_dataset import assemble_channels            # noqa: E402
from fusion_net import disp_to_depth                    # noqa: E402
from gt_depth import load_annotated_depth               # noqa: E402
from metrics import metrics_one, mean_metrics, fmt      # noqa: E402


def make_engine(meta, root):
    common = dict(
        cam="P0", camera=meta["gt_camera"], image_digits=meta["image_digits"],
        img_dir=root / meta["img_dir"], flow_method="raft", raft_color=True, device="auto",
        source_method="gaps", source_gaps=(1, -1), fusion_gaps=(1, -1),
        baseline_thresh=0.8, max_lookback=20, sigma=20.0, sigma_flow_px=0.9,
        pose_source="essential",
        fusion_net_ckpt=root / "outputs/fusion/ours_best.pt", fusion_net_variant="ours",
    )
    if meta.get("pose_source") == "oxts":                       # non-odometry drive: raw calib + OXTS base
        day = meta["name"][:10]
        cd = root / f"data/{day}_calib"
        if not (cd / "calib_cam_to_cam.txt").exists():
            cd = root / f"data/{day}_calib/{day}"
        return FlowDepthEngine(Config(
            **common, calib=None, poses=None, oxts_dir=root / f"data/{meta['name']}_sync/oxts",
            calib_cam_to_cam=cd / "calib_cam_to_cam.txt", calib_velo_to_cam=cd / "calib_velo_to_cam.txt",
            calib_imu_to_velo=cd / "calib_imu_to_velo.txt"))
    seq = meta["seq"]
    return FlowDepthEngine(Config(
        **common, calib=root / f"data/data_odometry_gray/dataset/sequences/{seq}/calib.txt",
        poses=root / f"data/data_odometry_poses/dataset/poses/{seq}.txt"))


def eval_drive(meta, root, dev, limit=None):
    eng = make_engine(meta, root); net = eng._net
    assert net is not None, "net not loaded"
    fx = float(eng.K[0, 0])
    gt_dir = root / meta["gt_depth_dir"]
    frames = [int(Path(p).stem) for p in sorted(glob.glob(str(root / meta["out_dir"] / "*.npz")))]
    if limit:
        frames = frames[:limit]
    ref = "OXTS" if meta.get("pose_source") == "oxts" else "GT"

    @torch.no_grad()
    def run(props, dk, ek, pk, fb, t):
        x = assemble_channels(eng.load_color(t) / 255.0,
                              np.stack([p[dk] for p in props]), np.stack([p[ek] for p in props]),
                              np.stack([p[pk] for p in props]), fb, "ours", fx, 20.0, 0.9)
        disp = net(torch.from_numpy(x).unsqueeze(0).to(dev))[0]
        return disp_to_depth(disp)[0, 0].reshape(-1)

    rows0, rows1, nfb, t0 = [], [], 0, time.time()
    for k, t in enumerate(frames):
        props, srcs, ok = [], [], True
        for sign in (+1, -1):
            s, b = eng.adaptive_source(t, sign)
            if s is None or b < 0.3:
                ok = False; break
            props.append(eng._proposal(t, s)); srcs.append((s, b))
        if not ok:
            continue
        gt = load_annotated_depth(gt_dir, meta["gt_camera"], t, meta["image_digits"], meta["annotated_frame_offset"])
        if gt is None:
            continue
        if any(p["pose_info"] and p["pose_info"].get("failed") for p in props):
            nfb += 1                                             # essential failed -> used reference pose
        gt_t = torch.from_numpy(gt.reshape(-1)).to(dev)
        fb = np.stack([p["fb"].astype(np.float32) for p in props])
        d0 = run(props, "depth", "err", "parallax", fb, t)      # estimated
        eng._refine_props(props, srcs, t)
        d1 = run(props, "depth_ref", "err_ref", "parallax_ref", fb, t)  # estimated + refine
        rows0.append(metrics_one(d0, gt_t, 80.0)); rows1.append(metrics_one(d1, gt_t, 80.0))
        if (k + 1) % 50 == 0:
            print(f"  {meta['name'][-4:]} {k+1}/{len(frames)} ({(time.time()-t0)/(k+1):.2f}s/frame)", flush=True)
    n = len(rows0)
    dt = time.time() - t0
    print(f"\n--- {meta['name']}  (ref={ref}, n={n}, essential-fallback {nfb}/{n}="
          f"{100*nfb/max(1,n):.1f}%, {dt/max(1,n):.2f}s/frame, {dt/60:.1f}min) ---", flush=True)
    print(fmt("estimated       ", mean_metrics(rows0)))
    print(fmt("estimated+refine", mean_metrics(rows1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="frames per drive (calibration)")
    a = ap.parse_args()
    root = HERE.parent
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = json.load(open(root / "data/fusion_dataset/manifest.json"))
    test = [d for d in man["drives"] if d["split"] == "test"]
    print("POSE ABLATION (ours, estimated essential poses +/- refine) @80m cap\n" + "=" * 72, flush=True)
    for meta in test:
        eval_drive(meta, root, dev, limit=a.limit)


if __name__ == "__main__":
    main()
