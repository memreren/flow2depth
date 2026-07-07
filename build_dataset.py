"""
build_dataset.py -- precompute fusion-network training tensors.

For each drive in a manifest, walk the target frames that have dense annotated GT,
and for each source gap compute the flow->depth proposal (reusing FlowDepthEngine,
so it's the validated RGB-RAFT + cam2 pose-conjugation pipeline). Dump the
per-source maps to one compressed .npz per frame.

Stored per frame (all stacked (n_src, H, W)):
    depth     float16  per-source depth proposal (0 = invalid)
    reproj    float16  per-source reprojection error  -> paper confidence = exp(-reproj/sigma)
    parallax  float16  per-source parallax (deg)      -> our sigma_Z = sigma_flow/(fx*parallax_rad)
    fb        uint8    per-source forward-backward consistency mask
    gaps, src_frames, baselines  bookkeeping

NOT stored (read from disk at train time via manifest.json):
    target image_02 PNG, dense annotated GT PNG.
So confidence/sigma_Z/gates are derived on load -> tuning needs no re-dump.

Run:
  conda run -n cv-env python flow2depth/build_dataset.py --config configs/fusion_dataset.toml
  ... --drives 2011_09_30_drive_0016 --limit 3      # smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import kitti_io as kio                               # noqa: E402
from online_viewer import Config, FlowDepthEngine   # noqa: E402
from gt_depth import load_annotated_depth            # noqa: E402


def build_drive(drive: dict, dflt: dict, out_root: Path, limit: int | None = None) -> dict:
    name, split = drive["name"], drive["split"]
    pose_source = drive.get("pose_source", "gt")
    is_oxts = (pose_source == "oxts")          # drive has no odometry correspondence -> raw calib + OXTS
    seq = str(drive.get("seq", "oxts"))
    gt_split = drive.get("gt_split", split)   # KITTI annotated subdir (train/val), != our split
    gaps = tuple(int(g) for g in dflt["source_gaps"])
    digits = int(dflt["image_digits"])
    offset = int(dflt["annotated_frame_offset"])
    gt_cam = str(dflt["gt_camera"])
    min_base = float(dflt["fusion_min_baseline"])
    stride = int(drive.get("stride", dflt["stride"]))   # per-drive override (e.g. leaner val)
    # Source selection: "adaptive" (paper Sec IV-A -- for each gap SIGN, pick the nearest frame
    # with baseline > baseline_thresh, so proposals are well-conditioned regardless of speed) or
    # "gaps" (legacy: the exact frame gap). In adaptive mode only the sign of each source_gap
    # (backward vs forward) is used; the realized gap varies per frame.
    selection = str(dflt.get("selection", "adaptive"))
    baseline_thresh = float(dflt.get("baseline_thresh", 0.8))
    max_lookback = int(dflt.get("max_lookback", 20))

    img_dir = f"data/{name}_sync/image_02/data"
    gt_dir = Path(f"data/data_depth_annotated/{gt_split}/{name}_sync/proj_depth/groundtruth")

    common = dict(
        img_dir=Path(img_dir), cam="P0", camera=gt_cam, image_digits=digits,
        flow_method=dflt["flow_method"], raft_weights=dflt["raft_weights"],
        raft_scale=float(dflt["raft_scale"]), raft_color=bool(dflt["raft_color"]),
        fb_thresh=float(dflt["fb_thresh"]), sigma=float(dflt["sigma"]),
        device=dflt["device"], source_method="gaps", source_gaps=gaps,
        baseline_thresh=baseline_thresh, max_lookback=max_lookback,
    )
    if is_oxts:
        # no odometry seq: intrinsic from the raw day calib (P_rect_02), poses from OXTS.
        day = name[:10]
        cd = f"data/{day}_calib/{day}"                     # nested layout (10_03, 09_30)
        if not Path(f"{cd}/calib_cam_to_cam.txt").exists():
            cd = f"data/{day}_calib"                       # flat layout (09_26, 09_28)
        cfg = Config(**common, calib=None, poses=None, pose_source="oxts",
                     oxts_dir=Path(f"data/{name}_sync/oxts"),
                     calib_cam_to_cam=Path(f"{cd}/calib_cam_to_cam.txt"),
                     calib_velo_to_cam=Path(f"{cd}/calib_velo_to_cam.txt"),
                     calib_imu_to_velo=Path(f"{cd}/calib_imu_to_velo.txt"))
    else:
        cfg = Config(**common,
                     calib=Path(f"data/data_odometry_gray/dataset/sequences/{seq}/calib.txt"),
                     poses=Path(f"data/data_odometry_poses/dataset/poses/{seq}.txt"))
    engine = FlowDepthEngine(cfg)
    fx = float(engine.K[0, 0])

    # Raw<->odometry frame offset. For most drives odometry seq starts at raw frame 0
    # (offset 0). A few (e.g. seq08 = 0028 starts at raw 1100) don't: odometry pose index i
    # == raw frame (i + pose_offset). Images/GT are raw-indexed, so re-index the poses to RAW
    # space -- pad the front [0, pose_offset) with NaN so those frames are never a valid source.
    pose_offset = int(drive.get("pose_offset", 0))
    if pose_offset:
        P = engine.poses                                  # (n_odom,4,4), = raw frame pose_offset..
        n_raw = pose_offset + P.shape[0]
        padded = torch.full((n_raw, 4, 4), float("nan"), dtype=P.dtype, device=P.device)
        padded[pose_offset:] = P
        engine.poses = engine._poses_gt = padded
        engine.centers = kio.camera_centers(padded)       # NaN centers -> baseline NaN -> never picked
        engine.n_poses = n_raw
        print(f"  (pose_offset {pose_offset}: re-indexed poses to raw space, "
              f"valid raw frames [{pose_offset}, {n_raw - 1}])")

    tag = (f"{name[5:7]}{name[8:10]}_{name.split('_')[-1]}" if is_oxts
           else f"seq{seq}_{name.split('_')[-1]}")          # oxts: 0926_0022 ; odom: seq04_0016
    out_dir = out_root / split / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_cam_dir = gt_dir / f"image_{gt_cam}"
    if not gt_cam_dir.exists():
        raise FileNotFoundError(f"GT dir missing: {gt_cam_dir}")
    gt_frames = sorted(int(p.stem) for p in gt_cam_dir.glob("*.png"))
    # GT covers raw frames [5, N-6], but odometry poses cover only [pose_offset, n_poses-1]
    # -> drop target frames outside that (no T_ts). Forward sources at the very end and
    # backward sources into the padded front are skipped per-source below.
    n_drop = sum(not (pose_offset <= t < engine.n_poses) for t in gt_frames)
    gt_frames = [t for t in gt_frames if pose_offset <= t < engine.n_poses][::stride]
    if n_drop:
        print(f"  (dropped {n_drop} GT frames outside pose range "
              f"[{pose_offset}, {engine.n_poses - 1}])")
    if limit:
        gt_frames = gt_frames[:limit]

    sel_desc = (f"adaptive (baseline>{baseline_thresh}m, dirs {[('back' if g > 0 else 'fwd') for g in gaps]})"
                if selection == "adaptive" else f"gaps {list(gaps)}")
    print(f"\n=== {name} (seq{seq}, {split}) : {len(gt_frames)} candidate frames "
          f"(stride {stride}), sources {sel_desc} ===")
    saved, skipped, t_start, bytes_total = 0, 0, time.time(), 0
    for i, t in enumerate(gt_frames):
        if load_annotated_depth(gt_dir, gt_cam, t, digits, offset) is None:
            skipped += 1
            continue
        depths, reprojs, pars, fbs, srcs, bases = [], [], [], [], [], []
        ok = True
        for g in gaps:
            if selection == "adaptive":
                s, base = engine.adaptive_source(t, 1 if g > 0 else -1)
            else:
                s, base = engine.source_from_gap(t, g)
            if s is None or base < min_base:
                ok = False
                break
            p = engine._proposal(t, s)
            # clip to an f16-safe range: degenerate (near-FoE) pixels can give huge
            # depth / reproj that overflow float16 -> inf. Such pixels are unconstrained
            # anyway (tiny parallax -> sigma_Z huge -> trust~0; huge reproj -> conf~0),
            # so clipping is lossless in practice. Loader works in disparity (1/depth).
            depths.append(np.clip(p["depth"], 0.0, 6e4).astype(np.float16))
            reprojs.append(np.clip(p["err"], 0.0, 6e4).astype(np.float16))
            pars.append(p["parallax"].astype(np.float16))
            fbs.append(p["fb"].astype(np.uint8))
            srcs.append(int(s))
            bases.append(float(base))
        if not ok:
            skipped += 1
            continue
        out_path = out_dir / f"{t:0{digits}d}.npz"
        np.savez_compressed(
            out_path,
            depth=np.stack(depths), reproj=np.stack(reprojs),
            parallax=np.stack(pars), fb=np.stack(fbs),
            gaps=np.array([t - s for s in srcs], np.int32),   # realized gaps (adaptive: vary per frame)
            src_frames=np.array(srcs, np.int32),
            baselines=np.array(bases, np.float32),
        )
        bytes_total += out_path.stat().st_size
        saved += 1
        if (i + 1) % 25 == 0 or i + 1 == len(gt_frames):
            dt = time.time() - t_start
            print(f"  [{i+1}/{len(gt_frames)}] saved {saved} skipped {skipped} "
                  f"| {dt/(i+1):.2f}s/frame | {bytes_total/1e6:.0f} MB so far")

    meta = dict(
        name=name, seq=seq, split=split, gaps=list(gaps), pose_source=pose_source,
        selection=selection, baseline_thresh=baseline_thresh, max_lookback=max_lookback,
        pose_offset=pose_offset,
        img_dir=img_dir, image_digits=digits,
        gt_depth_dir=str(gt_dir), gt_camera=gt_cam, annotated_frame_offset=offset,
        fx=fx, K=engine.K.detach().cpu().numpy().tolist(),
        out_dir=str(out_dir), n_frames=saved, n_skipped=skipped,
        mb=round(bytes_total / 1e6, 1),
        mb_per_frame=round(bytes_total / 1e6 / max(1, saved), 3),
    )
    print(f"  -> {saved} frames, {meta['mb']} MB ({meta['mb_per_frame']} MB/frame)")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--drives", type=str, default=None,
                    help="comma-separated drive names to build (default: all)")
    ap.add_argument("--limit", type=int, default=None,
                    help="only first N frames per drive (smoke test)")
    a = ap.parse_args()

    with open(a.config, "rb") as f:
        manifest = tomllib.load(f)
    dflt = manifest["defaults"]
    drives = manifest["drives"]
    if a.drives:
        want = set(a.drives.split(","))
        drives = [d for d in drives if d["name"] in want]
    out_root = Path(dflt["out_dir"])

    metas = []
    for d in drives:
        metas.append(build_drive(d, dflt, out_root, limit=a.limit))

    out_root.mkdir(parents=True, exist_ok=True)
    manifest_out = out_root / "manifest.json"
    # merge into an existing manifest so building a subset (e.g. --drives 0033) does
    # not drop the drives already built in earlier runs.
    by_name = {}
    if manifest_out.exists():
        try:
            for m in json.load(open(manifest_out)).get("drives", []):
                by_name[m["name"]] = m
        except Exception:
            pass
    for m in metas:
        by_name[m["name"]] = m
    payload = dict(
        defaults=dflt, drives=list(by_name.values()),
        channels=dict(
            stored=["depth", "reproj", "parallax", "fb"],
            derived_at_train=dict(
                paper_confidence="exp(-reproj/sigma)",
                sigma_Z_rel="sigma_flow_px/(fx*deg2rad(parallax))",
            ),
            read_from_disk=["image_02 (img_dir)", "dense GT (gt_depth_dir/image_<gt_camera>)"],
        ),
    )
    with open(manifest_out, "w") as f:
        json.dump(payload, f, indent=2)
    total = sum(m["n_frames"] for m in metas)
    mb = sum(m["mb"] for m in metas)
    print(f"\nDONE. {total} frames across {len(metas)} drive(s), {mb:.0f} MB total. "
          f"Manifest -> {manifest_out}")


if __name__ == "__main__":
    main()
