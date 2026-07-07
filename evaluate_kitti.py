#!/usr/bin/env python3
r"""
evaluate_kitti.py -- headless evaluator for the flow-to-depth fusion pipeline.

Walks a KITTI sequence and, for every target frame, runs the SAME online pipeline
the viewer uses (RAFT flow -> two-source depth proposals -> trained fusion CNN),
scores the dense network depth against KITTI dense ground truth, and writes a small
CSV of metrics + timings. Optionally renders the colorized depth to an mp4 so the
qualitative result is a few MB instead of thousands of PNGs.

This is the network's output only (no classical-baseline column); the classical
fusion comparison lives in the notes / thesis.

Outputs (under --output-root):
  per_frame.csv : one row per scored frame
                  frame, src_back, src_fwd, baseline_m, n_gt,
                  abs_rel, sq_rel, rms, log_rms, d1, pose_fallback,
                  ms_flow, ms_net, ms_total
  summary.csv   : one run-level row (mean + median AbsRel, mean of the rest,
                  mean ms/frame, frame coverage, essential-pose fallback rate)
  config.json   : the resolved run configuration
  depth.mp4     : only with --save-video (colorized network depth; --video-rgb
                  stacks the RGB frame above it)

Run (from repo root, inside the env):
  python evaluate_kitti.py --config configs/default.toml \
      --num-frames 250 --save-video --output-root outputs/eval_seq04
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import fields as dataclass_fields
from pathlib import Path

import cv2
import numpy as np
import torch

import os
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import kitti_io as kio                                    # noqa: E402
from online_viewer import Config, FlowDepthEngine         # noqa: E402
from gt_depth import load_annotated_depth                 # noqa: E402
from metrics import metrics_one, mean_metrics, fmt        # noqa: E402
from config_io import load_argparse_defaults              # noqa: E402


_TUPLE_FIELDS = {"source_gaps", "fusion_gaps", "fusion_sigma_flow"}
_PER_FRAME_COLS = ["frame", "src_back", "src_fwd", "baseline_m", "n_gt",
                   "abs_rel", "sq_rel", "rms", "log_rms", "d1", "pose_fallback",
                   "ms_flow", "ms_net", "ms_total"]


def build_config(config_paths, overrides: dict) -> Config:
    """Construct a Config from the TOML file(s) (same loader as the viewer) plus a
    handful of CLI overrides. Unknown TOML keys are ignored so one shared config
    file can serve both entry points."""
    valid = {f.name for f in dataclass_fields(Config)}
    merged = load_argparse_defaults([p for p in config_paths if p]) if config_paths else {}
    kw = {k: v for k, v in merged.items() if k in valid}
    for k, v in overrides.items():
        if v is not None:
            kw[k] = v
    for k in _TUPLE_FIELDS:
        if k in kw and isinstance(kw[k], list):
            kw[k] = tuple(kw[k])
    return Config(**kw)


def colorize_depth(depth_hw: np.ndarray, cap: float) -> np.ndarray:
    """(H,W) metres -> BGR JET, near=warm/red far=cool/blue, invalid=black."""
    z = np.clip(depth_hw / cap, 0.0, 1.0)
    bgr = cv2.applyColorMap((255 * (1.0 - z)).astype(np.uint8), cv2.COLORMAP_JET)
    bgr[depth_hw <= 0] = 0
    return bgr


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, action="append", default=[],
                    help="TOML config (repeatable; later files override earlier)")
    ap.add_argument("--weights", type=Path, default=None,
                    help="trained fusion checkpoint (overrides config fusion_net_ckpt)")
    ap.add_argument("--start", type=int, default=None, help="first target frame")
    ap.add_argument("--num-frames", type=int, default=None, help="limit number of frames")
    ap.add_argument("--stride", type=int, default=1, help="evaluate every Nth frame")
    ap.add_argument("--cap", type=float, default=80.0, help="depth cap for metrics (m)")
    ap.add_argument("--output-root", type=Path, default=None)
    ap.add_argument("--save-video", action="store_true", help="write depth.mp4")
    ap.add_argument("--video-rgb", action="store_true",
                    help="stack the RGB frame above the depth in the video")
    ap.add_argument("--video-fps", type=float, default=10.0)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    a = ap.parse_args()

    overrides = dict(fusion_net_ckpt=a.weights, output_root=a.output_root, device=a.device)
    cfg = build_config(a.config, overrides)
    if cfg.fusion_net_ckpt is None:
        ap.error("no fusion checkpoint: set fusion_net_ckpt in the config or pass --weights")
    if cfg.flow_method != "raft":
        print(f"[warn] flow_method='{cfg.flow_method}'; the net was trained on RAFT proposals. "
              f"Set flow_method='raft' in the config for in-distribution inputs.")

    out = Path(cfg.output_root)
    out.mkdir(parents=True, exist_ok=True)

    eng = FlowDepthEngine(cfg)
    n_img = min(kio.count_frames(str(cfg.img_dir)), eng.n_poses)
    start = a.start if a.start is not None else cfg.start
    end = cfg.end_frame if cfg.end_frame is not None else n_img
    if a.num_frames is not None:
        end = min(end, start + a.num_frames)
    frames = list(range(start, min(end, n_img), max(1, a.stride)))

    have_gt = cfg.gt_depth_dir is not None
    gt_dir = Path(cfg.gt_depth_dir) if have_gt else None
    gt_cam = cfg.gt_camera if cfg.gt_camera is not None else cfg.camera

    print(f"\n=============== flow2depth evaluate ===============")
    print(f"img_dir : {cfg.img_dir}")
    print(f"weights : {cfg.fusion_net_ckpt}")
    print(f"pose    : {cfg.pose_source}   flow: {cfg.flow_method}   cap: {a.cap:.0f} m")
    print(f"frames  : {len(frames)} (start={start} end={end} stride={a.stride})")
    print(f"gt      : {'annotated @ ' + str(gt_dir) if have_gt else 'NONE (inference/video only)'}")
    print("=" * 51 + "\n")

    writer = None
    rows_metric, csv_rows = [], []
    n_computed = n_fallback = 0
    t_wall = time.time()

    for k, t in enumerate(frames):
        res = eng.compute_net(t)                 # net-only (no refine)
        if res is None:                          # car stopped -> a source dropped for low baseline
            continue
        n_computed += 1
        depth = res.depth_before                 # (H,W) dense network depth
        srcs = res.fused_src or []
        src_back = next((s for s in srcs if s < t), -1)
        src_fwd = next((s for s in srcs if s > t), -1)
        fallback = int(any(pi and pi.get("failed") for pi in (res.pose_info or [])))
        n_fallback += fallback
        tm = res.timings
        ms_flow, ms_net = float(tm.get("flow_ms", 0.0)), float(tm.get("net_ms", 0.0))
        ms_total = ms_flow + float(tm.get("depth_before_ms", 0.0)) + ms_net

        row = dict(frame=t, src_back=src_back, src_fwd=src_fwd,
                   baseline_m=round(res.baseline, 4), n_gt="", pose_fallback=fallback,
                   ms_flow=round(ms_flow, 2), ms_net=round(ms_net, 2), ms_total=round(ms_total, 2),
                   abs_rel="", sq_rel="", rms="", log_rms="", d1="")
        if have_gt:
            gt = load_annotated_depth(gt_dir, gt_cam, t, cfg.image_digits, cfg.annotated_frame_offset)
            if gt is not None:
                m = metrics_one(torch.from_numpy(depth.reshape(-1)),
                                torch.from_numpy(gt.reshape(-1)), a.cap)
                if m is not None:
                    rows_metric.append(m)
                    row.update(n_gt=m["n_valid"],
                               abs_rel=round(m["abs_rel"], 4), sq_rel=round(m["sq_rel"], 4),
                               rms=round(m["rms"], 3), log_rms=round(m["log_rms"], 4),
                               d1=round(m["d1"], 4))
        csv_rows.append(row)

        if a.save_video:
            vis = colorize_depth(depth, a.cap)
            if a.video_rgb:
                rgb = eng.load_color(t).astype(np.uint8)[:, :, ::-1]  # RGB->BGR
                vis = np.vstack([rgb, vis])
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(out / "depth.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), a.video_fps, (w, h))
            writer.write(vis)

        if (k + 1) % 25 == 0 or k == len(frames) - 1:
            ar = f"{rows_metric[-1]['abs_rel']:.3f}" if rows_metric else "n/a"
            print(f"  {k+1}/{len(frames)}  frame {t}  absRel {ar}  "
                  f"{ms_total:.1f} ms  ({(time.time()-t_wall)/(k+1):.2f}s/it)", flush=True)

    if writer is not None:
        writer.release()

    # --- write per_frame.csv ---
    with open(out / "per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_PER_FRAME_COLS)
        w.writeheader()
        w.writerows(csv_rows)

    # --- summary ---
    agg = mean_metrics(rows_metric)
    mean_ms = float(np.mean([r["ms_total"] for r in csv_rows])) if csv_rows else 0.0
    mean_net_ms = float(np.mean([r["ms_net"] for r in csv_rows])) if csv_rows else 0.0
    summary = dict(
        n_frames_requested=len(frames), n_computed=n_computed, n_scored=agg.get("n_img", 0),
        coverage=round(n_computed / max(1, len(frames)), 4),
        pose_fallback_rate=round(n_fallback / max(1, n_computed), 4),
        abs_rel=agg.get("abs_rel", ""), abs_rel_med=agg.get("abs_rel_med", ""),
        sq_rel=agg.get("sq_rel", ""), rms=agg.get("rms", ""), log_rms=agg.get("log_rms", ""),
        d1=agg.get("d1", ""), d2=agg.get("d2", ""), d3=agg.get("d3", ""),
        ms_total_mean=round(mean_ms, 2), ms_net_mean=round(mean_net_ms, 2),
    )
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        w.writeheader()
        w.writerow(summary)

    # --- config.json ---
    def _ser(v):
        return str(v) if isinstance(v, Path) else v
    with open(out / "config.json", "w") as f:
        json.dump({f.name: _ser(getattr(cfg, f.name)) for f in dataclass_fields(cfg)}, f, indent=2)

    print("\n" + "=" * 51)
    print(fmt("net", agg))
    print(f"coverage {summary['coverage']*100:.1f}%  pose-fallback {summary['pose_fallback_rate']*100:.1f}%  "
          f"| {mean_ms:.1f} ms/frame (net {mean_net_ms:.1f} ms)")
    print(f"-> {out}/per_frame.csv, summary.csv" + (", depth.mp4" if a.save_video else ""))


if __name__ == "__main__":
    main()
