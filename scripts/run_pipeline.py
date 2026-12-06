#!/usr/bin/env python3
"""End-to-end pipeline on one run: ArUco detection + VO front-end, camera–IMU
calibration, four estimators (ArUco-only, VIO-only, EKF-SLAM, pose graph),
evaluation and plots.

Usage:
    python scripts/run_pipeline.py --run data/raw/sim_loop
    python scripts/run_pipeline.py --run data/raw/run_01 --intrinsics data/calibration/intrinsics.yaml
    # relocalization against a map built by an earlier run:
    python scripts/run_pipeline.py --run data/raw/sim_repeat --map results/sim_loop/landmark_map.yaml

Outputs land in results/<run_name>/ (summary.json, trajectory_*.csv, *.png, landmark_map.yaml).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import METHODS, PipelineConfig, process_run  # noqa: E402


def print_summary(s: dict) -> None:
    det = s["detection"]
    print(f"\n=== {s['run']}  ({s['frames_processed']} frames, {s['duration_s']:.1f} s) ===")
    print(f"Front-end: {s['frontend']['fps']:.1f} fps, VO keyframes {s['frontend']['vo_keyframes']}, "
          f"detection rate {det['detection_rate_pct']:.1f}%, markers seen {sorted(map(int, det['detections_per_id']))}")
    c = s["calibration"]
    print(f"Cam–IMU: {c['R_bc_source']}, time offset {c['time_offset_s'] * 1000:.0f} ms"
          + (f" (auto residual {c['auto']['residual_deg']:.2f} deg, {c['auto']['n_pairs']} pairs)" if c.get("auto") else ""))
    print(f"World frame: {s['anchor_mode']}")
    hdr = f"{'method':34s} {'ATE[m]':>8s} {'noMk[m]':>8s} {'end[m]':>8s} {'drift%':>7s} {'rot[deg]':>8s} {'map[m]':>8s} {'gap[m]':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in s["methods"].items():
        def f(k, src=m):
            v = src.get(k)
            return f"{v:8.3f}" if isinstance(v, (int, float)) else f"{'-':>8s}"
        mm = m.get("marker_map", {})
        print(f"{m['label']:34s} {f('ate_rmse_m')} {f('ate_rmse_no_marker_m')} {f('endpoint_err_m')} "
              f"{f('drift_pct_of_path')[1:]} {f('rot_rmse_deg')} {f('pos_rmse_m', mm)} {f('start_end_gap_m')[1:]}")
    slam = s["methods"].get("ekf_slam", {})
    for ev in slam.get("loop_events", []):
        print(f"  loop closure: marker {ev['marker_id']} after {ev['gap_s']:.1f}s gap at t={ev['t']:.1f}s — "
              f"error {ev['error_before_m']:.3f} m -> {ev['error_after_m']:.3f} m")
    if slam.get("reloc_events_s"):
        print(f"  relocalization resets at t = {[round(x, 1) for x in slam['reloc_events_s']]}")


def _parse_ids(spec):
    if not spec:
        return None
    ids = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        ids += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return tuple(ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--intrinsics", type=Path, default=None)
    ap.add_argument("--marker-size-mm", type=float, default=None)
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--anchors", choices=["first", "all", "none"], default="first",
                    help="which surveyed markers (marker_gt.yaml) fix the world frame; the rest are estimated")
    ap.add_argument("--map", type=Path, default=None, help="relocalize against this saved landmark_map.yaml")
    ap.add_argument("--cam-imu", default="auto", choices=["auto", "portrait", "landscape_left", "landscape_right"])
    ap.add_argument("--time-offset", default="auto", help="'auto' or seconds (imu_time = cam_time + offset)")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth video frame")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--ids", default=None, help="accepted marker IDs, e.g. '0-6' or '0,2,5' (default: IDs in marker_gt.yaml)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = PipelineConfig(
        marker_size_m=args.marker_size_mm / 1000 if args.marker_size_mm else None,
        dictionary=args.dict, anchors=args.anchors, map_path=str(args.map) if args.map else None,
        cam_imu=args.cam_imu, time_offset=args.time_offset if args.time_offset == "auto" else float(args.time_offset),
        frame_stride=args.stride, marker_ids=_parse_ids(args.ids), methods=tuple(args.methods.split(",")), use_cache=not args.no_cache)

    last = {"stage": None}

    def progress(stage: str, frac: float) -> None:
        if stage != last["stage"]:
            print(f"[{stage}]", flush=True)
            last["stage"] = stage

    summary = process_run(args.run, args.out, args.intrinsics, cfg, progress)
    print_summary(summary)
    print(f"\nOutputs: {args.out or Path('results') / args.run.name}/")


if __name__ == "__main__":
    main()
