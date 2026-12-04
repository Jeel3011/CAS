#!/usr/bin/env python3
"""Live ArUco preview + recording (OpenCV window) — the laptop side of acquisition.

Source: a webcam index, or a phone camera stream (e.g. the Android "IP Webcam"
app: http://<phone-ip>:8080/video, or DroidCam). Shows detected markers with
their pose axes, distance and the camera position in the marker map, and
records video.mp4 + timestamps.csv into data/raw/<name>/.

Keys:  r = start/stop recording   q / Esc = quit

    python scripts/live_capture.py --source 0 --name live_01
    python scripts/live_capture.py --source http://192.168.1.23:8080/video --map results/run_01/landmark_map.yaml
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.camera_calibration import Intrinsics  # noqa: E402
from src.detection.aruco_detector import ArucoDetector  # noqa: E402
from src.mapping.landmark_map import LandmarkMap  # noqa: E402
from src.utils.transforms import invert_T  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0")
    ap.add_argument("--name", default=time.strftime("live_%Y%m%d_%H%M%S"))
    ap.add_argument("--intrinsics", type=Path, default=Path("data/calibration/intrinsics.yaml"))
    ap.add_argument("--marker-size-mm", type=float, default=150.0)
    ap.add_argument("--map", type=Path, default=None, help="landmark map: show the camera's position in it")
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Cannot open source {args.source!r}")
    ok, frame = cap.read()
    if not ok:
        sys.exit("No frames from source")
    h, w = frame.shape[:2]
    if args.intrinsics.exists() and Intrinsics.load(args.intrinsics).image_width == w:
        intr = Intrinsics.load(args.intrinsics)
        note = "calibrated"
    else:
        f = 0.9 * w
        intr = Intrinsics(w, h, [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], [0.0] * 5, -1.0)
        note = "UNCALIBRATED (rough focal length)"
    det = ArucoDetector(intr, args.marker_size_mm / 1000)
    lmap = LandmarkMap.load(args.map) if args.map else None

    out_dir = Path("data/raw") / args.name
    writer, ts_rows = None, []
    recording = False
    t_last, fps = time.time(), 0.0
    print(f"{w}x{h}, intrinsics {note}.  r = record, q = quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_ns = time.time_ns()
        dets = det.detect_frame(frame)
        if recording:
            if writer is None:
                out_dir.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(out_dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            writer.write(frame)
            ts_rows.append((len(ts_rows), t_ns))
        vis = det.annotate(frame, dets)
        for d in dets:
            c = d.corners_px.mean(axis=0).astype(int)
            dist = np.linalg.norm(d.T_cam_marker[:3, 3])
            cv2.putText(vis, f"ID{d.marker_id} {dist:.2f}m", (int(c[0]) - 40, int(c[1]) + 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2, cv2.LINE_AA)
        if lmap and dets:
            known = [d for d in dets if d.marker_id in lmap.landmarks]
            if known:
                d = min(known, key=lambda d: np.linalg.norm(d.T_cam_marker[:3, 3]))
                p = (lmap.landmarks[d.marker_id].T_world_marker @ invert_T(d.T_cam_marker))[:3, 3]
                cv2.putText(vis, f"camera in map: x={p[0]:.2f} y={p[1]:.2f} z={p[2]:.2f} (via M{d.marker_id})",
                            (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
        t_last = now
        hud = f"{fps:4.1f} fps  markers {[d.marker_id for d in dets]}  " + (f"REC {len(ts_rows)}" if recording else "r=record q=quit")
        cv2.putText(vis, hud, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if recording else (255, 255, 0), 2,
                    cv2.LINE_AA)
        cv2.imshow("CAS live capture", vis)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("r"):
            recording = not recording
            print("recording" if recording else "paused")
    cap.release()
    cv2.destroyAllWindows()
    if writer is not None:
        writer.release()
        pd.DataFrame(ts_rows, columns=["frame_idx", "time_ns"]).to_csv(out_dir / "timestamps.csv", index=False)
        (out_dir / "meta.yaml").write_text(yaml.safe_dump({"source": "live capture", "camera": str(args.source),
                                                            "intrinsics": note}))
        print(f"Saved {len(ts_rows)} frames to {out_dir}/ (add imu.csv via the Sensor Logger importer)")


if __name__ == "__main__":
    main()
