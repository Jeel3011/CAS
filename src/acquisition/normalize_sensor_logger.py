"""Convert a phone recording into the pipeline's run layout.

Input: a Sensor Logger export (folder or .zip) containing ``Gyroscope.csv`` and
``TotalAcceleration.csv`` / ``Accelerometer.csv`` (+ ``Gravity.csv``), columns
``time`` (ns), ``x``, ``y``, ``z`` — plus the video of the same walk (from the
export, or recorded with the normal camera app and passed with --video).

Output (data/raw/<run>/): video.mp4, imu.csv, timestamps.csv, meta.yaml

Time synchronisation
--------------------
* Per-frame video timestamps come from the container's presentation times
  (handles variable frame rate).
* The video start time on the IMU clock is found automatically by
  cross-correlating the image motion (median optical-flow speed) with the gyro
  angular speed (do a few sharp phone twists at the start of each recording),
  or given explicitly with --offset-s.  The pipeline later refines the offset
  to the millisecond level (src/calibration/cam_imu_calibration.py).

    python -m src.acquisition.normalize_sensor_logger --in ~/Downloads/2025-12-05_10-00-00.zip \
        --video ~/Downloads/VID_20251205.mp4 --out data/raw/run_01
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


def _read_xyz(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    tcol = cols.get("time") or cols.get("timestamp") or cols.get("time_ns") or list(df.columns)[0]
    out = pd.DataFrame({"time_ns": df[tcol].astype("int64")})
    for a in "xyz":
        out[a] = df[cols[a]].astype(float)
    return out.sort_values("time_ns").drop_duplicates("time_ns").reset_index(drop=True)


def _find(folder: Path, *names: str) -> Path | None:
    for n in names:
        hits = [p for p in folder.rglob("*.csv") if p.name.lower() == n.lower()]
        if hits:
            return hits[0]
    return None


def load_sensor_logger(folder: Path) -> tuple[pd.DataFrame, dict]:
    gyro_p = _find(folder, "Gyroscope.csv", "GyroscopeUncalibrated.csv")
    if gyro_p is None:
        raise FileNotFoundError(f"No Gyroscope.csv in {folder}")
    gyro = _read_xyz(gyro_p)
    info = {"gyro_file": gyro_p.name}
    total = _find(folder, "TotalAcceleration.csv")
    accel = _find(folder, "Accelerometer.csv", "AccelerometerUncalibrated.csv")
    grav = _find(folder, "Gravity.csv")
    if total is not None:
        acc = _read_xyz(total)
        info["accel_file"] = total.name
    elif accel is not None:
        acc = _read_xyz(accel)
        info["accel_file"] = accel.name
        norm = float(np.median(np.linalg.norm(acc[["x", "y", "z"]].to_numpy(), axis=1)))
        if norm < 3.0 and grav is not None:  # linear acceleration: add gravity back
            g = _read_xyz(grav)
            for a in "xyz":
                acc[a] = acc[a] + np.interp(acc.time_ns, g.time_ns, g[a])
            info["accel_file"] += " + Gravity.csv"
    else:
        raise FileNotFoundError(f"No accelerometer CSV in {folder}")
    norm = float(np.median(np.linalg.norm(acc[["x", "y", "z"]].to_numpy(), axis=1)))
    if 0.5 < norm < 1.5:  # units of g
        acc[["x", "y", "z"]] *= 9.80665
        info["accel_units"] = "g -> m/s^2"
    info["accel_median_norm"] = round(float(np.median(np.linalg.norm(acc[["x", "y", "z"]].to_numpy(), axis=1))), 3)
    # resample accelerometer onto gyro timestamps
    t = gyro.time_ns.to_numpy()
    t = t[(t >= acc.time_ns.iloc[0]) & (t <= acc.time_ns.iloc[-1])]
    g = gyro.set_index("time_ns").loc[t]
    imu = pd.DataFrame({"time_ns": t})
    for a in "xyz":
        imu[f"a{a}"] = np.interp(t, acc.time_ns, acc[a])
    for a in "xyz":
        imu[f"g{a}"] = g[a].to_numpy()
    dt = np.diff(t) / 1e9
    info["imu_rate_hz"] = round(float(1.0 / np.median(dt)), 1) if len(dt) else None
    return imu, info


def video_frame_times(video: Path) -> tuple[np.ndarray, float]:
    """Presentation time (s, from the first frame) of every frame, and the nominal fps."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ts = []
    while cap.grab():
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    ts = np.array(ts)
    if len(ts) < 2 or not np.all(np.diff(ts) > 0):
        ts = np.arange(len(ts)) / fps
    return ts - ts[0], fps


def image_motion_signal(video: Path, frame_t: np.ndarray, width: int = 320) -> np.ndarray:
    """Median optical-flow speed (px/s at `width`) per frame — dominated by rotation."""
    cap = cv2.VideoCapture(str(video))
    prev, out, i = None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (width, int(g.shape[0] * width / g.shape[1])), interpolation=cv2.INTER_AREA)
        if prev is None:
            out.append(0.0)
        else:
            flow = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 2, 5, 1.1, 0)
            dt = max(frame_t[i] - frame_t[i - 1], 1e-3) if i < len(frame_t) else 1 / 30
            out.append(float(np.median(np.linalg.norm(flow, axis=2))) / dt)
        prev = g
        i += 1
    cap.release()
    return np.array(out[: len(frame_t)])


def estimate_video_offset(frame_t: np.ndarray, motion: np.ndarray, imu: pd.DataFrame, max_lag_s: float = 30.0,
                          rate: float = 50.0) -> tuple[float, float]:
    """Offset (s) such that video_time + offset = seconds since IMU start. Returns (offset, correlation)."""
    t_imu = (imu.time_ns.to_numpy() - imu.time_ns.iloc[0]) / 1e9
    w = np.linalg.norm(imu[["gx", "gy", "gz"]].to_numpy(), axis=1)
    grid_imu = np.arange(0, t_imu[-1], 1 / rate)
    gi = np.interp(grid_imu, t_imu, w)
    grid_vid = np.arange(0, frame_t[-1], 1 / rate)
    vi = np.interp(grid_vid, frame_t[: len(motion)], motion)

    def z(x):
        return (x - x.mean()) / (x.std() + 1e-9)

    gi, vi = z(gi), z(vi)
    min_overlap = max(rate * 3, 0.5 * min(len(gi), len(vi)))
    best, best_c = 0.0, -np.inf
    for lag in np.arange(-max_lag_s, max_lag_s, 1 / rate):
        s = int(round(lag * rate))
        a0, b0 = max(0, s), max(0, -s)
        n = min(len(gi) - a0, len(vi) - b0)
        if n < min_overlap:
            continue
        c = float(np.corrcoef(gi[a0:a0 + n], vi[b0:b0 + n])[0, 1])  # Pearson r over the overlap
        if c > best_c:
            best, best_c = float(lag), c
    return best, best_c


def normalize(src: Path, out: Path, video: Path | None = None, offset_s: float | None = None,
              notes: str = "", cam_imu: str = "landscape_left") -> dict:
    src = Path(src)
    tmp = None
    if src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="sensorlogger_"))
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        folder = tmp
    else:
        folder = src
    try:
        imu, info = load_sensor_logger(folder)
        if video is None:
            vids = [p for p in folder.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".m4v")]
            if not vids:
                raise FileNotFoundError("No video in the export: pass --video")
            video = max(vids, key=lambda p: p.stat().st_size)
        out.mkdir(parents=True, exist_ok=True)
        frame_t, fps = video_frame_times(video)
        if offset_s is None:
            motion = image_motion_signal(video, frame_t)
            offset_s, corr = estimate_video_offset(frame_t, motion, imu)
            info["offset_method"] = f"auto (flow/gyro cross-correlation, r={corr:.2f})"
        else:
            info["offset_method"] = "manual"
        t0 = int(imu.time_ns.iloc[0])
        frame_ns = (t0 + (frame_t + offset_s) * 1e9).astype(np.int64)
        dst_video = out / "video.mp4"
        if video.resolve() != dst_video.resolve():
            shutil.copyfile(video, dst_video)
        pd.DataFrame({"frame_idx": np.arange(len(frame_ns)), "time_ns": frame_ns}).to_csv(out / "timestamps.csv", index=False)
        imu.to_csv(out / "imu.csv", index=False)
        cap = cv2.VideoCapture(str(dst_video))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        meta = {"source": "phone (Sensor Logger import)", "notes": notes, "cam_imu": cam_imu,
                "video_source": video.name, "video_size": [w, h], "fps": round(float(fps), 2),
                "n_frames": int(len(frame_ns)), "video_offset_s": round(float(offset_s), 3), **info}
        meta_path = out / "meta.yaml"
        if meta_path.exists():  # keep user-written fields (path type, lighting, ...)
            old = yaml.safe_load(meta_path.read_text()) or {}
            meta = {**old, **meta}
        meta_path.write_text(yaml.safe_dump(meta, sort_keys=False))
        return meta
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", type=Path, required=True, help="Sensor Logger export folder or .zip")
    ap.add_argument("--video", type=Path, default=None, help="video file (if not inside the export)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--offset-s", type=float, default=None,
                    help="video start relative to IMU start in seconds (default: automatic)")
    ap.add_argument("--cam-imu", default="landscape_left", choices=["portrait", "landscape_left", "landscape_right"])
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    meta = normalize(args.src, args.out, args.video, args.offset_s, args.notes, args.cam_imu)
    print(yaml.safe_dump(meta, sort_keys=False))
    print(f"Run written to {args.out}.  Next:  python -m src.acquisition.dataset --inspect {args.out}")


if __name__ == "__main__":
    main()
