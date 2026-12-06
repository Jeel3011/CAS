"""End-to-end processing of one recorded run.

Stages
  1. front-end   — one pass over the video: ArUco detection + VO keyframes (cached)
  2. calibration — camera–IMU time offset and rotation (from gyro vs VO rotations)
  3. estimators  — aruco_only | vio | ekf_slam | pose_graph
  4. evaluation  — metrics vs ground truth / surveyed markers, plots, summary.json

Used by scripts/run_pipeline.py and the Streamlit app.
"""
from __future__ import annotations

import json
import pickle
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation

from src.acquisition.dataset import Run, load_run
from src.calibration.cam_imu_calibration import calibrate_cam_imu, initial_still_segment, stationary_mask
from src.calibration.camera_calibration import Intrinsics
from src.detection.aruco_detector import ArucoDetector
from src.estimation.aruco_only_estimator import ArucoOnlyEstimator
from src.estimation.ekf_slam import EKFConfig, EKFSlam
from src.estimation.pose_graph import optimize
from src.estimation.visual_odometry import VisualOdometry
from src.evaluation.metrics import detection_stats, marker_map_errors, per_frame_error, trajectory_metrics
from src.mapping.landmark_map import Landmark, LandmarkMap, marker_gt_poses
from src.utils.transforms import CAM_IMU_PRESETS, interpolate_poses, invert_T, make_T

ProgressCb = Callable[[str, float], None]
METHODS = ("aruco_only", "vio", "ekf_slam", "pose_graph")
METHOD_LABELS = {
    "aruco_only": "ArUco-only (baseline)",
    "vio": "VIO only (no marker corrections)",
    "ekf_slam": "EKF-SLAM (VIO + ArUco)",
    "pose_graph": "Pose graph (loop closure)",
}


@dataclass
class PipelineConfig:
    marker_size_m: float | None = None    # None -> marker_gt.yaml / meta.yaml / 0.15
    dictionary: str = "DICT_4X4_50"
    anchors: str = "first"                # surveyed markers used as anchors: first | all | none
    map_path: str | None = None           # relocalization: saved landmark_map.yaml used as anchors
    cam_imu: str = "auto"                 # auto | portrait | landscape_left | landscape_right
    time_offset: str | float = "auto"     # auto | seconds (imu_time = cam_time + offset)
    frame_stride: int = 1
    marker_ids: tuple | None = None       # accepted marker IDs; None -> IDs in marker_gt.yaml (else all)
    methods: tuple = METHODS
    save_frames_every: int = 5
    use_cache: bool = True
    ekf: EKFConfig = field(default_factory=EKFConfig)


@dataclass
class FrontendResult:
    frame_idx: np.ndarray                 # original video frame index of each processed frame
    frame_t: np.ndarray                   # seconds since run start (camera clock)
    detections: list                      # list[list[MarkerDetection]]
    vo_kfs: dict                          # processed index -> VOKeyframe
    n_tracks: np.ndarray
    proc_time_s: float
    width: int
    height: int


# --------------------------------------------------------------------------- inputs
def find_intrinsics(run_dir: Path, explicit: Path | None = None) -> Path:
    for p in [explicit, run_dir / "intrinsics.yaml", Path("data/calibration/intrinsics.yaml")]:
        if p is not None and Path(p).exists():
            return Path(p)
    raise FileNotFoundError("No intrinsics: pass --intrinsics or run scripts/calibrate_camera.py first")


def load_gt_camera(run_dir: Path) -> pd.DataFrame | None:
    p = run_dir / "gt_camera.csv"
    return pd.read_csv(p) if p.exists() else None


def gt_poses(df: pd.DataFrame) -> np.ndarray:
    T = np.tile(np.eye(4), (len(df), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(df[["qx", "qy", "qz", "qw"]].to_numpy()).as_matrix()
    T[:, :3, 3] = df[["tx", "ty", "tz"]].to_numpy()
    return T


# --------------------------------------------------------------------------- stage 1
def run_frontend(run: Run, intr: Intrinsics, marker_size: float, cfg: PipelineConfig, out_dir: Path,
                 progress: ProgressCb | None = None) -> FrontendResult:
    cache = out_dir / "frontend.pkl"
    key = {"video_mtime": run.video_path.stat().st_mtime, "stride": cfg.frame_stride, "marker": marker_size,
           "K": intr.K, "dict": cfg.dictionary}
    if cfg.use_cache and cache.exists():
        with open(cache, "rb") as f:
            blob = pickle.load(f)
        if blob.get("key") == key:
            return blob["fe"]

    detector = ArucoDetector(intr, marker_length_m=marker_size, dict_name=cfg.dictionary)
    K, dist = intr.K_array(), intr.dist_array()
    vo = VisualOdometry(K, dist, run.width)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.jpg"):
        old.unlink()
    t0 = run.frame_timestamps_ns[0]
    n_total = len(run.frame_timestamps_ns)
    idxs, ts, dets_all, kfs, tracks = [], [], [], {}, []
    tic = time.perf_counter()
    for vid_idx, frame in run.frames():
        if vid_idx >= n_total:
            break
        if vid_idx % cfg.frame_stride:
            continue
        i = len(idxs)
        dets = detector.detect_frame(frame, i)
        kf = vo.process(i, frame)
        if kf is not None:
            kfs[i] = kf
        idxs.append(vid_idx)
        ts.append((run.frame_timestamps_ns[vid_idx] - t0) / 1e9)
        dets_all.append(dets)
        tracks.append(vo.last_track_count)
        if cfg.save_frames_every and i % cfg.save_frames_every == 0:
            vis = detector.annotate(frame, dets) if dets else frame.copy()
            scale = 640.0 / vis.shape[1]
            vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            txt = f"frame {vid_idx}  t={ts[-1]:.2f}s  markers={[d.marker_id for d in dets]}  tracks={vo.last_track_count}"
            cv2.putText(vis, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(frames_dir / f"frame_{vid_idx:06d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if progress and i % 10 == 0:
            progress("front-end: detection + VO", min(1.0, vid_idx / max(n_total, 1)))
    fe = FrontendResult(np.array(idxs), np.array(ts), dets_all, kfs, np.array(tracks),
                        time.perf_counter() - tic, run.width, run.height)
    with open(cache, "wb") as f:
        pickle.dump({"key": key, "fe": fe}, f)
    return fe


# --------------------------------------------------------------------------- stage 3
@dataclass
class EstimatorOutput:
    name: str
    T_wc: np.ndarray                       # (N,4,4), NaN where no estimate
    runtime_s: float
    landmarks: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


def _nan_poses(n):
    return np.full((n, 4, 4), np.nan)


def run_aruco_only(fe: FrontendResult, anchors: dict[int, np.ndarray]) -> EstimatorOutput:
    tic = time.perf_counter()
    lm = LandmarkMap()
    for k, T in anchors.items():
        lm.set_anchor(k, T)
    est = ArucoOnlyEstimator(lm)
    T = _nan_poses(len(fe.frame_t))
    src = []
    for i, dets in enumerate(fe.detections):
        e = est.step(i, dets)
        if e.T_world_cam is not None:
            T[i] = e.T_world_cam
        src.append(e.source)
    lms = {k: v.T_world_marker.copy() for k, v in lm.landmarks.items()}
    return EstimatorOutput("aruco_only", T, time.perf_counter() - tic, lms,
                           {"hold_frames": int(sum(s == "hold" for s in src)), "anchors": sorted(lm.anchors)})


def run_ekf(fe: FrontendResult, imu_t, acc, gyr, K, dist, T_bc, marker_size, anchors, ekf_cfg: EKFConfig,
            time_offset: float, name: str, progress: ProgressCb | None = None) -> EstimatorOutput:
    tic = time.perf_counter()
    ekf = EKFSlam(K, dist, T_bc, marker_size, ekf_cfg, anchors)
    still = stationary_mask(imu_t, acc, gyr)
    seg = initial_still_segment(imu_t, still)
    gyro_bias = gyr[seg].mean(axis=0) if seg is not None else None
    t_f = fe.frame_t + time_offset
    N = len(t_f)
    T_wc = _nan_poses(N)
    T_prior = _nan_poses(N)
    T_post = _nan_poses(N)
    sig = np.full((N, 3), np.nan)
    vsig = np.full(N, np.nan)
    used = np.zeros(N, bool)
    zupt = np.zeros(N, bool)
    j = 0
    init_t = None
    buf_t: list[float] = []
    buf_p: list[np.ndarray] = []
    for k in range(N):
        tk = t_f[k]
        if not ekf.initialized:
            if fe.detections[k]:
                jj = int(np.clip(np.searchsorted(imu_t, tk), 0, len(imu_t) - 1))
                stationary = bool(still[jj])
                v_init = None
                # Gravity direction for roll/pitch. A hand-held phone is rarely 'stationary' by the
                # ZUPT test, but the mean specific force over ~1 s is still dominated by gravity and
                # is far more accurate than the tilt of a single marker PnP (a few degrees of tilt
                # error leaks ~0.5 m/s² of gravity into the velocity).
                hw = 0.25 if stationary else 0.5
                w = (imu_t > tk - hw) & (imu_t < tk + hw)
                f_mean = acc[w].mean(axis=0) if w.any() else None
                if not stationary and ekf.anchors:
                    # Started while moving: wait ~0.4 s of marker fixes and fit the initial velocity.
                    T_ref = ekf.reference_camera_pose(fe.detections[k])
                    if T_ref is None:
                        buf_t, buf_p = [], []
                        continue
                    buf_t.append(tk); buf_p.append(T_ref[:3, 3])
                    if buf_t[-1] - buf_t[0] < 0.4 or len(buf_t) < 6:
                        continue
                    A = np.c_[np.array(buf_t) - tk, np.ones(len(buf_t))]
                    v_init = np.linalg.lstsq(A, np.array(buf_p), rcond=None)[0][0]
                if ekf.initialize(tk, fe.detections[k], k, f_mean, stationary, gyro_bias, v_init):
                    j = int(np.searchsorted(imu_t, tk, side="right"))
                    init_t = tk
                    T_wc[k] = ekf.T_wc()
                    T_prior[k] = T_post[k] = ekf.T_wb()
                    sig[k] = ekf.position_sigma()
            continue
        while j < len(imu_t) and imu_t[j] <= tk:
            ekf.propagate(acc[j], gyr[j], imu_t[j] - ekf.t)
            j += 1
        if tk > ekf.t and j > 0:
            ekf.propagate(acc[min(j, len(acc) - 1)], gyr[min(j, len(gyr) - 1)], tk - ekf.t)
        kf = fe.vo_kfs.get(k)
        if kf is not None:
            ekf.update_vo(kf)
        if k > 0 and np.isfinite(t_f[k - 1]):
            ekf.update_speed_prior(float(t_f[k] - t_f[k - 1]))
        ekf.update_speed_limit()
        T_prior[k] = ekf.T_wb()
        used[k] = ekf.update_markers(fe.detections[k]) > 0
        jj = min(max(j - 1, 0), len(still) - 1)
        if still[jj]:
            zupt[k] = ekf.update_zupt()
        T_post[k] = ekf.T_wb()
        T_wc[k] = ekf.T_wc()
        sig[k] = ekf.position_sigma()
        vsig[k] = float(np.sqrt(max(np.trace(ekf.P[3:6, 3:6]), 0.0) / 3.0))
        if progress and k % 50 == 0:
            progress(f"{name}", k / N)
    out = EstimatorOutput(name, T_wc, time.perf_counter() - tic, ekf.landmark_map(), {
        "init_time_s": init_t, "stats": ekf.stats, "anchors": sorted(ekf.anchors),
        "loop_events": [asdict(e) for e in ekf.loop_events], "reloc_events_s": ekf.reloc_events,
        "gyro_bias_init": None if gyro_bias is None else gyro_bias.tolist(),
        "final_acc_bias": ekf.ba.tolist(), "final_gyro_bias": ekf.bg.tolist(),
    })
    out.extra["_pos_sigma"] = sig
    out.extra["_T_prior"] = T_prior
    out.extra["_T_post"] = T_post
    out.extra["_vel_sigma"] = vsig
    out.extra["_marker_used"] = used
    out.extra["_anchor_T"] = {k: v.copy() for k, v in ekf.anchors.items()}
    return out


def run_pose_graph(fe: FrontendResult, slam: EstimatorOutput, K, dist, T_bc, marker_size, stride: int = 3,
                   pixel_sigma: float = 2.0) -> EstimatorOutput | None:
    tic = time.perf_counter()
    prior, post = slam.extra["_T_prior"], slam.extra["_T_post"]
    valid = np.where(np.all(np.isfinite(post[:, :3, 3]), axis=1))[0]
    if len(valid) < 4:
        return None
    first, last = valid[0], valid[-1]
    nodes = list(range(first, last + 1, stride))
    if nodes[-1] != last:
        nodes.append(last)
    # odometry: chain of per-frame motions predicted *before* marker corrections
    step = [np.eye(4)] * len(post)
    for k in range(first, last):
        step[k] = invert_T(post[k]) @ prior[k + 1]
    vsig = np.nan_to_num(slam.extra["_vel_sigma"], nan=0.5)
    odo, odo_sig = [], []
    for a, b in zip(nodes[:-1], nodes[1:]):
        Z = np.eye(4)
        for k in range(a, b):
            Z = Z @ step[k]
        odo.append(Z)
        odo_sig.append(float(vsig[a:b + 1].max() * (fe.frame_t[b] - fe.frame_t[a])))
    anchors = slam.extra["_anchor_T"]
    res = optimize(np.array(nodes), post[nodes], np.array(odo), fe.detections, anchors, slam.landmarks,
                   K, dist, T_bc, marker_size, pixel_sigma=pixel_sigma, odo_sigma_t=np.array(odo_sig))
    T_wc_nodes = res.T_wb_nodes @ T_bc
    T = _nan_poses(len(fe.frame_t))
    rng = np.arange(first, last + 1)
    T[rng] = interpolate_poses(fe.frame_t[rng], fe.frame_t[nodes], T_wc_nodes)
    return EstimatorOutput("pose_graph", T, time.perf_counter() - tic, res.landmarks, {
        "nodes": len(nodes), "marker_factors": res.n_marker_factors, "cost_before": res.cost_before,
        "cost_after": res.cost_after, "marker_rms_px_before": res.marker_rms_px_before,
        "marker_rms_px_after": res.marker_rms_px_after, "nfev": res.nfev})


# --------------------------------------------------------------------------- driver
def process_run(run_dir: Path, out_dir: Path | None = None, intrinsics_path: Path | None = None,
                cfg: PipelineConfig | None = None, progress: ProgressCb | None = None) -> dict:
    cfg = cfg or PipelineConfig()
    run_dir = Path(run_dir)
    out_dir = Path(out_dir or Path("results") / run_dir.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda s, f: None)

    run = load_run(run_dir)
    intr_path = find_intrinsics(run_dir, intrinsics_path)
    intr = Intrinsics.load(intr_path)
    if (intr.image_width, intr.image_height) != (run.width, run.height):
        hint = (" — the video is rotated relative to the calibration (portrait vs landscape)"
                if (intr.image_width, intr.image_height) == (run.height, run.width) else "")
        raise ValueError(f"Intrinsics {intr_path} are for {intr.image_width}x{intr.image_height} but the video is "
                         f"{run.width}x{run.height}{hint}. Calibrate at the walk-video resolution.")
    K, dist = intr.K_array(), intr.dist_array()
    meta = run.meta or {}
    marker_size = cfg.marker_size_m or (run.marker_gt or {}).get("marker_size_m") or meta.get("marker_size_m") or 0.15

    gt_markers = marker_gt_poses(run.marker_gt) if run.marker_gt else {}
    if cfg.map_path:
        loaded = LandmarkMap.load(Path(cfg.map_path))
        anchors = {k: v.T_world_marker for k, v in loaded.landmarks.items()}
        anchor_mode = f"map:{cfg.map_path}"
    elif gt_markers and cfg.anchors == "all":
        anchors, anchor_mode = dict(gt_markers), "all surveyed"
    elif gt_markers and cfg.anchors == "first":
        first = min(gt_markers)
        anchors, anchor_mode = {first: gt_markers[first]}, f"surveyed marker {first}"
    else:
        anchors, anchor_mode = {}, "bootstrap (first seen marker = world origin)"

    # ---- stage 1
    say("front-end: detection + VO", 0.0)
    fe = run_frontend(run, intr, marker_size, cfg, out_dir, progress)
    # Reject IDs that are not part of the installed marker set: posters and printed text
    # occasionally decode as a valid 4x4 ID (seen: 17, 37), and a phantom landmark drags the map.
    allowed = set(cfg.marker_ids) if cfg.marker_ids else (set(gt_markers) or None)
    if allowed is not None:
        fe.detections = [[d for d in ds if d.marker_id in allowed] for ds in fe.detections]
    t0 = run.frame_timestamps_ns[0]
    imu_t = (run.imu.time_ns.to_numpy() - t0) / 1e9
    acc = run.imu[["ax", "ay", "az"]].to_numpy(float)
    gyr = run.imu[["gx", "gy", "gz"]].to_numpy(float)

    # ---- stage 2
    say("camera–IMU calibration", 0.0)
    still = stationary_mask(imu_t, acc, gyr)
    seg = initial_still_segment(imu_t, still)
    bg0 = gyr[seg].mean(axis=0) if seg is not None else None
    kfs = [fe.vo_kfs[k] for k in sorted(fe.vo_kfs)]
    cal = calibrate_cam_imu(kfs, fe.frame_t, imu_t, gyr, bg0)
    preset = meta.get("cam_imu", "landscape_left")
    if cfg.cam_imu != "auto":
        R_bc, rsrc = CAM_IMU_PRESETS[cfg.cam_imu], f"preset {cfg.cam_imu}"
    elif cal is not None and cal.reliable:
        R_bc, rsrc = cal.R_bc_snapped, "estimated (gyro vs VO, snapped to axes)"
    else:
        R_bc, rsrc = CAM_IMU_PRESETS[preset], f"preset {preset} (auto-calibration unreliable)"
    if cfg.time_offset == "auto":
        td = cal.time_offset_s if (cal is not None and cal.reliable) else 0.0
    else:
        td = float(cfg.time_offset)
    T_bc = make_T(R_bc, np.zeros(3))
    calib_info = {
        "intrinsics_file": str(intr_path), "camera_rms_px": intr.rms_reprojection_error,
        "R_bc_used": R_bc.tolist(), "R_bc_source": rsrc, "time_offset_s": td,
        "auto": None if cal is None else {
            "time_offset_s": cal.time_offset_s, "R_bc_est": np.round(cal.R_bc_est, 4).tolist(),
            "snap_angle_deg": cal.snap_angle_deg, "residual_deg": cal.residual_deg,
            "n_pairs": cal.n_pairs, "reliable": cal.reliable},
        "initial_still_s": None if seg is None else float(imu_t[seg.stop - 1] - imu_t[0]),
        "gyro_bias_still": None if bg0 is None else bg0.tolist(),
    }

    # ---- stage 3
    outputs: dict[str, EstimatorOutput] = {}
    if "aruco_only" in cfg.methods:
        say("ArUco-only baseline", 0.0)
        outputs["aruco_only"] = run_aruco_only(fe, anchors)
    if "vio" in cfg.methods:
        vcfg = EKFConfig(**{**asdict(cfg.ekf), "use_markers": False, "map_new_markers": False})
        outputs["vio"] = run_ekf(fe, imu_t, acc, gyr, K, dist, T_bc, marker_size, anchors, vcfg, td, "vio", progress)
    if "ekf_slam" in cfg.methods or "pose_graph" in cfg.methods:
        outputs["ekf_slam"] = run_ekf(fe, imu_t, acc, gyr, K, dist, T_bc, marker_size, anchors, cfg.ekf, td,
                                      "ekf_slam", progress)
    if "pose_graph" in cfg.methods:
        say("pose-graph optimisation", 0.0)
        pg = run_pose_graph(fe, outputs["ekf_slam"], K, dist, T_bc, marker_size, pixel_sigma=cfg.ekf.pixel_sigma)
        if pg is not None:
            outputs["pose_graph"] = pg

    # ---- stage 4
    say("evaluation", 0.0)
    summary = evaluate_and_save(run, fe, outputs, gt_markers, anchors, out_dir, calib_info,
                                dict(anchor_mode=anchor_mode, marker_size_m=marker_size, config=_cfg_dict(cfg)))
    say("done", 1.0)
    return summary


def _cfg_dict(cfg: PipelineConfig) -> dict:
    d = asdict(cfg)
    d["methods"] = list(cfg.methods)
    return d


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def evaluate_and_save(run: Run, fe: FrontendResult, outputs: dict, gt_markers: dict, anchors: dict, out_dir: Path,
                      calib_info: dict, info: dict) -> dict:
    from src.visualization.plot_trajectory import save_all_plots

    gt_df = load_gt_camera(run.run_dir)
    T_gt = gt_poses(gt_df.iloc[fe.frame_idx]) if gt_df is not None else None
    marker_vis = np.array([bool(d) for d in fe.detections])
    duration = float(fe.frame_t[-1] - fe.frame_t[0]) if len(fe.frame_t) > 1 else 0.0
    summary = {
        "run": run.run_dir.name, "meta": run.meta, "has_ground_truth": T_gt is not None,
        "frames_processed": int(len(fe.frame_t)), "duration_s": duration,
        "frontend": {"time_s": fe.proc_time_s, "fps": len(fe.frame_t) / max(fe.proc_time_s, 1e-9),
                     "vo_keyframes": len(fe.vo_kfs), "vo_ok": int(sum(k.ok for k in fe.vo_kfs.values())),
                     "mean_tracks": float(np.mean(fe.n_tracks)) if len(fe.n_tracks) else 0.0},
        "detection": detection_stats(fe.detections),
        "calibration": calib_info, **info, "methods": {},
    }
    anchor_ids = set(anchors)
    for name, out in outputs.items():
        m: dict = {"label": METHOD_LABELS.get(name, name), "runtime_s": out.runtime_s,
                   "fps": len(fe.frame_t) / max(out.runtime_s, 1e-9)}
        valid = np.all(np.isfinite(out.T_wc[:, :3, 3]), axis=1)
        m["coverage_pct"] = float(100 * valid.mean())
        if T_gt is not None:
            m.update(trajectory_metrics(out.T_wc, T_gt, marker_vis))
            first_valid = int(np.argmax(valid)) if valid.any() else None
            if first_valid is not None:
                m["first_pose_time_s"] = float(fe.frame_t[first_valid] - fe.frame_t[0])
                m["first_pose_err_m"] = float(np.linalg.norm(out.T_wc[first_valid, :3, 3] - T_gt[first_valid, :3, 3]))
        if gt_markers and name != "vio":
            m["marker_map"] = marker_map_errors(out.landmarks, gt_markers, exclude=anchor_ids)
        m["n_landmarks"] = len(out.landmarks)
        m.update({k: v for k, v in out.extra.items() if not k.startswith("_")})
        # trajectory without ground truth: closed-loop endpoint gap
        if valid.sum() > 1:
            pv = out.T_wc[valid, :3, 3]
            m["start_end_gap_m"] = float(np.linalg.norm(pv[-1] - pv[0]))
        summary["methods"][name] = m
        _save_trajectory(out_dir / f"trajectory_{name}.csv", fe, out.T_wc)
        if name in ("ekf_slam", "pose_graph"):
            lm = LandmarkMap()
            for k, T in out.landmarks.items():
                lm.landmarks[int(k)] = Landmark(int(k), np.asarray(T), 1)
            for k in anchor_ids:
                if k in lm.landmarks:
                    lm.anchors[k] = lm.landmarks[k].T_world_marker
            lm.save(out_dir / f"landmark_map_{name}.yaml")
    best = "pose_graph" if "pose_graph" in outputs else ("ekf_slam" if "ekf_slam" in outputs else None)
    if best:
        src = out_dir / f"landmark_map_{best}.yaml"
        (out_dir / "landmark_map.yaml").write_text(src.read_text())
    summary["best_method"] = best

    np.save(out_dir / "frame_t.npy", fe.frame_t)
    if "ekf_slam" in outputs:
        np.save(out_dir / "ekf_pos_sigma.npy", outputs["ekf_slam"].extra["_pos_sigma"])
    save_all_plots(out_dir, fe, outputs, T_gt, gt_markers, summary)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(_jsonable(summary), f, indent=2)
    return _jsonable(summary)


def _save_trajectory(path: Path, fe: FrontendResult, T: np.ndarray) -> None:
    valid = np.all(np.isfinite(T[:, :3, 3]), axis=1)
    q = np.full((len(T), 4), np.nan)
    if valid.any():
        q[valid] = Rotation.from_matrix(T[valid, :3, :3]).as_quat()
    pd.DataFrame({"frame_idx": fe.frame_idx, "t_s": fe.frame_t, "tx": T[:, 0, 3], "ty": T[:, 1, 3], "tz": T[:, 2, 3],
                  "qx": q[:, 0], "qy": q[:, 1], "qz": q[:, 2], "qw": q[:, 3],
                  "n_markers": [len(d) for d in fe.detections]}).to_csv(path, index=False)
