"""CAS — Visual–Inertial SLAM with ArUco anchors: desktop/web interface.

    streamlit run app/streamlit_app.py

Pages
  1. Capture     — live camera (webcam / phone stream URL) with ArUco overlay, start/stop recording;
                   import a phone recording (Sensor Logger export + video); generate a synthetic run
  2. Dataset     — camera / IMU status, sync check, IMU plots, surveyed markers
  3. Calibration — chessboard camera calibration, printable marker sheet
  4. Process     — run the SLAM pipeline with chosen options (progress bar)
  5. Results     — trajectory + marker map, replay with detected markers, metrics & diagnostics
  6. Experiments — the full experiment table
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.acquisition.dataset import load_run  # noqa: E402
from src.calibration.cam_imu_calibration import stationary_mask  # noqa: E402
from src.mapping.landmark_map import LandmarkMap, marker_gt_poses  # noqa: E402
from src.pipeline import METHOD_LABELS, PipelineConfig, process_run  # noqa: E402
from src.visualization.plot_trajectory import COLORS  # noqa: E402

RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
CALIB = ROOT / "data" / "calibration"

st.set_page_config(page_title="CAS VI-SLAM", page_icon="🧭", layout="wide")


# --------------------------------------------------------------------------- helpers
def list_runs() -> list[str]:
    return sorted(p.name for p in RAW.iterdir() if p.is_dir() and (p / "video.mp4").exists()) if RAW.exists() else []


def list_results() -> list[str]:
    return sorted(p.name for p in RESULTS.iterdir() if (p / "summary.json").exists()) if RESULTS.exists() else []


@st.cache_data(show_spinner=False)
def _load_summary(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text())


def load_summary(name: str) -> dict | None:
    p = RESULTS / name / "summary.json"
    return _load_summary(str(p), p.stat().st_mtime) if p.exists() else None


@st.cache_data(show_spinner=False)
def _load_traj(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def load_traj(name: str, method: str) -> pd.DataFrame | None:
    p = RESULTS / name / f"trajectory_{method}.csv"
    return _load_traj(str(p), p.stat().st_mtime) if p.exists() else None


def fmt(v, nd=3):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def default_intrinsics(run_dir: Path) -> Path | None:
    for p in [run_dir / "intrinsics.yaml", CALIB / "intrinsics.yaml"]:
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------- sidebar
st.sidebar.title("🧭 CAS VI-SLAM")
st.sidebar.caption("IE415 · Visual–Inertial SLAM with ArUco anchors · Group 21")
page = st.sidebar.radio("Page", ["Capture", "Dataset", "Calibration", "Process", "Results", "Experiments"])
runs = list_runs()
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Datasets:** {len(runs)}  \n**Processed:** {len(list_results())}")
intr_ok = (CALIB / "intrinsics.yaml").exists()
st.sidebar.markdown(f"**Phone calibration:** {'✅' if intr_ok else '⚠️ missing'}")


# =========================================================================== Capture
if page == "Capture":
    st.header("1 · Capture")
    tab_live, tab_import, tab_sim = st.tabs(["Live camera", "Import phone recording", "Synthetic run"])

    with tab_live:
        st.write("Live preview with ArUco detection. Source = webcam index (e.g. `0`) or a phone stream URL "
                 "(e.g. IP Webcam: `http://<phone-ip>:8080/video`). Recording saves `video.mp4` + per-frame "
                 "`timestamps.csv` into `data/raw/<name>/`; record the IMU on the phone with Sensor Logger and "
                 "merge it with *Import phone recording*.")
        c1, c2, c3 = st.columns([2, 2, 1])
        src = c1.text_input("Camera source", "0")
        name = c2.text_input("Run name", time.strftime("live_%Y%m%d_%H%M%S"))
        msize = c3.number_input("Marker size [mm]", 20.0, 500.0, 150.0)
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("▶ Start camera"):
            st.session_state.live = True
        if b2.button("■ Stop camera"):
            st.session_state.live = False
            st.session_state.recording = False
        if b3.button("⏺ Start recording"):
            st.session_state.recording = True
            st.session_state.rec_name = name
        if b4.button("⏹ Stop recording"):
            st.session_state.recording = False
        status = st.empty()
        view = st.empty()
        if st.session_state.get("live"):
            from src.calibration.camera_calibration import Intrinsics
            from src.detection.aruco_detector import ArucoDetector

            cap_src = int(src) if src.strip().isdigit() else src.strip()
            cap = cv2.VideoCapture(cap_src)
            if not cap.isOpened():
                st.error(f"Cannot open camera source {src!r}")
                st.session_state.live = False
            else:
                ok, frame = cap.read()
                h, w = frame.shape[:2]
                ip = CALIB / "intrinsics.yaml"
                if ip.exists() and Intrinsics.load(ip).image_width == w:
                    intr = Intrinsics.load(ip)
                else:  # rough pinhole guess just for the preview
                    f = 0.9 * w
                    intr = Intrinsics(w, h, [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], [0] * 5, -1)
                det = ArucoDetector(intr, msize / 1000)
                writer, ts_rows, t_start = None, [], time.time()
                n, fps_t = 0, time.time()
                try:
                    while st.session_state.get("live"):
                        ok, frame = cap.read()
                        if not ok:
                            break
                        t_ns = time.time_ns()
                        dets = det.detect_frame(frame)
                        if st.session_state.get("recording"):
                            if writer is None:
                                out = RAW / st.session_state.rec_name
                                out.mkdir(parents=True, exist_ok=True)
                                writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                            writer.write(frame)
                            ts_rows.append((len(ts_rows), t_ns))
                        vis = det.annotate(frame, dets)
                        n += 1
                        fps = n / max(time.time() - fps_t, 1e-6)
                        rec = f"⏺ REC {len(ts_rows)} frames" if st.session_state.get("recording") else "not recording"
                        status.markdown(f"**{fps:.1f} fps** · markers: `{[d.marker_id for d in dets]}` · {rec}")
                        view.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), width="stretch")
                finally:
                    cap.release()
                    if writer is not None:
                        writer.release()
                        out = RAW / st.session_state.rec_name
                        pd.DataFrame(ts_rows, columns=["frame_idx", "time_ns"]).to_csv(out / "timestamps.csv", index=False)
                        (out / "meta.yaml").write_text(yaml.safe_dump({"source": "live capture", "camera": src}))

    with tab_import:
        st.write("Merge a **Sensor Logger** export (folder or .zip with `Gyroscope.csv`, `TotalAcceleration.csv`) "
                 "and the walk video into a run. Video↔IMU offset is found automatically (do 2–3 sharp twists of "
                 "the phone at the start).")
        exp = st.text_input("Sensor Logger export (folder or .zip path)")
        vid = st.text_input("Video file (leave empty if inside the export, or if the run already has one)")
        rn = st.text_input("Run name", "run_01")
        c1, c2, c3 = st.columns(3)
        off = c1.text_input("Video offset [s] (empty = auto)", "")
        cam = c2.selectbox("Phone orientation", ["landscape_left", "landscape_right", "portrait"])
        notes = c3.text_input("Notes (path type, lighting...)", "")
        if st.button("Import"):
            from src.acquisition.normalize_sensor_logger import normalize

            existing = RAW / rn / "video.mp4"
            vpath = Path(vid).expanduser() if vid else (existing if existing.exists() else None)
            with st.spinner("Importing and synchronising ..."):
                try:
                    meta = normalize(Path(exp).expanduser(), RAW / rn, vpath, float(off) if off else None, notes, cam)
                    st.success(f"Imported into data/raw/{rn}")
                    st.json(meta)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Import failed: {e}")
        st.info("Remember: put `marker_gt.yaml` (surveyed marker positions) into the run folder — "
                "see docs/ANDROID_RECORDING.md §7.")

    with tab_sim:
        from src.acquisition.synthetic import SCENARIOS, generate

        st.write("Render a run in a virtual 7×5×3 m room with 7 wall markers, a phone-grade IMU and exact "
                 "ground truth — used to validate every stage against the truth.")
        sc = st.selectbox("Scenario", list(SCENARIOS), format_func=lambda k: f"{k} — {SCENARIOS[k]['description']}")
        if st.button("Generate"):
            with st.spinner("Rendering ..."):
                generate(sc, RAW / f"sim_{sc}")
            st.success(f"Wrote data/raw/sim_{sc}")


# =========================================================================== Dataset
elif page == "Dataset":
    st.header("2 · Dataset & sensor status")
    if not runs:
        st.warning("No datasets in data/raw/ yet.")
        st.stop()
    run_name = st.selectbox("Run", runs)
    run_dir = RAW / run_name
    try:
        run = load_run(run_dir)
    except Exception as e:  # noqa: BLE001
        st.error(f"Cannot load run: {e}")
        st.stop()
    ft = run.frame_timestamps_ns
    it = run.imu.time_ns.to_numpy()
    dur_v = (ft[-1] - ft[0]) / 1e9
    dur_i = (it[-1] - it[0]) / 1e9
    overlap = max(0.0, (min(ft[-1], it[-1]) - max(ft[0], it[0])) / 1e9)
    mono = bool(np.all(np.diff(ft) > 0) and np.all(np.diff(it) >= 0))
    c = st.columns(5)
    c[0].metric("Video", f"{run.width}×{run.height}", f"{run.fps:.1f} fps")
    c[1].metric("Frames", len(ft), f"{dur_v:.1f} s")
    c[2].metric("IMU rate", f"{len(it) / max(dur_i, 1e-6):.0f} Hz", f"{dur_i:.1f} s")
    c[3].metric("Cam/IMU overlap", f"{100 * overlap / max(dur_v, 1e-6):.0f}%")
    c[4].metric("Timestamps monotonic", "yes" if mono else "NO")
    intr = default_intrinsics(run_dir)
    st.markdown(f"**Intrinsics:** `{intr.relative_to(ROOT) if intr else 'MISSING — calibrate first'}` · "
                f"**Surveyed markers:** {len((run.marker_gt or {}).get('markers', {}))} · "
                f"**Ground-truth trajectory:** {'yes' if (run_dir / 'gt_camera.csv').exists() else 'no'}")
    if run.meta:
        with st.expander("meta.yaml"):
            st.json(run.meta)

    t_imu = (it - ft[0]) / 1e9
    acc = run.imu[["ax", "ay", "az"]].to_numpy(float)
    gyr = run.imu[["gx", "gy", "gz"]].to_numpy(float)
    still = stationary_mask(t_imu, acc, gyr)
    st.subheader("IMU")
    step = max(1, len(t_imu) // 3000)
    st.caption("Accelerometer [m/s²]")
    st.line_chart(pd.DataFrame(acc[::step], index=np.round(t_imu[::step], 2), columns=["ax", "ay", "az"]), height=200)
    st.caption("Gyroscope [rad/s]")
    st.line_chart(pd.DataFrame(gyr[::step], index=np.round(t_imu[::step], 2), columns=["gx", "gy", "gz"]), height=200)
    gn = float(np.median(np.linalg.norm(acc, axis=1)))
    st.markdown(f"Median |a| = **{gn:.2f} m/s²** (should be ≈ 9.81 with gravity) · stationary at start: "
                f"**{'yes' if still[:50].all() else 'no'}** · stationary fraction {100 * still.mean():.0f}%")

    st.subheader("Video frames")
    cap = cv2.VideoCapture(str(run.video_path))
    n = len(ft)
    idx = st.slider("Frame", 0, max(n - 1, 0), 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if ok:
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=f"frame {idx}  t={(ft[idx] - ft[0]) / 1e9:.2f}s", width=720)
    if run.marker_gt:
        st.subheader("Surveyed markers (marker_gt.yaml)")
        st.dataframe(pd.DataFrame(run.marker_gt["markers"]).T)


# =========================================================================== Calibration
elif page == "Calibration":
    st.header("3 · Calibration")
    st.subheader("Camera intrinsics (chessboard)")
    st.write("Film a 9×6-inner-corner chessboard (25 mm squares) from ~20 viewpoints with the **same resolution** "
             "as the walk videos.")
    c1, c2, c3, c4 = st.columns(4)
    vid = c1.text_input("Chessboard video path", "")
    pattern = c2.text_input("Inner corners", "9x6")
    sq = c3.number_input("Square [mm]", 5.0, 100.0, 25.0)
    every = c4.number_input("Use every Nth frame", 1, 120, 15)
    if st.button("Calibrate"):
        from scripts.calibrate_camera import extract_frames  # type: ignore
        from src.calibration.camera_calibration import calibrate_from_images

        with st.spinner("Extracting frames and calibrating ..."):
            try:
                fdir = CALIB / "frames"
                for old in fdir.glob("*.png"):
                    old.unlink()
                extract_frames(Path(vid).expanduser(), fdir, int(every))
                pat = tuple(int(x) for x in pattern.lower().split("x"))
                intr = calibrate_from_images(sorted(fdir.glob("*.png")), pat, sq)
                intr.save(CALIB / "intrinsics.yaml")
                st.success(f"RMS reprojection error {intr.rms_reprojection_error:.3f} px → data/calibration/intrinsics.yaml")
            except Exception as e:  # noqa: BLE001
                st.error(str(e))
    if (CALIB / "intrinsics.yaml").exists():
        st.code((CALIB / "intrinsics.yaml").read_text(), language="yaml")
    st.subheader("Camera–IMU calibration")
    st.write("Estimated automatically on every processed run (time offset by matching gyro and VO rotation "
             "angles, rotation R_BC by Kabsch alignment of rotation vectors). See *Results → Diagnostics*.")
    st.subheader("Printable markers")
    cnt = st.number_input("Number of markers", 1, 50, 10)
    if st.button("Generate marker PDF"):
        import subprocess

        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_aruco_markers.py"), "--count", str(int(cnt)),
                            "--out", str(ROOT / "data" / "markers.pdf")], capture_output=True, text=True)
        st.code(r.stdout + r.stderr)


# =========================================================================== Process
elif page == "Process":
    st.header("4 · Process a run")
    if not runs:
        st.warning("No datasets yet.")
        st.stop()
    run_name = st.selectbox("Run", runs)
    run_dir = RAW / run_name
    c1, c2, c3 = st.columns(3)
    anchors = c1.selectbox("World frame / anchors", ["first", "all", "none"],
                           help="first: lowest-ID surveyed marker anchors the world, others are estimated (SLAM). "
                                "all: every surveyed marker is fixed. none: first seen marker = origin.")
    maps = ["(none)"] + [f"results/{r}/landmark_map.yaml" for r in list_results() if (RESULTS / r / "landmark_map.yaml").exists()]
    map_path = c2.selectbox("Relocalize against saved map", maps)
    cam = c3.selectbox("Camera–IMU rotation", ["auto", "landscape_left", "landscape_right", "portrait"])
    c4, c5, c6 = st.columns(3)
    stride = c4.number_input("Frame stride", 1, 5, 1)
    toff = c5.text_input("Time offset [s]", "auto")
    msz = c6.number_input("Marker size [mm] (0 = from marker_gt/meta)", 0.0, 500.0, 0.0)
    methods = st.multiselect("Estimators", list(METHOD_LABELS), default=list(METHOD_LABELS),
                             format_func=lambda m: METHOD_LABELS[m])
    out_name = st.text_input("Output folder name", run_name + ("_reloc" if map_path != "(none)" else ""))
    if default_intrinsics(run_dir) is None:
        st.error("No intrinsics for this run (data/calibration/intrinsics.yaml). Calibrate first.")
    try:
        toff_val = "auto" if toff.strip().lower() == "auto" else float(toff)
    except ValueError:
        st.error("Time offset must be 'auto' or a number of seconds.")
        toff_val = None
    if st.button("🚀 Run pipeline", type="primary", disabled=toff_val is None):
        bar = st.progress(0.0, text="starting")
        log = st.empty()

        def progress(stage: str, frac: float) -> None:
            bar.progress(float(np.clip(frac, 0, 1)), text=stage)

        cfg = PipelineConfig(marker_size_m=msz / 1000 if msz else None, anchors=anchors,
                             map_path=str(ROOT / map_path) if map_path != "(none)" else None, cam_imu=cam,
                             time_offset=toff_val, frame_stride=int(stride),
                             methods=tuple(methods))
        t0 = time.time()
        try:
            s = process_run(run_dir, RESULTS / out_name, None, cfg, progress)
            bar.progress(1.0, text=f"done in {time.time() - t0:.1f} s")
            st.success(f"Results in results/{out_name}/ — open the Results page.")
            st.session_state.result = out_name
        except Exception as e:  # noqa: BLE001
            st.exception(e)


# =========================================================================== Results
elif page == "Results":
    st.header("5 · Results")
    res = list_results()
    if not res:
        st.warning("Nothing processed yet.")
        st.stop()
    default = res.index(st.session_state.result) if st.session_state.get("result") in res else 0
    name = st.selectbox("Processed run", res, index=default)
    s = load_summary(name)
    rdir = RESULTS / name
    det = s["detection"]
    best = s.get("best_method")
    bm = s["methods"].get(best, {})
    c = st.columns(6)
    c[0].metric("Frames", s["frames_processed"], f"{s['duration_s']:.1f} s")
    c[1].metric("Marker detection", f"{det['detection_rate_pct']:.0f}%", f"{det['unique_ids']} IDs")
    c[2].metric("Landmarks mapped", bm.get("n_landmarks", "–"))
    c[3].metric("ATE (best)", fmt(bm.get("ate_rmse_m")) + " m" if bm.get("ate_rmse_m") is not None else "no GT")
    c[4].metric("Start→end gap", fmt(bm.get("start_end_gap_m")) + " m")
    c[5].metric("Front-end speed", f"{s['frontend']['fps']:.0f} fps")

    t1, t2, t3, t4 = st.tabs(["Trajectory & map", "Replay", "Metrics", "Diagnostics"])
    with t1:
        cA, cB = st.columns([3, 2])
        if (rdir / "trajectory_comparison.png").exists():
            cA.image(str(rdir / "trajectory_comparison.png"), width="stretch")
        if (rdir / "trajectory_3d.png").exists():
            cB.image(str(rdir / "trajectory_3d.png"), width="stretch")
        for img in ["error_vs_time.png", "ekf_uncertainty.png"]:
            if (rdir / img).exists():
                st.image(str(rdir / img), width="stretch")
        if (rdir / "landmark_map.yaml").exists():
            lm = LandmarkMap.load(rdir / "landmark_map.yaml")
            st.download_button("Download landmark map (for relocalization)", (rdir / "landmark_map.yaml").read_text(),
                               file_name=f"{name}_landmark_map.yaml")
            st.dataframe(pd.DataFrame({mid: {"x": l.T_world_marker[0, 3], "y": l.T_world_marker[1, 3],
                                             "z": l.T_world_marker[2, 3], "anchored": mid in lm.anchors}
                                       for mid, l in sorted(lm.landmarks.items())}).T.round(3))

    with t2:
        frames = sorted((rdir / "frames").glob("frame_*.jpg"))
        trajs = {m: load_traj(name, m) for m in s["methods"]}
        if not frames:
            st.info("No saved frames.")
        else:
            show = st.multiselect("Show", list(trajs), default=[m for m in ("vio", "ekf_slam", "pose_graph") if m in trajs],
                                  format_func=lambda m: METHOD_LABELS.get(m, m))
            k = st.slider("Replay position", 0, len(frames) - 1, len(frames) - 1)
            fidx = int(frames[k].stem.split("_")[1])
            cA, cB = st.columns([1, 1])
            cA.image(str(frames[k]), width="stretch")
            fig, ax = plt.subplots(figsize=(6, 5))
            gt_m = {}
            run_dir = RAW / s["run"]
            if (run_dir / "marker_gt.yaml").exists():
                gt_m = marker_gt_poses(yaml.safe_load((run_dir / "marker_gt.yaml").read_text()))
            if (run_dir / "gt_camera.csv").exists():
                g = pd.read_csv(run_dir / "gt_camera.csv")
                ax.plot(g.tx, g.ty, "--", color="#222", lw=1, label="Ground truth")
            for m in show:
                d = trajs[m]
                d = d[d.frame_idx <= fidx]
                ax.plot(d.tx, d.ty, color=COLORS.get(m), lw=1.6, label=METHOD_LABELS.get(m, m))
                last = d.dropna().tail(1)
                if len(last):
                    from scipy.spatial.transform import Rotation as Rr

                    Rm = Rr.from_quat(last[["qx", "qy", "qz", "qw"]].to_numpy()).as_matrix()[0]
                    z = Rm[:, 2]
                    ax.arrow(float(last.tx.iloc[0]), float(last.ty.iloc[0]), 0.5 * z[0], 0.5 * z[1], head_width=0.12,
                             color=COLORS.get(m), length_includes_head=True)
            if (rdir / "landmark_map.yaml").exists():
                for mid, l in LandmarkMap.load(rdir / "landmark_map.yaml").landmarks.items():
                    p = l.T_world_marker[:3, 3]
                    ax.scatter(p[0], p[1], marker="s", s=60, c="#e07b00", zorder=5)
                    ax.annotate(f"M{mid}", (p[0], p[1]), xytext=(4, 4), textcoords="offset points", fontsize=8)
            for mid, T in gt_m.items():
                ax.scatter(T[0, 3], T[1, 3], marker="s", s=60, facecolors="none", edgecolors="#555", zorder=4)
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, ls=":", alpha=0.5)
            ax.legend(fontsize=7, loc="best")
            ax.set_title(f"frame {fidx}")
            cB.pyplot(fig)
            plt.close(fig)

    with t3:
        rows = []
        for mname, m in s["methods"].items():
            mm = m.get("marker_map") or {}
            rows.append({"method": m["label"], "ATE RMSE [m]": m.get("ate_rmse_m"),
                         "ATE no-marker [m]": m.get("ate_rmse_no_marker_m"), "endpoint [m]": m.get("endpoint_err_m"),
                         "drift [% path]": m.get("drift_pct_of_path"), "rot RMSE [°]": m.get("rot_rmse_deg"),
                         "marker map RMSE [m]": mm.get("pos_rmse_m"), "start→end gap [m]": m.get("start_end_gap_m"),
                         "coverage [%]": m.get("coverage_pct"), "runtime [s]": m.get("runtime_s")})
        st.dataframe(pd.DataFrame(rows).set_index("method").round(3), width="stretch")
        if not s.get("has_ground_truth"):
            st.caption("No ground-truth trajectory for this run: use the marker-map error (vs surveyed markers), "
                       "the start→end gap on a closed loop, and loop-closure residuals.")
        slam = s["methods"].get("ekf_slam", {})
        if slam.get("loop_events"):
            st.subheader("Loop closures (re-observed markers)")
            st.dataframe(pd.DataFrame(slam["loop_events"]).round(3))
        mm = (s["methods"].get(best) or {}).get("marker_map") or {}
        if mm.get("per_marker"):
            st.subheader("Marker map vs surveyed positions")
            st.dataframe(pd.DataFrame(mm["per_marker"]).T.round(3))

    with t4:
        st.subheader("Detection")
        st.bar_chart(pd.Series({f"M{k}": v for k, v in det["detections_per_id"].items()}, name="frames"))
        st.write(f"Mean ArUco reprojection error {fmt(det['mean_reproj_px'])} px · longest gap without markers "
                 f"{det['longest_gap_frames']} frames")
        st.subheader("Calibration used")
        st.json(s["calibration"])
        st.subheader("Front-end")
        st.json(s["frontend"])
        st.subheader("Estimator internals")
        for mname, m in s["methods"].items():
            with st.expander(m["label"]):
                st.json({k: v for k, v in m.items() if k not in ("label",)})


# =========================================================================== Experiments
elif page == "Experiments":
    st.header("6 · Experiments")
    tab_real, tab_sim = st.tabs(["Real phone runs (vs. room survey)", "Synthetic suite (exact ground truth)"])
    with tab_real:
        st.write("`python scripts/evaluate_real.py` scores E1–E5 against the tape survey in `data/marker_gt_room.yaml`.")
        ev = RESULTS / "real_eval"
        if (ev / "real_eval.md").exists():
            for img in ("rmse_by_experiment.png", "error_vs_time.png", "e3_map_vs_survey.png"):
                if (ev / img).exists():
                    st.image(str(ev / img), width="stretch")
            st.markdown((ev / "real_eval.md").read_text())
        else:
            st.info("No real-data evaluation yet.")
        if st.button("Re-run real-data evaluation"):
            import subprocess

            with st.spinner("Evaluating ..."):
                r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_real.py")], capture_output=True,
                                   text=True, cwd=ROOT)
            st.code(r.stderr[-2000:] or "done")
            st.rerun()
    with tab_sim:
        st.write("Run `python scripts/run_experiments.py` (adds real runs with `--real data/raw/<run>`).")
        p = RESULTS / "experiments.md"
        if p.exists():
            st.markdown(p.read_text())
        else:
            st.info("No experiment table yet.")
    if tab_sim and st.button("Run synthetic experiment suite now"):
        import subprocess

        with st.spinner("Running (≈1–2 min) ..."):
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiments.py")], capture_output=True,
                               text=True, cwd=ROOT)
        st.code(r.stdout[-3000:] + r.stderr[-2000:])
        st.rerun()
