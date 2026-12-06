# CAS — Visual–Inertial SLAM with Fiducial Landmark Anchors

**IE415: Control of Autonomous Systems — Semester Project (Group 21)**

An Android phone records camera video and IMU data (accelerometer + gyroscope) while a person walks through a room with ArUco markers on the walls. The laptop then estimates the phone's trajectory, builds a map of the markers, and evaluates how accurate both are.

## Team
- 202301047 — Jeel Thummar
- 202301257 — Kanu Bhadarka
- 202301176 — Meet Barasara

## Architecture: phone–laptop hybrid

```
Android phone (sensing)            Laptop (processing)  — src/pipeline.py
-----------------------            ------------------------------------------------------------
camera video (30 fps)   ──┐        1. front-end   ArUco detection + pose (IPPE) │ KLT visual odometry
IMU 100 Hz (Sensor      ──┼─────►  2. calibration camera–IMU time offset + rotation (gyro vs VO)
  Logger app)             │        3. estimators  ArUco-only │ VIO-only │ EKF-SLAM │ pose graph
timestamps              ──┘        4. evaluation  ATE, drift, marker-map error, loop closures, plots
                                   UI: Streamlit app (capture · dataset · calibration · process · results)
```

### What the estimator does
- **Error-state EKF** ([src/estimation/ekf_slam.py](src/estimation/ekf_slam.py)). It runs in a 15-D error state `[δp δv δθ δb_a δb_g]`, plus a stochastic clone of the last keyframe pose and one SE(3) state per mapped marker.
  - **IMU propagation:** strapdown integration of gyro and accelerometer.
  - **VO update:** gives the unit translation direction between keyframes. It is solved with the filter's gyro rotation, which avoids the planar-scene (bas-relief) ambiguity of the 5-point method.
  - **ArUco update:** tightly coupled reprojection of the 4 marker corners (8-D, pixel noise).
  - **Markers as landmarks:** unseen markers are initialised as `^W T_M = ^W T_C · ^C T_M` (Jacobian-propagated covariance) and refined on every later sighting.
  - **Loop closure:** re-observing a marker after a gap is a loop closure.
  - **ZUPT and relocalization:** a zero-velocity update applies when the phone is stationary. The filter relocalizes from a marker if it disagrees with the map for several frames.
- **Pose-graph smoother** ([src/estimation/pose_graph.py](src/estimation/pose_graph.py)) uses SciPy sparse least squares over all keyframe poses and marker poses.
  - Odometry factors come from the filter's pre-marker predictions, weighted by the filter's velocity uncertainty.
  - Marker factors are corner reprojections with a Huber loss, plus gravity (roll/pitch) priors.
  - It corrects *past* poses at loop closures, which a filter cannot.
- **Camera–IMU calibration** ([src/calibration/cam_imu_calibration.py](src/calibration/cam_imu_calibration.py)) runs on every recording. The time offset comes from matching gyro and VO rotation angles. The rotation R_BC comes from a Kabsch fit of rotation vectors, snapped to the nearest axis permutation.
- **Baselines:** ArUco-only (pose only when a mapped marker is visible) and VIO-only (markers used only to initialise).

### Implemented vs. reused
| Component | Status |
|---|---|
| ArUco detection, PnP (IPPE), KLT, Shi–Tomasi, 5-point essential matrix, chessboard calibration | OpenCV (reused) |
| Sparse nonlinear least squares solver | SciPy (reused) |
| ES-EKF SLAM, known-rotation translation-direction VO, landmark initialisation, gating, relocalization | implemented |
| Pose-graph formulation (factors, weighting, robust loss, gauge) | implemented |
| Camera–IMU time-offset + rotation calibration, video↔IMU coarse sync | implemented |
| Synthetic room/IMU/ground-truth generator, metrics, experiment runner, UI | implemented |

## Setup
```bash
pip install -r requirements.txt
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'aruco'))"   # must print True
python -m pytest tests/ -q
```

## Quickstart (synthetic data, no phone needed)
```bash
python -m src.acquisition.synthetic --scenario loop      # renders data/raw/sim_loop (video, IMU, ground truth)
python scripts/run_pipeline.py --run data/raw/sim_loop
python scripts/run_experiments.py                        # all handout experiments -> results/experiments.md
streamlit run app/streamlit_app.py                       # the interface
```

## Real recording workflow
1. **Markers:** `markers/ArUco_markers_ID0-6_15cm.pdf` (IDs 0–6, DICT_4X4_50). Print at 100% and **measure** the black square, then stick the markers on the walls. Our printout measured 144 mm. Measure the marker centres into a `marker_gt.yaml`: ours is [data/marker_gt_room.yaml](data/marker_gt_room.yaml), and the convention is in [docs/ANDROID_RECORDING.md](docs/ANDROID_RECORDING.md).
2. **Calibrate the camera** at the same resolution as the walk videos. For an A4 board of 9×6 *squares*, use OpenCV `8x5` inner corners and the **measured** square size:
   `python scripts/calibrate_camera.py --video chess.mp4 --pattern 8x5 --square-mm 28 --out data/calibration/intrinsics.yaml`
3. **Record:** use Sensor Logger (IMU) and the stock camera app (1080p30 landscape, stabilisation off). Start Sensor Logger first, stand still for 2–3 s, then walk about 1.5 m from the walls.
4. **Import:** `python -m src.acquisition.normalize_sensor_logger --in export.zip --video VID.mp4 --out data/raw/run_01 --offset-s <s>`
   - The offset is about (video file-name time − Sensor Logger start time) + 1 s.
   - Check it with the VO-vs-gyro scan; automatic correlation can lock onto a wrong peak.
   - Then copy `marker_gt.yaml` into the run folder. Detections are then filtered to its IDs; you can also give `--ids 0-6`.
5. **Process:** `python scripts/run_pipeline.py --run data/raw/run_01`, or use the app.
6. **Repeat run (relocalization):** `python scripts/run_pipeline.py --run data/raw/run_02 --map results/run_01/landmark_map.yaml`

Live marker preview and recording from a webcam or phone stream: `python scripts/live_capture.py --source 0`.

## Final results and deliverables
- **Real-data evaluation** against the tape survey: `python scripts/evaluate_real.py` writes `results/real_eval/` (tables, figures). A copy is in [docs/real_eval.md](docs/real_eval.md).
  - Markers cut VIO-only error 3–10× (E1: 2.25 m → 0.37 m).
  - After 19 s without markers, the pose graph re-acquires the map with 0.16 m error, against 8.5 m for the EKF and 19 m for VIO.
  - The repeat run relocalizes at frame 0 and agrees with the stored map to 7.6 cm.
- **Synthetic suite** (exact ground truth): `python scripts/run_experiments.py` writes `results/experiments.md`. Closed-loop ATE: VIO 0.24 m, EKF 0.11 m, pose graph 0.057 m.
- **Technical report:** [docs/final_report.md](docs/final_report.md). `python scripts/build_report.py` renders it to `docs/final_report.pdf`; this needs Chrome and network access for KaTeX.
- **System design document:** [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md). §11 is the as-built design and §12 covers the real room, recordings and results.
- **Dataset:** [docs/DATASET.md](docs/DATASET.md).
- **Demo and demo-video script:** [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md).

## Project structure
```
src/acquisition/    dataset loader, Sensor Logger importer, synthetic generator
src/calibration/    chessboard intrinsics, camera–IMU time offset + rotation
src/detection/      ArUco detection + per-marker pose
src/estimation/     visual_odometry, ekf_slam, pose_graph, aruco_only_estimator
src/mapping/        landmark map (save/load for relocalization), surveyed-marker poses
src/evaluation/     metrics (ATE, drift, marker map error, detection stats)
src/visualization/  trajectory / map / error / uncertainty plots
src/pipeline.py     end-to-end orchestration
app/                Streamlit interface
scripts/            run_pipeline, run_experiments, evaluate_real, build_report, calibrate_camera, generate_aruco_markers, live_capture
docs/               system design, final report (+ figures), real-data evaluation, dataset, recording guide, demo guide
```

## Milestones
| M | Outcome | Status |
|---|---|---|
| M1 | Architecture + system diagram | Done |
| M2 | Acquisition, sync, calibration | Done: real phone calibration RMS 0.75 px; sync verified on every run |
| M3 | ArUco detection + pose | Done |
| M4 | VO / VIO trajectory | Done (ES-EKF VIO) |
| M5 | Landmark map + visualization | Done (EKF-SLAM, app) |
| M6 | Drift correction, loop closure, relocalization, baselines | Done (pose graph, map reuse) |
| M7 | Experiments + report + demo | Done: E1–E5 recorded and evaluated against the survey; report, slides and demo guide |
