# Demo guide: final presentation and demo video

All data is recorded and evaluated: E1–E5 in `data/raw/`, results in `results/`, and the survey-based evaluation in `results/real_eval/`. The software passes `python -m pytest tests/ -q` (15 tests).

**Before the demo (5 min).**
- `streamlit run app/streamlit_app.py` and open each page once, so it is cached.
- Keep a printed marker and the laptop webcam ready.
- Open the slides and `docs/final_report.pdf`.

## Demo video (≈3–4 min, record the screen with QuickTime and a voice-over)
| Time | Show | Say |
|---|---|---|
| 0:00 | The room: phone pans across markers 0–6 (clip from `recording/E2:E3`) | “Seven ArUco markers, surveyed with a tape. The phone records video and IMU.” |
| 0:20 | Phone: Sensor Logger recording plus the stock camera | “Two apps: IMU at 79 Hz, video at 1080p30. We synchronise them on the laptop.” |
| 0:40 | App › **Capture** › Live camera, holding a printed marker | “Live detection: marker ID, pose axes and distance.” |
| 1:00 | App › **Dataset** › `E3_loop`: sensor status and IMU plot | “The dataset page checks IMU rate, overlap and the stationary start.” |
| 1:20 | App › **Calibration** | “Camera calibration: 0.75 px RMS. Camera–IMU time offset and rotation.” |
| 1:40 | App › **Process** › `E3_loop`, Run (progress bar) | “All four estimators on the same recording.” |
| 2:10 | App › **Results** › Trajectory & map, then **Replay** | “VIO drifts. EKF-SLAM and the pose graph stay on the surveyed markers. Replay: markers on the left, the path growing on the right.” |
| 2:50 | **Results** › Diagnostics (loop closure, uncertainty plot) | “Uncertainty grows without markers and collapses when marker 0 is seen again.” |
| 3:10 | **Experiments** › Real phone runs | “Against the survey: markers cut VIO error 3–10×. After 19 s without markers, the pose graph is back within 16 cm.” |
| 3:30 | `results/E4_reloc_gt/trajectory_comparison.png` | “Repeat run: relocalized in the stored map at frame 0.” |

## Live demo script (≈ 8 min, after the slides)
1. **Live acquisition (1 min).** `python scripts/live_capture.py --source 0`, or the app's Capture tab. Hold a printed marker up to the camera: the ID, pose axes and distance appear. With `--map results/E3_loop_gt/landmark_map.yaml` it prints the camera position in the room map: that is relocalization, live.
2. **App walkthrough (`streamlit run app/streamlit_app.py`, 5 min).**
   - *Dataset:* `E3_loop` sensor status, IMU plots, frames.
   - *Process:* run `E3_loop` (about 1 min) with the progress bar.
   - *Results › Trajectory & map:* the four methods against the surveyed markers. *Replay* scrubs through the walk. *Metrics / Diagnostics* show the loop-closure event, calibration and the uncertainty plot.
   - *Experiments › Real phone runs:* the survey-based tables and figures. *Synthetic suite:* exact ground truth.
3. **Limitations (1 min):** see below.

### Commands used for the results
```bash
python scripts/run_pipeline.py --run data/raw/E1_L2 --out results/E1_L2_gt
python scripts/run_pipeline.py --run data/raw/E3_loop --out results/E3_loop_gt
python scripts/run_pipeline.py --run data/raw/E4_repeat --map results/E3_loop_gt/landmark_map.yaml --out results/E4_reloc_gt
python scripts/run_pipeline.py --run data/raw/E5_hard --out results/E5_hard
python scripts/evaluate_real.py && python scripts/run_experiments.py && python scripts/build_report.py
```

## Questions to expect — short answers
- **Why do markers help if VIO already works?** VIO drift is unbounded: position σ grows without markers (`ekf_uncertainty.png`). A marker measures the pose directly, which makes position and yaw observable, so σ collapses when one is seen. Re-seeing an old marker is a loop closure.
- **Filter vs smoother?** The EKF fixes only the *current* state at a loop closure. The pose graph re-optimises all past poses, so the whole loop is straightened (synthetic loop ATE 0.11 → 0.057 m; real E3 at re-acquisition after 19 s without markers: EKF 8.5 m vs pose graph 0.16 m).
- **How is metric scale observed?** Monocular VO only gives the direction of motion. Scale comes from the accelerometer (VIO) and from the known marker size.
- **Why not the 5-point essential matrix for VO?** On wall-dominated views, sideways translation and yaw rotation are nearly indistinguishable (bas-relief ambiguity). We measured a 7° median and 85° worst-case direction error; with the gyro rotation fixed, the 2-point solution has a 0.1° median error.
- **Time sync?** It runs at two levels: a coarse cross-correlation of image motion with gyro speed, then fine matching of keyframe rotation angles (≈ 10 ms on synthetic data).
- **Camera–IMU extrinsic?** The rotation is estimated from data (Kabsch on rotation vectors) and snapped to the phone's axis permutation. The lever arm (~5 cm) is neglected, which adds a small error during fast rotations.
- **What did you implement vs reuse?** See the README table: OpenCV for detection, PnP and KLT; SciPy for the solver. The estimator, the measurement models, the pose-graph design, calibration, sync, evaluation and the UI are ours.

## Known limitations (say them before they're asked)
- The VO is loosely coupled (2-view direction constraints), so velocity drifts in long marker-free stretches. Multi-view (MSCKF-style) constraints would fix that.
- With a single anchor the loop correction is spread along the whole loop. More surveyed markers bound the error (synthetic A1: 0.017 m).
- The far wall (M5/M6) lands about 1 m too deep: no two markers are visible together in the corner turn. The ground truth is a tape survey (±5–10 cm), and M3/M4 are excluded after a reading error.
- The EKF is over-confident in long marker-free stretches and relocalizes; the pose graph handles the loop.
- Motion blur corrupts marker corners. In E5 the filter is no better than VIO, and the robust pose graph recovers most of the gap.
- Wall markers are assumed vertical. Rolling shutter is not modelled.

- **Why is the real error much larger than in simulation?** Real data has a consumer IMU, rolling shutter, motion blur, two-app synchronisation and a tape-measured ground truth. The ordering of the methods is the same on both.
- **How do you get ground truth without motion capture?** From the tape-surveyed marker poses (handout §9). At every frame where a surveyed check marker is close and sharp, ^W T_C = ^W T_M (^C T_M)^-1 is the reference. We excluded M3/M4 because single-frame marker spacing exposed a tape-reading error.
