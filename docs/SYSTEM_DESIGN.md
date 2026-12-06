# System Design Document — Visual–Inertial SLAM with ArUco Anchors

**Course:** IE415 — Control of Autonomous Systems
**Team:** Jeel Thummar (202301047), Kanu Bhadarka (202301257), Meet Barasara (202301176)
**Architecture:** Phone–Laptop Hybrid (Architecture C)
**Framework:** Python 3.10+ · OpenCV (ArUco, KLT, PnP, calibration) · NumPy/SciPy (ES-EKF, sparse least-squares pose graph) · Streamlit UI

> Sections 1–4 give the formulation. §5 covers calibration and synchronisation as performed on the real phone. §6–7 give the original plan; **§11 describes the system as built and supersedes them**. §12 documents the real room, the recordings and the results.

---

## 1. Problem Recap

A person carrying an Android phone walks through an indoor room containing 6–10 printed ArUco markers at fixed known positions. The system must estimate the phone's trajectory and visualize it together with the marker map.

The markers play four roles in our design:
1. **Landmarks** during map build (poses estimated jointly with the trajectory).
2. **Anchors** when at least one marker's world pose is pre-surveyed.
3. **Loop-closure identifiers** (marker IDs are unique, so re-detection gives a hard constraint).
4. **Relocalization references** for the "repeat run" experiment.

## 2. Coordinate Frames

| Frame | Symbol | Definition |
|---|---|---|
| World | `W` | Fixed room frame, Z up (gravity = −Z). With a survey: the room frame of `marker_gt.yaml`, fixed by the lowest-ID marker. Without: origin at the first marker seen, X along its outward normal. |
| Body / IMU | `B` | Phone's IMU frame (as defined by the Android Sensor API). |
| Camera | `C` | Phone rear camera; Z-forward, X-right, Y-down (OpenCV convention). |
| Marker `i` | `M_i` | ArUco marker frame (OpenCV ≥ 4.6): origin at the marker center, X-right, **Y-up**, Z out of the marker face (toward the viewer). For a wall marker facing heading ψ: `R_WM = [(-sinψ, cosψ, 0), (0,0,1), (cosψ, sinψ, 0)]` (columns). |

Rigid transformations are denoted `^A T_B` ∈ SE(3), mapping points in B to A. Known/estimated transforms:
- `^C T_B` — camera-IMU extrinsic (estimated once via Kalibr-style procedure or assumed from the phone spec).
- `^W T_{B_k}` — body pose at time `k` (**state to estimate**).
- `^C T_{M_i}` — ArUco pose from `cv2.aruco.estimatePoseSingleMarkers`.
- `^W T_{M_i}` — marker-in-world pose (known for anchors, estimated otherwise).

## 3. State Representation

We use the standard VIO state per keyframe:

```
x_k = [ p_k , v_k , q_k , b_a,k , b_ω,k ]^T ∈ R^{16}
```
- `p_k` ∈ R³ — body position in world
- `v_k` ∈ R³ — body velocity in world
- `q_k` ∈ H  — body-to-world orientation (unit quaternion)
- `b_a,k` ∈ R³ — accelerometer bias
- `b_ω,k` ∈ R³ — gyroscope bias

Landmark states: each ArUco marker `i` carries `L_i = (p_i^W, q_i^W)` ∈ SE(3), initialized on first observation using `^W T_{M_i} = ^W T_{C_k} · ^C T_{M_i}`.

## 4. Data Flow

```
┌────────────┐    ┌────────────┐
│  Camera    │    │    IMU     │  (Android phone)
│  30 fps    │    │   100 Hz   │
└─────┬──────┘    └─────┬──────┘
      │ MP4             │ CSV
      │ timestamps.csv  │
      └──────┬──────────┘
             ▼
      ┌──────────────┐
      │ Dataset      │  (laptop)
      │ loader + sync│
      └──────┬───────┘
             │
   ┌─────────┼──────────┬──────────────┐
   ▼         ▼          ▼              ▼
┌──────┐ ┌───────┐ ┌──────────┐  ┌───────────┐
│ VO / │ │ IMU   │ │  ArUco   │  │ Camera    │
│feat. │ │ prop. │ │ detect + │  │ intrinsics│
│track │ │       │ │  pose    │  │  (yaml)   │
└──┬───┘ └───┬───┘ └────┬─────┘  └─────┬─────┘
   │         │          │              │
   └─────────┴────┬─────┴──────────────┘
                  ▼
         ┌─────────────────┐
         │  VIO / Graph    │
         │  Estimator      │
         │  (filter or     │
         │   smoother)     │
         └────────┬────────┘
                  │
         ┌────────┴─────────┐
         ▼                  ▼
┌─────────────────┐  ┌──────────────┐
│ Trajectory +    │  │   Metrics    │
│ Landmark Map    │  │ (ATE, drift) │
│ Visualization   │  │              │
└─────────────────┘  └──────────────┘
```

## 5. Calibration

### 5.1 Camera Intrinsics (done on the real phone)
* **Target:** an A4 chessboard of 9×6 squares, which gives **8×5 inner corners** to OpenCV. The printer scaled it to 93%, so the measured square size is **28 mm**.
* **Capture:** three 1080p30 landscape videos from the stock camera app, with stabilisation off and the same settings as the walks. One video covers the whole image, corners included.
* **Solve:** `scripts/calibrate_camera.py --pattern 8x5 --square-mm 28`.
  - Corners are found on half-size frames (standard detector, then the SB detector as fallback) and refined with `cornerSubPix` at full resolution.
  - The blurriest 15% of frames and the worst 8% of views are dropped.
* **Result** (`data/calibration/intrinsics.yaml`): 245 views, **RMS 0.75 px**, f = (1791, 1802) px, c = (946, 552) px, plus a 5-coefficient radial/tangential model.
* **Earlier attempt rejected:** a WhatsApp-transferred video was downscaled to 478×850 and gave RMS 2.2 px, so we transferred the originals by cable.

### 5.2 Camera–IMU Extrinsic
The rotation R_BC is estimated on every run by a Kabsch fit of VO vs. gyro rotation vectors, snapped to the nearest axis permutation (§11.2).
* On the real walks this estimate was flagged unreliable: the motion is mostly yaw, which leaves the other two axes unobserved.
* So the pipeline uses the `landscape_left` preset. We verified it by matching VO and gyro rotations: a residual of 0.9–1.2° on keyframe pairs, and a gravity-direction tracking error of 3.2° median.
* The ~5 cm lever arm is neglected.

### 5.3 Time Synchronization
Video (stock camera app) and IMU (Sensor Logger, ≈79 Hz) run on different clocks.
* **Coarse:** video start on the IMU clock ≈ (time in the video filename `VIDyyyymmddhhmmss`, IST) − (time in the Sensor Logger export name, UTC+5:30) + ≈1 s.
  - The automatic optical-flow/gyro cross-correlation also exists, but it picked wrong peaks on two real runs: 26.4 s and 10.1 s.
* **Fine:** grid search of the extra offset that minimises the mismatch between VO keyframe rotation angles and gyro-integrated angles.
  - The minimum was sharp on E1–E4 (≤ 0.25 s from the coarse value, residual 0.9 °).
  - It was flat on the fast E5 walk; we kept the rule-based value rather than choosing by results.
* **In the pipeline:** a further ±0.25 s refinement with the same cost.
* Per-frame video timestamps come from the MP4 presentation times.

## 6. Estimation Pipeline (original plan; see §11 for the implementation)

**Baseline (M4):** per-frame visual odometry using ORB features + 5-point RANSAC + scale-constrained pose propagation.

**With IMU (M4–M5):** loosely coupled fusion — VO provides pose updates, IMU propagates between frames. Implemented as an ES-EKF on the 16-dim state.

**With ArUco (M5–M6):** each ArUco detection adds a measurement
```
z_ki = log( (^W T_{M_i})^{-1} · ^W T_{C_k} · ^C T_{M_i}^obs )  ∈ R⁶
```
Landmarks whose world pose is unknown are initialized on first observation and jointly estimated.

**Graph (M6):** poses and landmarks are optimised jointly. As built (§11.4) we use a SciPy sparse least-squares pose graph whose odometry factors come from the filter; GTSAM was not used. The objective is:
```
min Σ || r_VIO(X_k, X_{k+1}) ||²_Σk  +  Σ || r_marker(X_k, L_i, z_ki) ||²_Λki
```

## 7. Loop Closure & Relocalization

Loop closure comes "for free" with ArUco: when a marker that was seen at frame `k0` is re-observed at `k1 >> k0`, we add a between-pose factor linking `X_k0` and `X_k1` through the shared landmark. Relocalization (M6/M7): load the saved landmark map, run ArUco detection on a new run, and solve a PnP-style problem from the first 2+ marker detections to initialize `^W T_C`.

## 8. Experiments (planned per handout §8)
1. **Simple path** — rectangular walk, 4–6 m per side.
2. **Marker-loss path** — straight segment with no visible markers for ≥ 5 s.
3. **Closed-loop path** — return to start, re-observe marker 0.
4. **Repeat run** — load prior map, walk the same path, measure relocalization error.
5. **Difficult condition** — low light / rapid turns.

### Metrics
- Translational ATE (RMSE) vs. surveyed ground-truth waypoints.
- Endpoint drift and drift per meter.
- Loop-closure residual (pose difference at loop point before and after closure).
- Marker map error (estimated vs. surveyed marker positions).
- Processing rate (frames/sec).

## 9. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| IMU–camera time offset biases VIO | Record sync gesture (phone tap) at start of each run; refine offset by cross-correlation of angular velocity vs. optical flow. |
| ArUco detection fails under motion blur | Lower shutter time, slow turns; fall back to pure VO during gaps. |
| Phone rolling-shutter distorts ArUco corners | Document per-run; evaluate the error vs. baseline. |
| GTSAM install fails on Windows | Resolved: pose graph implemented with SciPy (no GTSAM dependency). |

## 10. Division of Responsibility
- **Jeel (202301047)** — VIO estimator, graph optimization, drift/loop-closure analysis.
- **Kanu (202301257)** — Android acquisition workflow, calibration, dataset management.
- **Meet (202301176)** — ArUco detection + mapping, visualization, evaluation and report.


---

## 11. As-built implementation (final)

This section supersedes the plan in §6–7 where they differ.

### 11.1 Front-end (one pass over the video)
* **ArUco:** `cv2.aruco.ArucoDetector` (DICT_4X4_50, sub-pixel corners) + `solvePnP(IPPE_SQUARE)` → `^C T_M` and its reprojection error.
* **VO:** Shi–Tomasi corners, pyramidal KLT with forward–backward check (1 px). A keyframe is made at 60 px median displacement or 15 frames. For each keyframe pair we store the normalized correspondences (and a 5-point essential-matrix rotation, used only for calibration).

### 11.2 Camera–IMU calibration (every run)
* Time offset `t_d`: minimise the trimmed mean of (|Log R_gyro(t1+t_d, t2+t_d)| − |Log R_VO|)² over keyframe pairs, using a grid of 10 ms then 1 ms.
* Rotation `R_BC`: Kabsch on the rotation vectors `a_B = R_BC a_C`, snapped to the nearest of the 24 axis permutations (accepted if within 10° and the residual is below 2°).
* Coarse video↔IMU offset for imported phone data: Pearson cross-correlation of the optical-flow speed with the gyro speed (±30 s).

### 11.3 ES-EKF SLAM (`src/estimation/ekf_slam.py`)
* **Nominal state:** p, v, R_WB, b_a, b_g. Plus one clone (p, R) of the last keyframe body pose, plus an SE(3) state for each non-anchored marker.
* **Error state:** 15 + 6 + 6·N_L, with right-perturbation rotations.
* **Propagation:** `a_W = R(f − b_a) + g`, `R ← R·Exp((ω − b_g)dt)`. `F` and `Q` are first-order. The noise densities are inflated for hand-held walking (σ_a = 0.10 m/s²/√Hz, σ_g = 0.005 rad/s/√Hz).
* **VO update (2-D):** the rotation R_c2c1 is taken from the filter (gyro), and the epipolar constraint `t·(R x1 × x2) = 0` becomes linear in t. We use 2-point RANSAC plus an SVD refinement, with the sign from cheirality. The measurement is the unit direction of motion in the clone camera frame. Its noise is `σ = √(0.5°² + (1.5·σ_rel-rot / parallax)²)`, so it is down-weighted when the parallax is small. This replaces the 5-point essential matrix, which on single-wall views confuses sideways translation with yaw (bas-relief ambiguity: we measured a 7° median and 85° worst-case direction error, vs 0.1° with the known rotation).
* **Marker update (8-D):** undistorted corner pixels vs. the projection of the 4 corners `^W T_M · obj` through `T_WB · T_BC`. σ = 2 px, χ² gate 60. Jacobians use central finite differences on the error state.
* **Landmark initialisation:** `^W T_M = T_WB T_BC ^C T_M`. The covariance is `J P Jᵀ + R_init`, with depth-dependent noise and 8° rotation noise.
* **ZUPT:** v = 0 when the IMU is stationary (0.4 s window: σ(|a|) < 0.15, mean |ω| < 0.08).
* **Initialisation:** at the first anchored marker. Roll and pitch are refined with gravity if stationary. If the run starts while moving, the initial velocity is a line fit over 0.4 s of marker-derived positions.
* **Relocalization:** after 6 consecutive frames whose marker updates are all rejected, the pose is reset from the marker and its covariance inflated. A saved map (`--map`) is loaded as anchors for repeat runs.

* **Pedestrian motion model (added after the first real runs).** Monocular VO observes only the direction of motion. With a consumer accelerometer, double integration therefore lets the speed run away whenever no marker is visible: real VIO-only reached 189 m of error on a 69 s loop. Two constraints were added:
  - a velocity prior (Ornstein–Uhlenbeck-style): a pseudo-measurement v = 0 with σ = 0.7·√(τ/Δt) m/s and τ = 2 s;
  - a state-constraint projection, active only when violated: |v_h| ≤ 1.5 m/s and |v_z| ≤ 0.3 m/s, σ = 0.1 m/s.
  
  Together they cut the real VIO-only end-point error from 189 m to 16 m. On the synthetic loop, the EKF went from 0.15 to 0.11 m and the pose graph from 0.070 to 0.057 m.
* **VO keyframe rule (fixed on real data).** A keyframe is now triggered when the tracked-feature count drops below 50% of the count *at the last keyframe*. The old rule (fewer than 140 absolute tracks) fired on every frame on texture-poor walls, which gave about 1 cm baselines and 80% rejected VO updates (E3: 1033 keyframes, now 386).
* **Marker-ID whitelist.** Posters occasionally decode as valid 4×4 IDs (17, 37 observed). Detections are filtered to the installed IDs (`--ids 0-6`, defaulting to the IDs in `marker_gt.yaml`).

### 11.4 Pose graph (`src/estimation/pose_graph.py`)
Nodes are every 3rd frame. The factors are:
* **Odometry:** the chain of per-frame filter predictions *before* marker updates, so filter jumps are not baked in. Translation σ = `hypot(0.003 + 0.02·|Δp|, σ_v·Δt)` with the filter's velocity σ. Rotation σ = 0.05° + 1%.
* **Markers:** corner reprojection with σ = 2 px and Huber (k = 3σ) applied to marker factors only.
* **Gravity:** a body-up prior (σ = 0.02).

The gauge is fixed by the anchors. We solve with `scipy.optimize.least_squares` (TRF, sparse finite-difference Jacobian with an explicit sparsity pattern).

### 11.5 Results (synthetic suite, exact ground truth — `results/experiments.md`, regenerated 2026-12-07)
Closed loop with a 4.7 s marker-free segment and one anchored marker:

| Method | ATE RMSE |
|---|---|
| ArUco-only | 1.70 m |
| VIO-only | 0.24 m |
| EKF-SLAM | 0.11 m |
| Pose graph | **0.057 m** |

With all markers surveyed the pose graph reaches 0.017 m. On the repeat run the filter relocalizes in the saved map 6.5 s after the start (first marker sighting), with 3 cm error at the first fix.


---

## 12. Real deployment: room, markers, recordings and results

### 12.1 Room and markers (handout §8)
* **Room:** hostel room, about 5.2 m × 2.85 m.
* **World frame W** (right-handed, Z up): origin at the floor corner under the desk, left of marker 0. X points into the room (perpendicular to the marker-0 wall), Y runs along the marker-0 wall, Z is up.
* **Markers:** 7 markers, DICT_4X4_50, IDs 0–6, generated by us (`markers/ArUco_markers_ID0-6_15cm.pdf`). They were printed at 150 mm, and the printer scaled them, so the **measured black square is 144 mm**. All markers are vertical, with their centres at **1.50 m** height.

| ID | Wall | X [m] | Y [m] | Z [m] | Facing (yaw of normal) |
|---|---|---|---|---|---|
| 0 | X = 0 (desk/door wall) | 0.00 | 0.375 | 1.50 | +X (0°) |
| 1 | X = 0, right of the door | 0.00 | 1.50 | 1.50 | +X (0°) |
| 2 | Y = 2.85 (hook wall) | 0.80 | 2.85 | 1.50 | −Y (−90°) |
| 3 | Y = 2.85 | 2.00 | 2.85 | 1.50 | −Y (−90°) |
| 4 | Y = 2.85 | 3.45 | 2.85 | 1.50 | −Y (−90°) |
| 5 | X = 5.20 (second door) | 5.20 | 2.05 | 1.50 | −X (180°) |
| 6 | X = 5.20 | 5.20 | 0.75 | 1.50 | −X (180°) |

The fourth wall (Y = 0: cupboards and posters) has no markers. That makes the marker-loss segment.

* **Survey:** done with a tape measure, stored in `data/marker_gt_room.yaml` and copied into each run as `marker_gt.yaml`.
* **Survey uncertainty:** the first readings for M3/M4 disagreed with single-frame marker-to-marker distances. In frames that contain both markers, M2–M3 measured 1.34 m against 1.20 m on the tape, and M3–M4 measured 1.58 m against 1.45 m. These image measurements do not depend on drift or on the lens model; a constant +14 cm per gap suggests edge vs. centre readings. A re-measurement agreed with the image distances to within 2–3 cm, but the values were not recorded. **M3/M4 are therefore excluded from the scored ground truth.** We treat the remaining survey as accurate to roughly ±5–10 cm.

### 12.2 Recordings (Android CPH2717, stock camera 1080p30 landscape + Sensor Logger IMU ≈79 Hz)
| Exp | Run folder | Duration | Path | Offset |
|---|---|---|---|---|
| E1 simple | `data/raw/E1_L2` | 29 s | L-shape, markers 0→4, camera ≈1.5 m from the walls | 9.9 s (auto, confirmed by scan) |
| E2 + E3 | `data/raw/E3_loop` | 69 s | 0→6, about 20 s past the marker-free wall, back to 0 | 6.02 s (scan; auto chose 10.1 s, which was wrong) |
| E4 repeat | `data/raw/E4_repeat` | 41 s | starts at marker 3: 3→6, marker-free stretch, 0; relocalized in the E3 map | 12.0 s (filename rule; scan −0.2 s) |
| E5 difficult | `data/raw/E5_hard` | 26 s | full loop at about twice walking speed (motion blur) | 6.0 s (filename rule; scan flat) |

A first L-walk (`E1_L`) was rejected: it was filmed 0.5 m from the wall, with markers visible in only 45% of frames.

### 12.3 Ground truth and metrics on real data
* **Marker map:** surveyed marker positions and orientations.
* **Camera reference:** at every frame where a *check marker* (M1, M2, M5, M6: surveyed, trusted, not the anchor) is detected within 3 m with reprojection error < 1.5 px, the reference pose is ^W T_C = ^W T_M (^C T_M)^−1.
* **Scoring:** `scripts/evaluate_real.py` computes e_p(k) = ‖p_est(k) − p_ref(k)‖ at those frames. It also reports heading error, VIO end-point drift and drift per path length, error at re-acquisition after the longest marker gap, loop-closure residual, marker-map error, relocalization consistency, detection rate, reset rate and runtime. Output: `results/real_eval/`.

### 12.4 Headline results (real data)
| Exp | VIO-only RMSE | EKF-SLAM RMSE | Pose graph RMSE | Notes |
|---|---|---|---|---|
| E1 | 2.25 m | **0.37 m** | **0.35 m** | marker-map error 0.27 m (EKF); no resets |
| E2+E3 | 10.9 m | **0.84 m** | 1.57 m | loop closure at M0 after 62.5 s: 0.064 → 0.009 m; VIO error 19 m when markers reappear |
| E4 | 5.05 m | 2.23 m | 2.25 m | relocalized at t = 0; consistent with the loaded map to 0.076 m median. The survey error is inherited from the E3 map |
| E5 | 6.34 m | 3.53 m | **1.24 m** | EKF breaks down (56 resets/min, 39% marker updates accepted); the pose graph recovers most of it |

**Interpretation.** Markers reduce the error by 3–10× compared with VIO alone on every run.
* **Remaining error and its cause:** the largest remaining error is along the room length on the far wall (M5/M6, about 1 m), reached after the corner turn M4→M5. No two markers are visible together there, so the error comes from monocular-VO/IMU drift in the corner.
* **Where the pose graph helps or hurts:** it helps when the filter fails (E5). On E3 it does worse, because its odometry factors inherit the filter's relocalization jumps.
* **Simulation vs. real:** in simulation the same pipeline reaches 1–6 cm. The gap to real data is the consumer IMU, rolling shutter, motion blur and the tape survey.
