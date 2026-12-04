# System Design Document — Visual–Inertial SLAM with ArUco Anchors

**Course:** IE415 — Control of Autonomous Systems
**Team:** Jeel Thummar (202301047), Kanu Bhadarka (202301257), Meet Barasara (202301176)
**Architecture:** Phone–Laptop Hybrid (Architecture C)
**Framework:** Python 3.10 + OpenCV (contrib) + NumPy/SciPy, optional GTSAM for graph optimization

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

### 5.1 Camera Intrinsics
Record a video of a 9×6 chessboard (25 mm squares) from ~20 viewpoints (tilt, roll, distance). Extract ~30 frames, run `scripts/calibrate_camera.py`. Output: `fx, fy, cx, cy, k1..k5` in `data/calibration/intrinsics.yaml`.

### 5.2 Camera–IMU Extrinsic
For M4/M5 we assume the standard Android phone layout: IMU and camera axes aligned up to a fixed rotation with a lever-arm of ~5 cm. If this proves too coarse we will capture a dedicated IMU–camera calibration sequence (slow sine motion along each axis) and solve for `^C T_B` via hand–eye calibration.

### 5.3 Time Synchronization
Both camera and IMU timestamps use the phone monotonic clock (ns). The loader resamples IMU samples onto per-frame timestamps and reports the sync residual. If a recording app does not emit camera timestamps we fall back to `frame_idx / fps`.

## 6. Estimation Pipeline

**Baseline (M4):** per-frame visual odometry using ORB features + 5-point RANSAC + scale-constrained pose propagation.

**With IMU (M4–M5):** loosely coupled fusion — VO provides pose updates, IMU propagates between frames. Implemented as an ES-EKF on the 16-dim state.

**With ArUco (M5–M6):** each ArUco detection adds a measurement
```
z_ki = log( (^W T_{M_i})^{-1} · ^W T_{C_k} · ^C T_{M_i}^obs )  ∈ R⁶
```
Landmarks whose world pose is unknown are initialized on first observation and jointly estimated.

**Graph (M6, optional):** poses and landmarks optimized in GTSAM with pre-integrated IMU factors + ArUco factors:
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
| GTSAM install fails on Windows | Keep EKF estimator (NumPy only) as the primary; GTSAM graph is an M6 extension. |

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

### 11.4 Pose graph (`src/estimation/pose_graph.py`)
Nodes are every 3rd frame. The factors are:
* **Odometry:** the chain of per-frame filter predictions *before* marker updates, so filter jumps are not baked in. Translation σ = `hypot(0.003 + 0.02·|Δp|, σ_v·Δt)` with the filter's velocity σ. Rotation σ = 0.05° + 1%.
* **Markers:** corner reprojection with σ = 2 px and Huber (k = 3σ) applied to marker factors only.
* **Gravity:** a body-up prior (σ = 0.02).

The gauge is fixed by the anchors. We solve with `scipy.optimize.least_squares` (TRF, sparse finite-difference Jacobian with an explicit sparsity pattern).

### 11.5 Results (synthetic suite, exact ground truth — `results/experiments.md`)
Closed loop with a 4.7 s marker-free segment and one anchored marker:

| Method | ATE RMSE |
|---|---|
| ArUco-only | 1.70 m |
| VIO-only | 0.29 m |
| EKF-SLAM | 0.15 m |
| Pose graph | **0.07 m** |

With all markers surveyed the pose graph reaches 0.022 m. On the repeat run the filter relocalizes in the saved map 6.5 s after the start (first marker sighting), with 5 cm error at the first fix.
