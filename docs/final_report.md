---
title: "Visual–Inertial SLAM with Fiducial Landmark Anchors"
subtitle: "IE415 Control of Autonomous Systems — Final Technical Report"
authors: "Group 21 · Jeel Thummar (202301047) · Kanu Bhadarka (202301257) · Meet Barasara (202301176)"
date: "7 December 2026"
---

## Abstract

We built a phone–laptop visual–inertial SLAM system that estimates the path of a person walking through a room and maps the ArUco markers on its walls.

**How it works**
- An Android phone records 1080p video and its IMU.
- On the laptop, a Python pipeline synchronises and calibrates the two streams. A front-end detects the markers and tracks image features.
- Four estimators run on the same data:
  - ArUco-only (baseline);
  - VIO-only (baseline);
  - an **error-state EKF SLAM** that keeps the markers as landmarks;
  - a **sparse pose-graph smoother** that closes loops on re-observed marker IDs.
- A saved marker map lets a later run **relocalize**.
- A Streamlit application covers capture, dataset inspection, calibration, processing, results and diagnostics.

**Evaluation**
- On a synthetic room with exact ground truth, the closed-loop ATE is **0.24 m (VIO) → 0.11 m (EKF-SLAM) → 0.057 m (pose graph)**.
- On real data, we score five experiments in a tape-surveyed room. Markers lower the position error 3–10× compared with VIO alone (E1: 2.25 m → 0.37 m).
- After a 19 s marker-free segment, the pose graph re-acquires the map with **0.16 m** error, while the filter alone has drifted 8.5 m.
- A repeat run relocalizes in the stored map from its first frame.
- Under fast motion (E5) the filter breaks down and the smoother recovers most of the error.

We explain why: markers make position and yaw observable, monocular VO observes only the direction of motion, and a consumer IMU cannot hold speed. We also report where the system fails.

## 1. Problem and approach

A person walks through a room holding a phone. Fixed ArUco markers are on the walls. The system must estimate the phone's continuous trajectory and the marker poses in one common frame, display both, and quantify the accuracy.

The markers support the SLAM system in all four roles named in the handout:

- **Landmarks:** unknown marker poses are estimated as part of the map.
- **Anchors:** a surveyed marker (M0) attaches the map to the room frame.
- **Loop-closure identifiers:** a unique marker ID that is re-observed after a gap gives an unambiguous constraint.
- **Relocalization references:** a stored map localizes a later run.

The trajectory continues without markers through VO and inertial propagation.

**Architecture:** phone–laptop hybrid (handout §4.3) with offline replay (§4.5).
- The phone records video with the stock camera app (1920×1080, 30 fps, stabilisation off) and the IMU with *Sensor Logger* (gyroscope and accelerometer, ≈79 Hz).
- The files are copied to the laptop. There, `src/pipeline.py` runs the stages shown in Fig. 1.
- Because acquisition is separated from estimation, the same dataset can be replayed while the algorithms are changed. All results below come from such replays.

![System architecture and data flow.](system_diagram.png){width=92%}

**Implemented vs. reused** (handout §13):

| Component | Status |
|---|---|
| ArUco detection, IPPE PnP, KLT tracking, Shi–Tomasi corners, chessboard calibration | OpenCV (reused) |
| Sparse nonlinear least-squares solver | SciPy (reused) |
| Error-state EKF SLAM: state, propagation, all measurement models, landmark initialisation, gating, relocalization, pedestrian motion model | **ours** |
| Known-rotation translation-direction VO (2-point RANSAC) | **ours** |
| Pose-graph formulation: factors, weights, robust loss, gauge | **ours** |
| Camera–IMU time offset and rotation estimation, video/IMU synchronisation, phone data importer | **ours** |
| Synthetic room/IMU generator, metrics, real-data evaluation against the survey, Streamlit UI | **ours** |

## 2. Coordinate frames and notation

$^{A}T_{B}\in SE(3)$ maps points from frame $B$ to frame $A$. The frames are:

- **World $W$**: right-handed, $z$ up, gravity $g=[0,0,-9.81]^\top$. In the real room the origin is the floor corner left of marker 0, $x$ points into the room and $y$ runs along the marker-0 wall.
- **Body $B$**: the phone IMU frame (Android sensor axes).
- **Camera $C$**: OpenCV convention ($z$ forward, $x$ right, $y$ down).
- **Marker $M_i$**: OpenCV ArUco convention. The origin is at the marker centre, $x$ points right, $y$ up, and $z$ out of the face. A wall marker whose outward normal has heading $\psi$ has $R_{WM}=[(-\sin\psi,\cos\psi,0)^\top,(0,0,1)^\top,(\cos\psi,\sin\psi,0)^\top]$.

The camera–IMU extrinsic is $T_{BC}=(R_{BC},0)$; the ≈5 cm lever arm is neglected.

The marker detector gives $^{C_k}T_{M_i}$. The two basic relations from the handout are both used:
$$^{W}T_{C_k} = {}^{W}T_{M_i}\,\big({}^{C_k}T_{M_i}\big)^{-1}\qquad\text{(camera from a known marker)},$$
$$^{W}T_{M_i} = {}^{W}T_{C_k}\,{}^{C_k}T_{M_i}\qquad\text{(new marker from a known camera)}.$$

## 3. Estimation methods

### 3.1 State and propagation (error-state EKF)

The nominal state is
$$x=\big[\,p,\;v,\;R_{WB},\;b_a,\;b_\omega\,\big]\;\cup\;\{p_c,R_c\}\;\cup\;\{{}^{W}T_{M_i}\}_{i\in\mathcal L},$$
which contains:
- the body position, velocity, orientation and IMU biases;
- one *stochastic clone* of the body pose at the last VO keyframe;
- one $SE(3)$ pose per mapped, non-anchored marker.

The error state is $\delta x=[\delta p,\delta v,\delta\theta,\delta b_a,\delta b_\omega\,|\,\delta p_c,\delta\theta_c\,|\,\delta p_{L_i},\delta\theta_{L_i},\dots]$, of dimension $15+6+6N_L$, with right perturbations $R=\hat R\,\mathrm{Exp}(\delta\theta)$.

Between camera frames, every IMU sample $(f,\omega)$ is integrated:
$$a_W=R(f-b_a)+g,\qquad p\leftarrow p+v\,\Delta t+\tfrac12 a_W\Delta t^2,$$
$$v\leftarrow v+a_W\Delta t,\qquad R\leftarrow R\,\mathrm{Exp}\big((\omega-b_\omega)\Delta t\big).$$
The biases are random walks. The covariance is propagated with the first-order $F,Q$. The noise densities are inflated for hand-held walking: $\sigma_a=0.10\ \mathrm{m\,s^{-2}/\sqrt{Hz}}$ and $\sigma_\omega=0.005\ \mathrm{rad\,s^{-1}/\sqrt{Hz}}$.

### 3.2 Measurements

All updates use $r=z\ominus h(x)$ with $\chi^2$ gating. Jacobians are central finite differences on the error state; this keeps the models compact and verifiable.

1. **ArUco corner reprojection (8-D, tightly coupled).** For marker $i$ with corners $X_j$ in the marker frame:
   $$h_j(x)=\pi\!\big(K,\;(T_{WB}T_{BC})^{-1}\,{}^{W}T_{M_i}X_j\big),\qquad \sigma=2\ \text{px},\ \chi^2_{8}\text{ gate }60.$$
   This one model plays every marker role. With an anchored ${}^{W}T_{M_i}$ it corrects the body pose. For a landmark, it jointly corrects the pose and the landmark through their cross-covariance.
2. **Visual odometry: direction of motion (2-D).** KLT tracks between the clone keyframe and the current keyframe give normalised rays $x_1,x_2$. The relative rotation comes from the filter (the gyro), which makes the epipolar constraint $t^\top(R x_1\times x_2)=0$ linear in $t$. We solve it with 2-point RANSAC and an SVD refinement, and choose the sign by cheirality. The measurement is the unit direction $t/\|t\|$ in the clone camera frame. Its noise grows as the parallax shrinks.
   - We replaced the 5-point essential matrix with this method. On wall-dominated views the 5-point solution confuses sideways translation with yaw (the bas-relief ambiguity). We measured a 7° median and 85° worst-case direction error for it, against 0.1° with the known rotation.
   - Monocular VO cannot observe metric scale: scale comes from the IMU and the known marker size.
3. **Zero-velocity update** $v=0$ while the IMU is stationary (0.4 s window).
4. **Pedestrian motion model.** These constraints were added after the first real runs (§6.4).
   - **Velocity prior:** an Ornstein–Uhlenbeck-style pseudo-measurement $v=0$ with $\sigma=0.7\sqrt{\tau/\Delta t}$ m/s and $\tau=2$ s.
   - **State-constraint projection**, applied only when violated: $\|v_{xy}\|\le1.5$ m/s and $|v_z|\le0.3$ m/s.

### 3.3 Landmarks, loop closure, relocalization

- **New markers.** A marker seen for the first time is added with ${}^{W}T_{M}=T_{WB}T_{BC}\,{}^{C}T_{M}$. Its covariance is $JPJ^\top+R_\text{init}$, with depth-dependent position noise and 8° rotation noise. Every later sighting refines it.
- **Loop closure.** A sighting of a mapped marker after a gap of more than 3 s is logged as a loop closure. The cross-covariances then pull the current pose back onto the map.
- **Relocalization.** If six consecutive frames have all their marker updates rejected, the filter disagrees with the map. The pose is then reset from the largest visible marker and its covariance inflated.
- **Repeat runs.** A run loads a saved `landmark_map.yaml` (`--map`) as anchors.
- **Initialisation.** The filter starts at the first anchored marker. Roll and pitch come from the mean accelerometer.

### 3.4 Pose-graph smoother

The pose graph jointly optimises keyframe body poses $X_k$ (every 3rd frame) and non-anchored marker poses $L_i$, minimising the handout's objective:
$$\begin{aligned}\min_{\{X_k,L_i\}}\;&\sum_k\big\|r_\text{VIO}(X_k,X_{k+1})\big\|^2_{\Sigma_k}+\sum_{(k,i)\in\mathcal O}\rho\Big(\big\|r_\text{marker}(X_k,L_i,z_{ki})\big\|^2_{\Lambda_{ki}}\Big)\\&+\sum_k\big\|R_k^\top e_z-\hat R_k^\top e_z\big\|^2_{\sigma_g}.\end{aligned}$$

- **Odometry factors** are the chain of per-frame filter predictions *before* marker updates, so filter jumps are not baked in. The translation $\sigma$ is the larger of a relative term and the filter's velocity $\sigma\cdot\Delta t$.
- **Marker factors** are 8-D corner reprojections with a Huber loss $\rho$ ($k=3\sigma$). The Huber loss is applied only to marker factors, so a real loop correction in the odometry is not down-weighted.
- **Gravity priors** fix roll and pitch, and the anchors fix the gauge.
- **Solver:** `scipy.optimize.least_squares` (trust region) with an explicit sparsity pattern.

Unlike the filter, the smoother corrects *past* poses when a loop closes.

### 3.5 Baselines

- **ArUco-only:** the camera pose comes from a mapped marker when one is visible; otherwise it holds the last pose.
- **VIO-only:** the same EKF with the markers used only for initialisation. This is the handout's comparison of "visual–inertial only" against "with ArUco landmark constraints".

## 4. Acquisition, synchronisation and calibration

**Camera intrinsics.** We used an A4 chessboard with 9×6 squares. That gives 8×5 inner corners. The square size was measured after printing at 28 mm, because the printer scaled the page to 93%.

- We recorded three landscape 1080p videos with the same settings as the walks.
- Corners were found on half-size frames and refined with `cornerSubPix` at full resolution. The blurriest 15% of frames and the worst 8% of views were dropped.
- **Result:** 245 views, RMS reprojection error 0.75 px, $f=(1791,1802)$ px, $c=(946,552)$ px, plus a 5-coefficient distortion model.
- A first attempt over WhatsApp silently downscaled the video to 478×850 and gave 2.2 px. We rejected it and used the original files.

**Time synchronisation.** The video and IMU come from two apps with different clocks.

- **Coarse offset:** from the two file-name timestamps, $t_\text{off}\approx t_\text{video}-t_\text{IMU start}+1$ s.
- **Fine offset:** a grid search that minimises the mismatch between VO keyframe rotation angles and gyro-integrated angles. The rotation *angle* does not depend on $R_{BC}$:
  $$t_d^*=\arg\min_{t_d}\;\operatorname{trimmed\,mean}_k\Big(\big\|\mathrm{Log}\,R^{\text{gyro}}_{t_1+t_d,\,t_2+t_d}\big\|-\big\|\mathrm{Log}\,R^{\text{VO}}_{12}\big\|\Big)^2.$$
- On E1–E4 the minimum was sharp: within 0.25 s of the coarse value, with a 0.9° residual.
- An automatic optical-flow/gyro cross-correlation also exists. It picked wrong peaks on two real runs (26.4 s and 10.1 s), so we verified every offset with the rotation scan.
- On the fast E5 walk the cost was flat, so we kept the rule-based value instead of tuning it on the results.

**Camera–IMU rotation.** $R_{BC}$ is estimated on every run by a Kabsch fit of VO and gyro rotation vectors, snapped to the nearest axis permutation.

- On our mostly-yaw walks it was flagged unobservable, so the `landscape_left` permutation was used.
- We verified that permutation by the 0.9–1.2° rotation residual and a 3.2° median gravity-tracking error.

## 5. Experimental setup

**Room and markers** (handout §8).
- **Room:** a 5.2 m × 2.85 m hostel room.
- **Markers:** 7 markers we generated ourselves (DICT_4X4_50, IDs 0–6). The measured black square is 144 mm. All are vertical, with centres at 1.50 m.
- **Layout:**

| ID | Wall | $x$ [m] | $y$ [m] | Facing |
|---|---|---|---|---|
| 0, 1 | desk/door wall $x=0$ | 0.00 | 0.375, 1.50 | $+x$ |
| 2, 3, 4 | hook wall $y=2.85$ | 0.80, 2.00, 3.45 | 2.85 | $-y$ |
| 5, 6 | second-door wall $x=5.20$ | 5.20 | 2.05, 0.75 | $-x$ |

The fourth wall (cupboards and posters) has no markers. That gives the marker-loss segment.

**Ground truth** (handout §9 allows surveyed marker locations). The marker centres were measured with a tape (`data/marker_gt_room.yaml`).

- **Survey check.** Single frames that show two markers measure their spacing independently of drift and of the lens model. This check exposed an error in the first M3/M4 readings: a constant +14 cm per gap, which suggests edge vs. centre readings. The re-measurement agreed with the images to within 2–3 cm but was not written down, so **M3 and M4 are excluded from scoring**. We treat the rest of the survey as accurate to roughly ±5–10 cm.
- **Camera reference.** At every frame where a *check marker* (M1, M2, M5, M6: surveyed, trusted, not the anchor) is detected within 3 m with a corner reprojection error below 1.5 px, the reference camera pose is ${}^{W}T_C={}^{W}T_M({}^{C}T_M)^{-1}$.
- **Position error** is $e_p(k)=\|p_\text{est}(k)-p_\text{ref}(k)\|_2$ at those frames.

**Recordings.** Every run starts at a marker, stands still for 2–3 s, then walks.

| Exp. | Run | Duration | Path | Marker frames |
|---|---|---|---|---|
| E1 simple | `E1_L2` | 29 s | L-shape past markers 0→4 | 87% |
| E2 marker loss + E3 closed loop | `E3_loop` | 69 s | 0→6, a 19.4 s segment with no marker, back to marker 0 | 64% |
| E4 repeat | `E4_repeat` | 41 s | starts at marker 3; relocalized in the map stored by E3 | 66% |
| E5 difficult | `E5_hard` | 26 s | the full loop at about twice walking speed (motion blur) | 44% |

![A real frame from E3: two markers detected (IDs 2 and 3) with their estimated pose axes and 172 KLT tracks.](figures/detection_example.jpg){width=70%}

**Synthetic suite.** A rendered room with a simulated IMU provides *exact* ground truth for the same five experiments. We use it to check the estimator before trusting its real-data numbers (`scripts/run_experiments.py`).

## 6. Results

### 6.1 Synthetic data (exact ground truth)

| Experiment | ArUco-only | VIO-only | EKF-SLAM | Pose graph | Marker map (EKF / PG) |
|---|---|---|---|---|---|
| E1 simple path | 1.91 | 0.089 | 0.014 | **0.013** | 0.017 / 0.017 |
| E2/E3 marker loss + loop | 1.70 | 0.243 | 0.109 | **0.057** | 0.094 / 0.078 |
| E4 repeat (relocalization) | 0.084 | 0.276 | 0.066 | **0.064** | – |
| E5 fast + dark + blur | 1.68 | 0.200 | 0.209 | **0.084** | 0.197 / 0.149 |
| A1 loop, all markers surveyed | 1.08 | 0.243 | 0.076 | **0.017** | – |

The table gives ATE RMSE in metres.
- On the repeat run, the filter relocalizes in the saved map at the first marker sighting (6.5 s) with 3 cm error.
- On the loop, VIO-only drifts 1.6% of the path length and EKF-SLAM 0.04%.

![Real data, position error at check frames for each method and experiment (log scale).](figures/rmse_by_experiment.png){width=88%}

### 6.2 Real data: trajectory error against the survey

| Exp. | VIO-only | EKF-SLAM | Pose graph | ArUco-only (pose held when no marker) |
|---|---|---|---|---|
| E1 | 2.25 m / 6.3° | 0.37 m / 3.6° | **0.35 m / 3.1°** | 0.51 m (pose held 80% of frames) |
| E2+E3 | 10.94 m / 7.0° | **0.84 m / 4.3°** | 1.57 m / 6.5° | 2.18 m (held 90%) |
| E4 | 5.05 m / 21.7° | 2.23 m / 5.9° | 2.25 m / 3.4° | 2.25 m |
| E5 | 6.34 m / 9.7° | 3.53 m / 31.3° | **1.24 m / 22.7°** | 1.77 m (held 83%) |

Each cell is the position RMSE / median heading error at the check frames.

![Real data, position error over time (log scale). Grey band: longest marker-free segment.](figures/error_vs_time.png){width=92%}

### 6.3 Marker loss, loop closure and drift (E2/E3)

| Exp. | Marker-free segment | VIO | EKF-SLAM | Pose graph | VIO end-point drift | VIO drift rate |
|---|---|---|---|---|---|---|
| E1 | 11.5–13.9 s | 0.68 m | 0.63 m | **0.48 m** | 5.7 m | 11.7 m/min |
| E2+E3 | 47.0–66.4 s (19.4 s) | 19.05 m | 8.50 m | **0.16 m** | 16.1 m | 14.0 m/min |
| E4 | 23.2–35.6 s | 7.73 m | 10.36 m | **1.58 m** | 5.2 m | 7.5 m/min |
| E5 | 15.3–23.8 s | 6.69 m | 10.82 m | **1.11 m** | 12.4 m | 28.8 m/min |

The VIO, EKF-SLAM and pose-graph columns give the error at the first surveyed-marker frame after the gap.

This is the clearest result of the project. During 19 s without any marker, the position uncertainty $\sigma$ of the filter grows from 3 cm to about 0.5 m (Fig. 5). Its estimate actually drifts 8.5 m: the error is larger than its $\sigma$, so the filter is over-confident.

When marker 0 reappears:
- **Filter.** The corner residual fails the $\chi^2$ gate, and after six rejected frames the filter relocalizes from the marker. The loop-closure update that follows cuts the marker residual from 6.4 cm to 0.9 cm.
- **Smoother.** It treats the re-observed ID as a loop constraint and distributes the correction over the whole marker-free segment. Its error at re-acquisition is **0.16 m**.

![EKF position uncertainty on E2/E3: it grows without markers and collapses on re-observation.](figures/e3_uncertainty.png){width=88%}

![E2/E3: estimated trajectories and marker maps against the tape survey (dashed: surveyed walls).](figures/e3_map_vs_survey.png){width=78%}

### 6.4 Marker map against the survey

| Exp. | EKF position / orientation RMSE | Pose-graph position / orientation RMSE | Scored markers |
|---|---|---|---|
| E1 | **0.27 m / 3.7°** | 0.30 m / 3.6° | M1, M2 |
| E2+E3 | **0.85 m / 6.9°** | 1.69 m / 7.8° | M1, M2, M5, M6 |
| E5 | 5.16 m / 44.4° | **1.62 m / 17.6°** | M1, M2, M5, M6 |

- On the anchor wall the estimates are within 0.08–0.14 m of the survey (M1). Along the hook wall $y=2.85$ the wall position is reproduced to 1–3 cm.
- The error grows along the room length. The far wall (M5/M6) is placed about 1.1 m too deep in E3.
  - Its source is the corner turn M4→M5, where no two markers are ever in view together. The relative placement of the far wall therefore rests on VO direction plus IMU scale through the turn.
  - The far markers' *spacing* is correct (M5–M6: 1.31 m estimated vs. 1.30 m surveyed). The error is a rigid offset of the far wall, not a scale error.

### 6.5 Relocalization (E4)

- **First fix.** E4 starts at marker 3 in the middle of the room and loads the map stored by E3. The filter has its first fix on frame 0.
- **Consistency with the loaded map.** The poses agree with the stored map to **0.076 m** (median over 661 marker frames), and to 0.15 m in the first 3 s.
- **Without the map.** The same video gives a start–end inconsistency of 15.2 m.
- **Against the survey.** The 2.2 m error includes the E3 map's own far-wall error. A relocalized run is only as accurate as the map it is relocalized in.

### 6.6 Difficult condition (E5) and robustness

| Exp. | EKF resets / min | Marker updates accepted | Mean corner reprojection | Front-end fps | EKF fps | Pose graph |
|---|---|---|---|---|---|---|
| E1 | 0 | 99% | 0.50 px | 74 | 941 | 4.6 s |
| E2+E3 | 30 | 81% | 0.67 px | 75 | 787 | 15.1 s |
| E4 | 23 | 82% | 0.93 px | 78 | 933 | 4.5 s |
| E5 | **56** | **39%** | 1.18 px | 57 | 479 | 4.4 s |

On the fast walk the detection rate falls to 44% and the corners blur. More than half of the marker updates fail the gate, and the filter relocalizes 56 times per minute; its heading error reaches 31°. The robust (Huber) pose graph uses all the evidence at once and recovers to 1.24 m, which is 2.8× better than the filter.

**Runtime.** The whole pipeline runs faster than real time on a laptop CPU:
- front-end 57–78 fps on 1080p video;
- EKF 480–940 fps;
- pose graph 4–15 s per run.

## 7. Discussion: why it works and where it fails

- **Markers change observability.** Visual–inertial odometry leaves the global position and yaw unobservable, so its error grows without bound. Our VIO-only drifts 7.5–29 m/min with a phone IMU. One marker sighting measures the full 6-DoF camera pose: the position $\sigma$ collapses from 0.5 m to 3 cm (Fig. 5), and the error drops 3–10× on every run.
- **Monocular VO gives direction, not speed.** Between markers, scale comes only from double-integrating a consumer accelerometer. Its noise and bias random walk make speed diverge within seconds.
  - Our first real VIO run reached 189 m of error. The pedestrian velocity prior and speed bound cut this to 16 m.
  - That is still far from usable without markers. The honest conclusion is that *metric* navigation through long marker-free stretches needs either more markers or multi-view (MSCKF-style) constraints that observe scale from parallax.
- **Filter vs. smoother.**
  - The filter is fast and accurate *while markers are visible*.
  - After a long gap it is over-confident, so it must relocalize. The jump is not propagated backwards.
  - The smoother corrects the whole past trajectory at a loop closure (0.16 m vs. 8.5 m at re-acquisition), and it is robust when the filter fails (E5).
  - On E3 its global RMSE is worse than the filter's, because its odometry factors inherit the filter's 35 relocalization jumps.
- **Engineering lessons from real data.** None of these issues appeared in simulation, and we found each one only by checking real data against independent evidence.
  - A VO keyframe rule that fired on every frame on blank walls.
  - Poster text decoding as valid marker IDs (17, 37); fixed with an ID whitelist.
  - Automatic synchronisation that locked onto wrong peaks.
  - A WhatsApp-downscaled calibration video.
  - A tape-survey reading error.

## 8. Limitations

- **Survey ground truth.** The survey is a tape measurement with roughly ±5–10 cm error, M3/M4 had to be excluded, and the camera reference exists only at frames with a nearby check marker. No error is measured *inside* the marker-free segments: only on entry and exit.
- **Drift through long marker-free stretches.** Loosely-coupled 2-view VO plus a phone IMU cannot hold metric position through long marker-free stretches, and the filter's covariance under-states that drift.
- **Far-wall error.** The corner turns without a co-visible marker pair leave about 1 m of far-wall error in a 5 m room.
- **Unmodelled effects.** Rolling shutter and motion blur are not modelled (E5). The lever arm is neglected, and $R_{BC}$ is a verified axis preset rather than an estimate.
- **Synchronisation.** Video and IMU come from two apps and are synchronised after the fact. Fast motion leaves the fine offset ambiguous.

## 9. Conclusions and future work

We delivered a complete, replayable visual–inertial SLAM system with a usable interface, and it meets all twelve minimum functional requirements of the handout:

- acquisition, synchronisation and calibration;
- ArUco detection and pose estimation;
- a continuous trajectory;
- map construction, loading and display;
- loop closure and relocalization;
- two baselines;
- quantitative evaluation on real and synthetic data.

ArUco landmarks integrated into the estimator lower real-world error 3–10× compared with VIO alone. Re-observed marker IDs give robust loop closures, and a stored map relocalizes a new run immediately.

**Next steps, in order of expected gain:**
1. Add one co-visible marker pair at each room corner, to tie the walls together.
2. Use MSCKF-style multi-frame feature constraints for scale between markers.
3. Collect the video and IMU in one app, with hardware timestamps.
4. Model rolling shutter in the marker measurement.
5. Iterate the smoother with relocalization-aware odometry weights.

## Appendix A. Reproduction

```bash
pip install -r requirements.txt && python -m pytest tests/ -q        # 15 tests
python -m src.acquisition.normalize_sensor_logger --in <SensorLogger.zip> --video <VID.mp4> --out data/raw/E3_loop --offset-s 6.02
cp data/marker_gt_room.yaml data/raw/E3_loop/marker_gt.yaml
python scripts/run_pipeline.py --run data/raw/E3_loop --out results/E3_loop_gt
python scripts/run_pipeline.py --run data/raw/E4_repeat --map results/E3_loop_gt/landmark_map.yaml --out results/E4_reloc_gt
python scripts/evaluate_real.py                                     # real-data tables + figures -> results/real_eval/
python scripts/run_experiments.py                                   # synthetic suite -> results/experiments.md
streamlit run app/streamlit_app.py                                  # user interface
```

## Appendix B. Team contributions

| Member | Responsibilities |
|---|---|
| Jeel Thummar (202301047) | Estimator (ES-EKF, pose graph), drift / loop-closure analysis, integration |
| Kanu Bhadarka (202301257) | Phone acquisition workflow, camera calibration, dataset management |
| Meet Barasara (202301176) | ArUco detection and mapping, visualisation and UI, evaluation and report |
