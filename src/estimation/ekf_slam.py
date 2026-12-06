"""Error-state EKF for visual–inertial SLAM with ArUco landmarks.

Nominal state
    p, v ∈ R³ (body/IMU in world), R_WB ∈ SO(3), b_a, b_g ∈ R³
    + one stochastic clone (p, R) of the body pose at the last VO keyframe
    + one SE(3) pose per mapped (non-anchored) ArUco marker.

Error state (right/local rotation perturbation, R = R̂·Exp(δθ))
    δx = [δp δv δθ δb_a δb_g | δp_c δθ_c | δp_L1 δθ_L1 | ...]   (15 + 6 + 6·N_L)

Propagation: strapdown integration of accelerometer + gyroscope
    a_W = R (f − b_a) + g,   p ← p + v dt + ½ a_W dt²,   v ← v + a_W dt,   R ← R Exp((ω − b_g) dt)

Measurements (all residuals r = z ⊖ h(x); Jacobians by central finite differences
on the error state, which keeps the implementation compact and verifiable):
  * ArUco corners: 8-D reprojection of the 4 marker corners (tightly coupled,
    pixel noise) — the handout's ^W T_Ck = ^W T_Mi (^Ck T_Mi)^-1 constraint.
  * VO keyframe: relative rotation R_c2c1 (3-D) and unit translation direction
    (2-D, scale-free) between the clone and the current pose.
  * ZUPT: v = 0 when the IMU indicates the phone is stationary.

Markers: anchored markers (surveyed) are fixed; every other marker is initialised
on first sight as ^W T_Mi = ^W T_Ck ^Ck T_Mi (with Jacobian-propagated covariance)
and refined by every later sighting. Re-observing a marker after a gap is a loop
closure: the cross-covariances pull the current pose back onto the map.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.estimation.visual_odometry import translation_direction_known_rotation
from src.utils.transforms import invert_T, make_T, se3_boxplus, skew, so3_exp, so3_log, wall_marker_rotation

GRAVITY = np.array([0.0, 0.0, -9.81])
IP, IV, ITH, IBA, IBG = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15)
POSE_IDX = np.r_[0:3, 6:9]
CLONE = 15
N_CORE = 21


@dataclass
class EKFConfig:
    acc_noise: float = 0.10        # m/s²/√Hz (inflated: hand-held walking vibration, unmodelled lever arm)
    gyro_noise: float = 0.005      # rad/s/√Hz
    acc_bias_rw: float = 0.003     # m/s³/√Hz
    gyro_bias_rw: float = 0.0003   # rad/s²/√Hz
    pixel_sigma: float = 2.0       # px, ArUco corner noise
    vo_rot_sigma_deg: float = 1.0
    vo_dir_sigma_deg: float = 4.0
    zupt_sigma: float = 0.03       # m/s
    use_markers: bool = True       # use marker measurements after initialisation
    map_new_markers: bool = True   # SLAM: add unseen markers to the state
    use_vo: bool = True
    vo_use_rotation: bool = False  # gyro is far better than 5-point VO rotation over a keyframe
    vo_dir_floor_deg: float = 0.5
    use_zupt: bool = True
    marker_gate_chi2: float = 60.0
    reloc_after_rejections: int = 6
    min_marker_px: float = 16.0    # ignore markers whose side is smaller than this (px)
    max_marker_dist: float = 5.0
    loop_gap_s: float = 3.0        # a re-sighting after this long counts as a loop closure
    # Pedestrian motion constraint (state-constraint projection, applied only when violated):
    # a hand-held phone carried by a walking person moves < ~1.5 m/s horizontally and < ~0.3 m/s
    # vertically. Monocular VO only gives the *direction* of motion, so without markers the speed
    # is set by double-integrating a consumer accelerometer and runs away; this bounds it without
    # biasing normal walking (inactive below the limits).
    use_speed_limit: bool = True
    max_speed_h: float = 1.5       # m/s
    max_speed_v: float = 0.3       # m/s
    speed_limit_sigma: float = 0.1 # m/s
    # Pedestrian velocity prior (Ornstein–Uhlenbeck-style): with no marker or VO information the
    # velocity relaxes toward 0 with time constant tau, i.e. v ~ N(0, sigma²) on a time scale of
    # tau. Equivalent to a zero-velocity pseudo-measurement with noise sigma·sqrt(tau/dt) per step.
    use_speed_prior: bool = True
    speed_prior_sigma: float = 0.7  # m/s, typical hand-held walking speed spread
    speed_prior_tau: float = 2.0    # s


@dataclass
class LoopEvent:
    t: float
    marker_id: int
    gap_s: float
    error_before_m: float
    error_after_m: float


class EKFSlam:
    def __init__(self, K: np.ndarray, dist: np.ndarray, T_bc: np.ndarray, marker_length: float,
                 cfg: EKFConfig | None = None, anchors: dict[int, np.ndarray] | None = None) -> None:
        self.K, self.dist = np.asarray(K, float), np.asarray(dist, float)
        self.T_bc = T_bc.copy()
        self.R_bc, self.t_bc = T_bc[:3, :3], T_bc[:3, 3]
        self.cfg = cfg or EKFConfig()
        h = marker_length / 2.0
        self.obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
        self.anchors: dict[int, np.ndarray] = {int(k): v.copy() for k, v in (anchors or {}).items()}
        self.lm_T: dict[int, np.ndarray] = {}
        self.lm_idx: dict[int, int] = {}
        self.initialized = False
        self.t = 0.0
        self.p = np.zeros(3); self.v = np.zeros(3); self.R = np.eye(3)
        self.ba = np.zeros(3); self.bg = np.zeros(3)
        self.cp = np.zeros(3); self.cR = np.eye(3); self.clone_frame: int | None = None
        self.P = np.eye(N_CORE) * 1e-6
        self.last_seen: dict[int, float] = {}
        self.loop_events: list[LoopEvent] = []
        self.reloc_events: list[float] = []
        self._rejections = 0
        self.stats = dict(marker_updates=0, marker_rejected=0, vo_updates=0, vo_rejected=0, zupt=0, landmarks_added=0)

    # ------------------------------------------------------------------ geometry helpers
    def T_wb(self) -> np.ndarray:
        return make_T(self.R, self.p)

    def T_wc(self) -> np.ndarray:
        return self.T_wb() @ self.T_bc

    def marker_pose(self, mid: int) -> np.ndarray | None:
        if mid in self.anchors:
            return self.anchors[mid]
        return self.lm_T.get(mid)

    def landmark_map(self) -> dict[int, np.ndarray]:
        out = {k: v.copy() for k, v in self.anchors.items()}
        out.update({k: v.copy() for k, v in self.lm_T.items()})
        return out

    def _project(self, p, R, T_wm) -> np.ndarray | None:
        Xw = self.obj @ T_wm[:3, :3].T + T_wm[:3, 3]
        R_wc = R @ self.R_bc
        p_wc = p + R @ self.t_bc
        Xc = (Xw - p_wc) @ R_wc
        if np.any(Xc[:, 2] < 0.05):
            return None
        uv = Xc[:, :2] / Xc[:, 2:3]
        return (uv @ self.K[:2, :2].T + self.K[:2, 2]).reshape(-1)

    def undistort(self, corners_px: np.ndarray) -> np.ndarray:
        return cv2.undistortPoints(corners_px.reshape(-1, 1, 2).astype(np.float64), self.K, self.dist,
                                   P=self.K).reshape(-1, 2)

    # ------------------------------------------------------------------ initialisation
    def reference_camera_pose(self, detections):
        """Camera pose from the best visible anchored marker (None if none is visible)."""
        good = [d for d in detections if self._usable(d) and d.marker_id in self.anchors]
        if not good:
            return None
        ref = max(good, key=_area)
        return self.anchors[ref.marker_id] @ invert_T(ref.T_cam_marker)

    def initialize(self, t: float, detections, frame_idx: int, f_mean: np.ndarray | None,
                   stationary: bool, gyro_bias: np.ndarray | None, v_init: np.ndarray | None = None) -> bool:
        good = [d for d in detections if self._usable(d)]
        if not good:
            return False
        known = [d for d in good if d.marker_id in self.anchors]
        if known:
            ref = max(known, key=_area)
        elif not self.anchors:
            # Bootstrap: first marker seen defines the world (origin at its centre, Z up,
            # X along its outward normal).
            ref = max(good, key=_area)
            self.anchors[ref.marker_id] = make_T(wall_marker_rotation(0.0), np.zeros(3))
        else:
            return False
        T_wc = self.anchors[ref.marker_id] @ invert_T(ref.T_cam_marker)
        T_wb = T_wc @ invert_T(self.T_bc)
        R = T_wb[:3, :3]
        if f_mean is not None:
            # Refine roll/pitch with gravity: body 'up' (accelerometer) must map to world +Z.
            up_w = R @ (f_mean / np.linalg.norm(f_mean))
            axis = np.cross(up_w, [0, 0, 1.0])
            ang = np.arctan2(np.linalg.norm(axis), up_w[2])
            if np.linalg.norm(axis) > 1e-9:
                R = so3_exp(axis / np.linalg.norm(axis) * ang) @ R
        self.R, self.p = R, T_wb[:3, 3]
        self.v = np.zeros(3) if v_init is None else np.asarray(v_init, float).copy()
        if gyro_bias is not None:
            self.bg = gyro_bias.copy()
        self.t = t
        sig_v = 0.05 if stationary else (0.15 if v_init is not None else 0.5)
        sig = np.r_[[0.03] * 3, [sig_v] * 3, np.deg2rad([1.5, 1.5, 3.0]),
                    [0.08] * 3, [0.005 if gyro_bias is not None else 0.02] * 3]
        self.P = np.zeros((N_CORE, N_CORE))
        self.P[:15, :15] = np.diag(sig**2)
        self.initialized = True
        self._reclone(frame_idx)
        for d in good:
            self.last_seen[d.marker_id] = t
        if self.cfg.map_new_markers:
            for d in good:
                if self.marker_pose(d.marker_id) is None:
                    self._add_landmark(d)
        return True

    # ------------------------------------------------------------------ propagation
    def propagate(self, acc: np.ndarray, gyr: np.ndarray, dt: float) -> None:
        if dt <= 0:
            return
        f = acc - self.ba
        w = gyr - self.bg
        a_w = self.R @ f + GRAVITY
        F = np.eye(15)
        F[IP, IV] = np.eye(3) * dt
        F[IV, ITH] = -self.R @ skew(f) * dt
        F[IV, IBA] = -self.R * dt
        F[ITH, ITH] = so3_exp(w * dt).T
        F[ITH, IBG] = -np.eye(3) * dt
        c = self.cfg
        Q = np.zeros(15)
        Q[IV] = c.acc_noise**2 * dt
        Q[ITH] = c.gyro_noise**2 * dt
        Q[IBA] = c.acc_bias_rw**2 * dt
        Q[IBG] = c.gyro_bias_rw**2 * dt
        self.p = self.p + self.v * dt + 0.5 * a_w * dt * dt
        self.v = self.v + a_w * dt
        self.R = self.R @ so3_exp(w * dt)
        P = self.P
        P[:15, :15] = F @ P[:15, :15] @ F.T + np.diag(Q)
        P[:15, 15:] = F @ P[:15, 15:]
        P[15:, :15] = P[:15, 15:].T
        self.t += dt

    # ------------------------------------------------------------------ generic update
    def _update(self, fn, idx: np.ndarray, sigma: np.ndarray, gate: float | None) -> tuple[bool, float]:
        """EKF update with residual fn(dx_sub) = z ⊖ h(x ⊞ dx); numeric Jacobian on `idx`."""
        r0 = fn(np.zeros(len(idx)))
        if r0 is None:
            return False, np.inf
        eps = 1e-6
        J = np.zeros((len(r0), len(idx)))
        for j in range(len(idx)):
            e = np.zeros(len(idx)); e[j] = eps
            rp, rm = fn(e), fn(-e)
            if rp is None or rm is None:
                return False, np.inf
            J[:, j] = (rp - rm) / (2 * eps)
        H = -J
        Rn = np.diag(np.asarray(sigma, float) ** 2)
        P_ii = self.P[np.ix_(idx, idx)]
        S = H @ P_ii @ H.T + Rn
        Sinv = np.linalg.inv(S)
        d2 = float(r0 @ Sinv @ r0)
        if gate is not None and d2 > gate:
            return False, d2
        PHt = self.P[:, idx] @ H.T
        Kg = PHt @ Sinv
        dx = Kg @ r0
        self.P = self.P - Kg @ (H @ self.P[idx, :])
        self.P = 0.5 * (self.P + self.P.T)
        self._inject(dx)
        return True, d2

    def _inject(self, dx: np.ndarray) -> None:
        self.p += dx[IP]; self.v += dx[IV]; self.R = self.R @ so3_exp(dx[ITH])
        self.ba += dx[IBA]; self.bg += dx[IBG]
        self.cp += dx[15:18]; self.cR = self.cR @ so3_exp(dx[18:21])
        for mid, i in self.lm_idx.items():
            self.lm_T[mid] = se3_boxplus(self.lm_T[mid], dx[i:i + 6])

    # ------------------------------------------------------------------ markers
    def _usable(self, d) -> bool:
        side = np.mean(np.linalg.norm(np.roll(d.corners_px, -1, axis=0) - d.corners_px, axis=1))
        dist = np.linalg.norm(d.T_cam_marker[:3, 3])
        return side >= self.cfg.min_marker_px and dist <= self.cfg.max_marker_dist and d.reprojection_error_px < 3.0

    def _marker_residual_fn(self, mid: int, z: np.ndarray):
        lm = mid in self.lm_idx
        T0 = self.marker_pose(mid)

        def fn(d):
            p = self.p + d[0:3]
            R = self.R @ so3_exp(d[3:6])
            T = se3_boxplus(T0, d[6:12]) if lm else T0
            proj = self._project(p, R, T)
            return None if proj is None else z - proj

        idx = POSE_IDX if not lm else np.r_[POSE_IDX, np.arange(self.lm_idx[mid], self.lm_idx[mid] + 6)]
        return fn, idx

    def marker_implied_cam_position(self, d) -> np.ndarray | None:
        T = self.marker_pose(d.marker_id)
        return None if T is None else (T @ invert_T(d.T_cam_marker))[:3, 3]

    def update_markers(self, detections) -> int:
        if not self.cfg.use_markers:
            return 0
        used = 0
        known = [d for d in detections if self._usable(d) and self.marker_pose(d.marker_id) is not None]
        n_rejected = 0
        for d in sorted(known, key=lambda d: -_area(d)):
            z = self.undistort(d.corners_px).reshape(-1)
            gap = self.t - self.last_seen.get(d.marker_id, self.t)
            before = None
            if gap >= self.cfg.loop_gap_s:
                mp = self.marker_implied_cam_position(d)
                before = float(np.linalg.norm(self.T_wc()[:3, 3] - mp))
            fn, idx = self._marker_residual_fn(d.marker_id, z)
            ok, _ = self._update(fn, idx, np.full(8, self.cfg.pixel_sigma), self.cfg.marker_gate_chi2)
            if ok:
                used += 1
                self.stats["marker_updates"] += 1
                if before is not None:
                    mp = self.marker_implied_cam_position(d)
                    after = float(np.linalg.norm(self.T_wc()[:3, 3] - mp))
                    self.loop_events.append(LoopEvent(self.t, d.marker_id, gap, before, after))
                self.last_seen[d.marker_id] = self.t
            else:
                n_rejected += 1
                self.stats["marker_rejected"] += 1
        if known and used == 0:
            self._rejections += 1
            if self._rejections >= self.cfg.reloc_after_rejections:
                self._relocalize(max(known, key=_area))
        elif used:
            self._rejections = 0
        if self.cfg.map_new_markers:
            for d in detections:
                if self._usable(d) and self.marker_pose(d.marker_id) is None:
                    self._add_landmark(d)
                    self.last_seen[d.marker_id] = self.t
        return used

    def _relocalize(self, d) -> None:
        """Filter disagrees with the map for several frames: reset the pose from the marker."""
        T_wb = self.marker_pose(d.marker_id) @ invert_T(d.T_cam_marker) @ invert_T(self.T_bc)
        self.p, self.R = T_wb[:3, 3], T_wb[:3, :3]
        self.P[:9, :] = 0.0
        self.P[:, :9] = 0.0
        self.P[np.arange(9), np.arange(9)] = np.r_[[0.05**2] * 3, [0.5**2] * 3, np.deg2rad([2, 2, 4]) ** 2]
        self.reloc_events.append(self.t)
        self._rejections = 0
        self.clone_frame = None  # break the VO chain

    def _add_landmark(self, d) -> None:
        T_cm = d.T_cam_marker

        def lm_of(dpose):
            p = self.p + dpose[0:3]
            R = self.R @ so3_exp(dpose[3:6])
            return make_T(R, p) @ self.T_bc @ T_cm

        T0 = lm_of(np.zeros(6))
        eps = 1e-6
        J = np.zeros((6, 6))
        for j in range(6):
            e = np.zeros(6); e[j] = eps
            Tp, Tm = lm_of(e), lm_of(-e)
            J[:3, j] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps)
            J[3:, j] = (so3_log(T0[:3, :3].T @ Tp[:3, :3]) - so3_log(T0[:3, :3].T @ Tm[:3, :3])) / (2 * eps)
        dist = np.linalg.norm(T_cm[:3, 3])
        R_wc = self.R @ self.R_bc
        s_pos = 0.02 + 0.03 * dist
        Rn = np.zeros((6, 6))
        Rn[:3, :3] = R_wc @ np.diag([s_pos, s_pos, 2 * s_pos]) ** 2 @ R_wc.T
        Rn[3:, 3:] = np.eye(3) * np.deg2rad(8.0) ** 2
        n = self.P.shape[0]
        Jf = np.zeros((6, n))
        Jf[:, POSE_IDX] = J
        P_new = np.zeros((n + 6, n + 6))
        P_new[:n, :n] = self.P
        P_new[n:, :n] = Jf @ self.P
        P_new[:n, n:] = P_new[n:, :n].T
        P_new[n:, n:] = Jf @ self.P @ Jf.T + Rn
        self.P = P_new
        self.lm_idx[d.marker_id] = n
        self.lm_T[d.marker_id] = T0
        self.stats["landmarks_added"] += 1

    # ------------------------------------------------------------------ VO
    def update_vo(self, kf) -> bool:
        """Relative-motion update between the clone (previous keyframe) and the current pose.

        Translation direction is solved from the KLT tracks with the rotation taken from
        the filter (gyro-propagated): see translation_direction_known_rotation().
        """
        ok = False
        c = self.cfg
        if c.use_vo and self.clone_frame == kf.prev_frame_idx and kf.x1 is not None:
            idx = np.r_[POSE_IDX, np.arange(15, 21)]
            R_pred = (self.R @ self.R_bc).T @ (self.cR @ self.R_bc)
            if c.vo_use_rotation and kf.ok:
                def fn_rot(d):
                    R = self.R @ so3_exp(d[3:6])
                    cR = self.cR @ so3_exp(d[9:12])
                    return so3_log(((R @ self.R_bc).T @ (cR @ self.R_bc)).T @ kf.R_c2c1)

                ok, _ = self._update(fn_rot, idx, np.full(3, np.deg2rad(c.vo_rot_sigma_deg)), 30.0)
            dm, n_inl, par = translation_direction_known_rotation(kf.x1, kf.x2, R_pred, self.K[0, 0])
            disp = np.linalg.norm((self.p + self.R @ self.t_bc) - (self.cp + self.cR @ self.t_bc))
            if dm is not None and disp > 0.02:
                a = np.cross(dm, [0, 0, 1.0] if abs(dm[2]) < 0.9 else [1.0, 0, 0])
                e1 = a / np.linalg.norm(a)
                e2 = np.cross(dm, e1)
                P = self.P
                P_rel = P[6:9, 6:9] + P[18:21, 18:21] - P[6:9, 18:21] - P[18:21, 6:9]
                s_rot = float(np.sqrt(max(np.trace(P_rel), 0.0) / 3.0))
                sig_d = float(np.hypot(np.deg2rad(c.vo_dir_floor_deg), 1.5 * s_rot / np.deg2rad(max(par, 0.1))))
                sig_d = min(sig_d, np.deg2rad(30.0))

                def fn_dir(d):
                    p, R = self.p + d[0:3], self.R @ so3_exp(d[3:6])
                    cp, cR = self.cp + d[6:9], self.cR @ so3_exp(d[9:12])
                    delta = (p + R @ self.t_bc) - (cp + cR @ self.t_bc)
                    dp = (cR @ self.R_bc).T @ delta
                    dp = dp / (np.linalg.norm(dp) + 1e-12)
                    return -np.array([e1 @ dp, e2 @ dp])

                ok2, _ = self._update(fn_dir, idx, np.full(2, sig_d), 16.0)
                ok = ok or ok2
            self.stats["vo_updates" if ok else "vo_rejected"] += 1
        self._reclone(kf.frame_idx)
        return ok

    def _reclone(self, frame_idx: int) -> None:
        self.cp, self.cR = self.p.copy(), self.R.copy()
        P = self.P
        src = POSE_IDX
        dst = np.arange(15, 21)
        P[dst, :] = P[src, :]
        P[:, dst] = P[:, src]
        P[np.ix_(dst, dst)] = P[np.ix_(src, src)]
        self.clone_frame = frame_idx

    # ------------------------------------------------------------------ ZUPT
    def update_zupt(self) -> bool:
        if not self.cfg.use_zupt:
            return False
        ok, _ = self._update(lambda d: -(self.v + d), np.arange(3, 6), np.full(3, self.cfg.zupt_sigma), 50.0)
        self.stats["zupt"] += int(ok)
        return ok

    def update_speed_prior(self, dt: float) -> bool:
        c = self.cfg
        if not c.use_speed_prior or dt <= 0:
            return False
        sig = c.speed_prior_sigma * np.sqrt(c.speed_prior_tau / dt)
        ok, _ = self._update(lambda d: -(self.v + d), np.arange(3, 6), np.full(3, sig), None)
        return ok

    def update_speed_limit(self) -> bool:
        c = self.cfg
        if not c.use_speed_limit:
            return False
        z = self.v.copy()
        vh = float(np.linalg.norm(self.v[:2]))
        if vh > c.max_speed_h:
            z[:2] *= c.max_speed_h / vh
        if abs(self.v[2]) > c.max_speed_v:
            z[2] = np.sign(self.v[2]) * c.max_speed_v
        if np.allclose(z, self.v):
            return False
        ok, _ = self._update(lambda d: z - (self.v + d), np.arange(3, 6), np.full(3, c.speed_limit_sigma), None)
        self.stats["speed_limit"] = self.stats.get("speed_limit", 0) + int(ok)
        return ok

    def position_sigma(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.P)[IP], 0, None))


def _area(d) -> float:
    c = d.corners_px
    return 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], 1)) - np.dot(c[:, 1], np.roll(c[:, 0], 1)))
