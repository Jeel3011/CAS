"""Batch pose-graph / bundle smoothing over the whole run (M6: loop closure).

    min_{X_k, L_i}  Σ_k ||r_odo(X_k, X_k+1)||²_Σk + Σ_(k,i) ρ(||r_marker(X_k, L_i, z_ki)||²_Λ) + Σ_k ||r_grav(X_k)||²

* X_k  — body pose at node k (a subsampled set of frames)
* L_i  — pose of non-anchored marker i (anchored markers are fixed: they fix the gauge)
* r_odo  — relative motion predicted by the EKF *before* any marker correction at each
  frame (IMU + VO only, so filter "jumps" are not baked into the odometry)
* r_marker — reprojection error of the 4 marker corners (Huber robust loss)
* r_grav — keeps roll/pitch at the IMU-observed gravity direction

Unlike the filter, the smoother corrects *past* poses when a marker is re-observed
after a gap (loop closure), so the whole loop is straightened, not just the end.
Solved with scipy.optimize.least_squares (TRF, sparse finite-difference Jacobian).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from src.utils.transforms import invert_T, se3_boxplus


@dataclass
class PoseGraphResult:
    node_frames: np.ndarray
    T_wb_nodes: np.ndarray
    landmarks: dict[int, np.ndarray]
    cost_before: float
    cost_after: float
    n_marker_factors: int
    marker_rms_px_before: float
    marker_rms_px_after: float
    nfev: int


def _exp(v):
    return Rotation.from_rotvec(v).as_matrix()


def _log(Rm):
    return Rotation.from_matrix(Rm).as_rotvec()


def optimize(frames: np.ndarray, T_wb0: np.ndarray, odo_rel: np.ndarray, detections, anchors: dict[int, np.ndarray],
             landmarks0: dict[int, np.ndarray], K: np.ndarray, dist: np.ndarray, T_bc: np.ndarray, marker_length: float,
             pixel_sigma: float = 2.0, max_marker_dist: float = 5.0, max_nfev: int = 100,
             huber_k: float = 3.0, odo_sigma_t: np.ndarray | None = None) -> PoseGraphResult:
    """frames: node frame indices; T_wb0: (N,4,4) initial body poses; odo_rel: (N-1,4,4) measured X_k^-1 X_k+1;
    odo_sigma_t: optional (N-1,) translation std of each odometry factor."""
    N = len(frames)
    lm_ids = sorted(k for k in landmarks0 if k not in anchors)
    lm_col = {mid: N * 6 + 6 * j for j, mid in enumerate(lm_ids)}
    n_var = 6 * N + 6 * len(lm_ids)
    h = marker_length / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)

    # ---- marker observations at node frames
    obs_node, obs_mid, obs_z = [], [], []
    for n, f in enumerate(frames):
        for d in detections[f]:
            if d.marker_id not in anchors and d.marker_id not in lm_col:
                continue
            if np.linalg.norm(d.T_cam_marker[:3, 3]) > max_marker_dist or d.reprojection_error_px > 3.0:
                continue
            z = cv2.undistortPoints(d.corners_px.reshape(-1, 1, 2).astype(np.float64), K, dist, P=K).reshape(-1)
            obs_node.append(n); obs_mid.append(d.marker_id); obs_z.append(z)
    obs_node = np.array(obs_node, int)
    obs_z = np.array(obs_z).reshape(-1, 8)
    M = len(obs_node)

    # ---- odometry weights
    dt_odo = odo_rel[:, :3, 3]
    ang_odo = np.linalg.norm(_log(odo_rel[:, :3, :3]), axis=1) if N > 1 else np.zeros(0)
    sig_t = (0.003 + 0.02 * np.linalg.norm(dt_odo, axis=1))[:, None]
    if odo_sigma_t is not None:  # per-interval uncertainty from the filter (velocity σ · Δt)
        sig_t = np.hypot(sig_t, np.asarray(odo_sigma_t, float)[:, None])
    sig_r = (np.deg2rad(0.05) + 0.01 * ang_odo)[:, None]
    up0 = np.einsum("nji,j->ni", T_wb0[:, :3, :3], np.array([0, 0, 1.0]))  # R^T e_z
    sig_g = 0.02

    R_bc, t_bc = T_bc[:3, :3], T_bc[:3, 3]
    Kf = K[:2, :2]
    Kc = K[:2, 2]
    anchor_T = {k: v for k, v in anchors.items()}

    def unpack(x):
        d = x[:6 * N].reshape(N, 6)
        p = T_wb0[:, :3, 3] + d[:, :3]
        R = T_wb0[:, :3, :3] @ _exp(d[:, 3:])
        L = {mid: se3_boxplus(landmarks0[mid], x[c:c + 6]) for mid, c in lm_col.items()}
        return p, R, L

    def residuals(x, robust=True):
        p, R, L = unpack(x)
        res = []
        if N > 1:
            Ri_T = np.transpose(R[:-1], (0, 2, 1))
            rel_t = np.einsum("nij,nj->ni", Ri_T, p[1:] - p[:-1])
            rel_R = Ri_T @ R[1:]
            r_t = (rel_t - dt_odo) / sig_t
            r_r = _log(np.transpose(odo_rel[:, :3, :3], (0, 2, 1)) @ rel_R) / sig_r
            res += [r_t.ravel(), r_r.ravel()]
        up = np.einsum("nji,j->ni", R, np.array([0, 0, 1.0]))
        res.append(((up - up0) / sig_g).ravel())
        if M:
            T_m = np.array([anchor_T[m] if m in anchor_T else L[m] for m in obs_mid])
            Xw = np.einsum("mij,kj->mki", T_m[:, :3, :3], obj) + T_m[:, None, :3, 3]
            Rn = R[obs_node]
            R_wc = Rn @ R_bc
            p_wc = p[obs_node] + Rn @ t_bc
            Xc = np.einsum("mji,mkj->mki", R_wc, Xw - p_wc[:, None, :])
            z = np.clip(Xc[..., 2:3], 0.05, None)
            uv = (Xc[..., :2] / z) @ Kf.T + Kc
            r = ((obs_z - uv.reshape(M, 8)) / pixel_sigma).ravel()
            if robust:
                # Huber on marker factors only (as an equivalent squared residual) so that a
                # genuine loop-closure correction in the odometry chain is not down-weighted.
                a = np.abs(r)
                big = a > huber_k
                r = np.where(big, np.sign(r) * np.sqrt(np.maximum(2 * huber_k * a - huber_k**2, 0.0)), r)
            res.append(r)
        return np.concatenate(res)

    # ---- sparsity pattern
    S_rows = 0
    sp_entries = []
    if N > 1:
        for k in range(N - 1):  # translation block
            for a in range(3):
                sp_entries.append((S_rows + 3 * k + a, list(range(6 * k, 6 * k + 12))))
        S_rows += 3 * (N - 1)
        for k in range(N - 1):  # rotation block
            for a in range(3):
                sp_entries.append((S_rows + 3 * k + a, list(range(6 * k + 3, 6 * k + 6)) + list(range(6 * k + 9, 6 * k + 12))))
        S_rows += 3 * (N - 1)
    for k in range(N):
        for a in range(3):
            sp_entries.append((S_rows + 3 * k + a, list(range(6 * k + 3, 6 * k + 6))))
    S_rows += 3 * N
    for m in range(M):
        cols = list(range(6 * obs_node[m], 6 * obs_node[m] + 6))
        if obs_mid[m] in lm_col:
            c = lm_col[obs_mid[m]]
            cols += list(range(c, c + 6))
        for a in range(8):
            sp_entries.append((S_rows + 8 * m + a, cols))
    S_rows += 8 * M
    S = lil_matrix((S_rows, n_var), dtype=int)
    for r, cols in sp_entries:
        S[r, cols] = 1

    x0 = np.zeros(n_var)
    r0 = residuals(x0, robust=False)
    off = S_rows - 8 * M

    def marker_rms(r):
        return float(np.sqrt(np.mean((r[off:] * pixel_sigma) ** 2))) if M else float("nan")

    sol = least_squares(residuals, x0, jac_sparsity=S.tocsr(), method="trf", loss="linear",
                        max_nfev=max_nfev, x_scale=1.0, verbose=0)
    p, R, L = unpack(sol.x)
    T = np.tile(np.eye(4), (N, 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = p
    landmarks = {k: v.copy() for k, v in anchors.items()}
    landmarks.update(L)
    r1 = residuals(sol.x, robust=False)
    return PoseGraphResult(frames, T, landmarks, float(0.5 * r0 @ r0), float(0.5 * r1 @ r1), M,
                           marker_rms(r0), marker_rms(r1), int(sol.nfev))


def relative_poses(T: np.ndarray) -> np.ndarray:
    return np.array([invert_T(a) @ b for a, b in zip(T[:-1], T[1:])])
