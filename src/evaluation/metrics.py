"""Quantitative evaluation (handout §9).

Trajectory metrics use the camera position p_est(k) vs ground truth p_gt(k):
    e_p(k) = || p_est(k) − p_gt(k) ||₂
ATE is the RMSE of e_p over all frames where the estimator has a pose. Because
the world frame is fixed by the anchor marker, no trajectory alignment is
needed (we also report the SE(3)-aligned ATE for reference).
"""
from __future__ import annotations

import numpy as np

from src.utils.transforms import pose_error, so3_log


def umeyama_se3(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu_s, mu_d = src.mean(0), dst.mean(0)
    H = (src - mu_s).T @ (dst - mu_d)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, mu_d - R @ mu_s


def path_length(xyz: np.ndarray) -> float:
    xyz = xyz[np.all(np.isfinite(xyz), axis=1)]
    return float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))) if len(xyz) > 1 else 0.0


def trajectory_metrics(T_est: np.ndarray, T_gt: np.ndarray, marker_visible: np.ndarray | None = None) -> dict:
    valid = np.all(np.isfinite(T_est[:, :3, 3]), axis=1)
    if valid.sum() < 2:
        return {"valid_frames": int(valid.sum())}
    pe = T_est[valid, :3, 3]
    pg = T_gt[valid, :3, 3]
    err = np.linalg.norm(pe - pg, axis=1)
    rot = np.array([pose_error(a, b)[1] for a, b in zip(T_est[valid], T_gt[valid])])
    R, t = umeyama_se3(pe, pg)
    err_al = np.linalg.norm(pe @ R.T + t - pg, axis=1)
    L = path_length(pg)
    out = {
        "valid_frames": int(valid.sum()),
        "coverage_pct": float(100 * valid.mean()),
        "ate_rmse_m": float(np.sqrt(np.mean(err**2))),
        "ate_mean_m": float(err.mean()),
        "ate_max_m": float(err.max()),
        "ate_aligned_rmse_m": float(np.sqrt(np.mean(err_al**2))),
        "rot_rmse_deg": float(np.sqrt(np.mean(rot**2))),
        "endpoint_err_m": float(err[-1]),
        "path_length_m": L,
        "drift_pct_of_path": float(100 * err[-1] / L) if L > 0 else float("nan"),
    }
    if marker_visible is not None:
        mv = marker_visible[valid]
        if (~mv).any():
            out["ate_rmse_no_marker_m"] = float(np.sqrt(np.mean(err[~mv] ** 2)))
        if mv.any():
            out["ate_rmse_marker_m"] = float(np.sqrt(np.mean(err[mv] ** 2)))
    return out


def per_frame_error(T_est: np.ndarray, T_gt: np.ndarray) -> np.ndarray:
    return np.linalg.norm(T_est[:, :3, 3] - T_gt[:, :3, 3], axis=1)


def marker_map_errors(est: dict[int, np.ndarray], gt: dict[int, np.ndarray], exclude: set[int] = frozenset()) -> dict:
    rows = {}
    for mid, T in est.items():
        if mid in exclude or mid not in gt:
            continue
        t_err = float(np.linalg.norm(T[:3, 3] - gt[mid][:3, 3]))
        r_err = float(np.rad2deg(np.linalg.norm(so3_log(gt[mid][:3, :3].T @ T[:3, :3]))))
        rows[int(mid)] = {"pos_err_m": t_err, "rot_err_deg": r_err}
    if not rows:
        return {"n": 0}
    pe = np.array([r["pos_err_m"] for r in rows.values()])
    re = np.array([r["rot_err_deg"] for r in rows.values()])
    return {"n": len(rows), "pos_rmse_m": float(np.sqrt(np.mean(pe**2))), "pos_max_m": float(pe.max()),
            "rot_rmse_deg": float(np.sqrt(np.mean(re**2))), "per_marker": rows}


def detection_stats(detections) -> dict:
    n = len(detections)
    with_det = sum(1 for d in detections if d)
    ids: dict[int, int] = {}
    reproj = []
    for dets in detections:
        for d in dets:
            ids[int(d.marker_id)] = ids.get(int(d.marker_id), 0) + 1
            reproj.append(d.reprojection_error_px)
    # longest run of frames with no detection
    longest, cur = 0, 0
    for dets in detections:
        cur = 0 if dets else cur + 1
        longest = max(longest, cur)
    return {"frames": n, "frames_with_marker": with_det, "detection_rate_pct": 100.0 * with_det / max(n, 1),
            "detections_per_id": dict(sorted(ids.items())), "unique_ids": len(ids),
            "mean_reproj_px": float(np.mean(reproj)) if reproj else float("nan"),
            "longest_gap_frames": longest}
