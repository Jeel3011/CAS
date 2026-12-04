"""Camera–IMU temporal and rotational calibration from a normal recording.

1. **Time offset** t_d (imu_time = camera_time + t_d): the rotation *angle* between
   two keyframes is the same in the camera and the IMU frame, so we search the
   t_d that best matches |Log(R_gyro(t1+t_d, t2+t_d))| to the VO rotation angle.
2. **Rotation extrinsic** R_BC: for each keyframe pair the rotation vectors satisfy
   a_B = R_BC a_C. R_BC is the Kabsch/SVD solution; because phone cameras are
   axis-aligned with the IMU we also report the nearest axis permutation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from src.utils.transforms import snap_to_axis_rotation, so3_log


# --------------------------------------------------------------------------- IMU helpers
def stationary_mask(t: np.ndarray, acc: np.ndarray, gyr: np.ndarray, win_s: float = 0.4,
                    acc_std_th: float = 0.15, gyr_th: float = 0.08) -> np.ndarray:
    rate = 1.0 / max(np.median(np.diff(t)), 1e-4)
    n = max(3, int(win_s * rate))
    a = pd.Series(np.linalg.norm(acc, axis=1)).rolling(n, center=True, min_periods=1).std().fillna(0).to_numpy()
    g = pd.Series(np.linalg.norm(gyr, axis=1)).rolling(n, center=True, min_periods=1).mean().to_numpy()
    return (a < acc_std_th) & (g < gyr_th)


def initial_still_segment(t: np.ndarray, still: np.ndarray, min_s: float = 0.5) -> slice | None:
    if not len(still) or not still[0]:
        return None
    end = np.argmax(~still) if (~still).any() else len(still)
    return slice(0, end) if t[end - 1] - t[0] >= min_s else None


class GyroIntegrator:
    """Cumulative body rotation; R_B1B2 between any two times by SLERP interpolation."""

    def __init__(self, t: np.ndarray, gyr: np.ndarray, bias: np.ndarray | None = None) -> None:
        w = gyr - (bias if bias is not None else 0.0)
        dt = np.diff(t, prepend=t[0])
        rots = [Rotation.identity()]
        for i in range(1, len(t)):
            rots.append(rots[-1] * Rotation.from_rotvec(w[i] * dt[i]))
        self.t = t
        self.slerp = Slerp(t, Rotation.concatenate(rots))

    def relative(self, t1: np.ndarray, t2: np.ndarray) -> Rotation:
        t1 = np.clip(t1, self.t[0], self.t[-1])
        t2 = np.clip(t2, self.t[0], self.t[-1])
        return self.slerp(t1).inv() * self.slerp(t2)


# --------------------------------------------------------------------------- calibration
@dataclass
class CamImuCalib:
    time_offset_s: float
    R_bc_est: np.ndarray
    R_bc_snapped: np.ndarray
    snap_angle_deg: float
    residual_deg: float
    n_pairs: int
    reliable: bool


def calibrate_cam_imu(kfs, frame_t: np.ndarray, imu_t: np.ndarray, gyr: np.ndarray, gyro_bias: np.ndarray | None,
                      search_s: float = 0.25) -> CamImuCalib | None:
    pairs = [(frame_t[k.prev_frame_idx], frame_t[k.frame_idx], so3_log(k.R_c2c1.T)) for k in kfs if k.ok]
    pairs = [p for p in pairs if np.linalg.norm(p[2]) > np.deg2rad(1.0)]
    if len(pairs) < 8:
        return None
    t1 = np.array([p[0] for p in pairs])
    t2 = np.array([p[1] for p in pairs])
    a_c = np.array([p[2] for p in pairs])
    mag_c = np.linalg.norm(a_c, axis=1)
    gi = GyroIntegrator(imu_t, gyr, gyro_bias)

    def cost(td):
        # trimmed mean: VO rotations on planar/low-texture views are occasionally wrong
        a_b = gi.relative(t1 + td, t2 + td).as_rotvec()
        e = np.sort((np.linalg.norm(a_b, axis=1) - mag_c) ** 2)
        return float(np.mean(e[: max(5, int(0.7 * len(e)))]))

    grid = np.arange(-search_s, search_s + 1e-9, 0.01)
    td = grid[int(np.argmin([cost(g) for g in grid]))]
    fine = np.arange(td - 0.01, td + 0.01 + 1e-9, 0.001)
    td = float(fine[int(np.argmin([cost(g) for g in fine]))])

    a_b = gi.relative(t1 + td, t2 + td).as_rotvec()
    keep = np.abs(np.linalg.norm(a_b, axis=1) - mag_c) < np.deg2rad(1.0)
    if keep.sum() >= 8:
        a_b, a_c = a_b[keep], a_c[keep]
    M = a_b.T @ a_c
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    res = np.linalg.norm(a_b - a_c @ R.T, axis=1)
    residual_deg = float(np.rad2deg(np.median(res)))
    snapped, ang = snap_to_axis_rotation(R)
    reliable = len(pairs) >= 15 and ang < 10.0 and residual_deg < 2.0
    return CamImuCalib(td, R, snapped, ang, residual_deg, len(pairs), reliable)
