"""SE(3) / SO(3) utilities used across the pipeline.

Conventions
-----------
* ``T_a_b`` (4x4) maps points expressed in frame b into frame a:  p_a = T_a_b @ p_b.
* Rotation perturbations are applied on the right (local / body frame):
      R = R_hat @ Exp(dtheta)
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R


# --------------------------------------------------------------------------- SO(3)
def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=float).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_exp(w: np.ndarray) -> np.ndarray:
    return R.from_rotvec(np.asarray(w, dtype=float).reshape(3)).as_matrix()


def so3_log(Rm: np.ndarray) -> np.ndarray:
    return R.from_matrix(Rm).as_rotvec()


def rvec_to_rot(rvec: np.ndarray) -> np.ndarray:
    return so3_exp(rvec)


def rot_to_rvec(rot: np.ndarray) -> np.ndarray:
    return so3_log(rot)


def orthonormalize(Rm: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(Rm)
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] *= -1
        out = u @ vt
    return out


def yaw_of(Rm: np.ndarray) -> float:
    """Heading (rad) of a rotation's forward axis projected into the XY plane."""
    return float(np.arctan2(Rm[1, 0], Rm[0, 0]))


# --------------------------------------------------------------------------- SE(3)
def make_T(rot: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def compose(*Ts: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    for T in Ts:
        out = out @ T
    return out


def se3_log(T: np.ndarray) -> np.ndarray:
    """Return 6-vector (translation, rotvec) — a 'split' log, adequate for small errors."""
    return np.concatenate([T[:3, 3], so3_log(T[:3, :3])])


def se3_boxplus(T: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Split perturbation: translation additive in parent frame, rotation on the right."""
    out = T.copy()
    out[:3, 3] = T[:3, 3] + d[:3]
    out[:3, :3] = T[:3, :3] @ so3_exp(d[3:6])
    return out


def pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> tuple[float, float]:
    """Returns (translation error in meters, rotation error in degrees)."""
    t_err = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
    dR = T_gt[:3, :3].T @ T_est[:3, :3]
    rot_err_deg = float(np.rad2deg(np.linalg.norm(so3_log(dR))))
    return t_err, rot_err_deg


def interpolate_poses(t_query: np.ndarray, t_ref: np.ndarray, T_ref: np.ndarray) -> np.ndarray:
    """Linear (translation) + SLERP (rotation) interpolation of a pose sequence."""
    from scipy.spatial.transform import Slerp

    t_query = np.clip(np.asarray(t_query, dtype=float), t_ref[0], t_ref[-1])
    pos = np.stack([np.interp(t_query, t_ref, T_ref[:, i, 3]) for i in range(3)], axis=1)
    if len(t_ref) == 1:
        rots = np.repeat(T_ref[:1, :3, :3], len(t_query), axis=0)
    else:
        slerp = Slerp(t_ref, R.from_matrix(T_ref[:, :3, :3]))
        rots = slerp(t_query).as_matrix()
    out = np.tile(np.eye(4), (len(t_query), 1, 1))
    out[:, :3, :3] = rots
    out[:, :3, 3] = pos
    return out


# --------------------------------------------------------------------------- frames
def wall_marker_rotation(yaw_deg: float) -> np.ndarray:
    """World rotation of a vertical (wall-mounted) ArUco marker.

    OpenCV ArUco marker frame: x = right (as seen by a viewer facing the marker),
    y = up, z = out of the marker face toward the viewer.
    ``yaw_deg`` is the heading of the marker's outward face normal in the world
    XY plane (world Z is up). E.g. a marker on the wall y=0 facing into the room
    (+Y) has yaw_deg = 90.
    """
    psi = np.deg2rad(yaw_deg)
    c, s = np.cos(psi), np.sin(psi)
    x_m = np.array([-s, c, 0.0])
    y_m = np.array([0.0, 0.0, 1.0])
    z_m = np.array([c, s, 0.0])
    return np.stack([x_m, y_m, z_m], axis=1)


# Camera (OpenCV: x right, y down, z forward) expressed in the Android body/IMU frame
# (x right, y up, z out of the screen when the phone is in portrait).
CAM_IMU_PRESETS: dict[str, np.ndarray] = {
    # Video frames upright with the phone held in portrait.
    "portrait": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float),
    # Phone rotated 90 deg counter-clockwise (top of phone points left): the usual landscape.
    "landscape_left": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float),
    # Phone rotated 90 deg clockwise (top of phone points right).
    "landscape_right": np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float),
}


def all_axis_rotations() -> list[np.ndarray]:
    """The 24 proper rotations that permute/sign-flip coordinate axes."""
    import itertools

    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                M[i, p] = s
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


def snap_to_axis_rotation(Rm: np.ndarray) -> tuple[np.ndarray, float]:
    """Nearest axis-aligned rotation and the angle (deg) to it."""
    best, best_ang = None, 1e9
    for M in all_axis_rotations():
        ang = float(np.rad2deg(np.linalg.norm(so3_log(M.T @ Rm))))
        if ang < best_ang:
            best, best_ang = M, ang
    return best, best_ang
