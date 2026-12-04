"""Unit + integration tests for the estimation stack.   python -m pytest tests/ -q"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.calibration.cam_imu_calibration import calibrate_cam_imu
from src.calibration.camera_calibration import Intrinsics
from src.detection.aruco_detector import ArucoDetector
from src.estimation.ekf_slam import EKFSlam
from src.estimation.pose_graph import optimize, relative_poses
from src.estimation.visual_odometry import VOKeyframe, translation_direction_known_rotation
from src.evaluation.metrics import umeyama_se3
from src.mapping.landmark_map import marker_gt_poses
from src.utils.transforms import (CAM_IMU_PRESETS, invert_T, make_T, pose_error, snap_to_axis_rotation, so3_exp,
                                  wall_marker_rotation)

ROOT = Path(__file__).resolve().parents[1]


def test_wall_marker_rotation_is_proper_and_faces_normal():
    for yaw in (0, 90, 180, 270, 33):
        R = wall_marker_rotation(yaw)
        assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
        n = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0])
        assert np.allclose(R[:, 2], n)          # z = outward normal
        assert np.allclose(R[:, 1], [0, 0, 1])  # y = world up


def test_cam_imu_presets_are_rotations():
    for R in CAM_IMU_PRESETS.values():
        assert np.isclose(np.linalg.det(R), 1)
        M, ang = snap_to_axis_rotation(R @ so3_exp([0.02, -0.01, 0.03]))
        assert np.allclose(M, R) and ang < 3


def test_marker_convention_end_to_end():
    """Render a marker, detect it, and recover the true camera pose through marker_gt.yaml."""
    from src.acquisition.synthetic import SCENARIOS, Renderer, Trajectory

    K = np.array([[700.0, 0, 480], [0, 700.0, 270], [0, 0, 1]])
    r = Renderer(K, 960, 540)
    gt = marker_gt_poses({"markers": r.marker_gt})
    det = ArucoDetector(Intrinsics(960, 540, K.tolist(), [0] * 5, 0), 0.15)
    tr = Trajectory(**{k: SCENARIOS["loop"][k] for k in ["waypoints", "speed", "still_start", "still_end"]})
    p, Rw = tr.pose(np.array([3.0]))
    T = make_T(Rw[0], p[0])
    dets = det.detect_frame(cv2.cvtColor(r.render(T).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    assert dets, "marker not detected"
    t_err, r_err = pose_error(gt[dets[0].marker_id] @ invert_T(dets[0].T_cam_marker), T)
    assert t_err < 0.03 and r_err < 1.5


def test_translation_direction_known_rotation():
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-2, 2, 200), rng.uniform(-1, 1, 200), rng.uniform(2, 4, 200)]  # points in cam1
    R = so3_exp([0.02, -0.05, 0.01])
    d_true = np.array([0.8, 0.1, 0.3]); d_true /= np.linalg.norm(d_true)
    t = -R @ (0.1 * d_true)                       # x2 = R x1 + t,  centre2 in cam1 = 0.1 d
    X2 = X @ R.T + t
    x1, x2 = X[:, :2] / X[:, 2:], X2[:, :2] / X2[:, 2:]
    x2[:20] += 0.05                               # outliers
    x2 += rng.normal(scale=0.5 / 700, size=x2.shape)
    d, n, par = translation_direction_known_rotation(x1, x2, R, 700.0)
    assert d is not None and np.degrees(np.arccos(d @ d_true)) < 1.5


def test_ekf_stationary_stays_put():
    ekf = EKFSlam(np.eye(3), np.zeros(5), np.eye(4), 0.15)
    ekf.initialized = True
    ekf.P[:15, :15] = np.eye(15) * 1e-4
    for _ in range(500):                          # 5 s of a level, still phone
        ekf.propagate(np.array([0, 0, 9.81]), np.zeros(3), 0.01)
        ekf.update_zupt()
    assert np.linalg.norm(ekf.p) < 0.01 and np.linalg.norm(ekf.v) < 0.01


def test_synthetic_imu_is_consistent_with_trajectory():
    from src.acquisition.synthetic import SCENARIOS, Trajectory, synth_imu

    tr = Trajectory(**{k: SCENARIOS["loop"][k] for k in ["waypoints", "speed", "still_start", "still_end"]})
    Rbc = CAM_IMU_PRESETS["landscape_left"]
    t, acc, gyr, _ = synth_imu(tr, Rbc, 100.0, np.random.default_rng(0), noise_scale=0.0)
    _, Rwc = tr.pose(t)
    Rwb = Rwc @ Rbc.T
    v = np.zeros(3)
    for i in range(1, len(t)):
        v = v + (Rwb[i - 1] @ acc[i - 1] + np.array([0, 0, -9.81])) * 0.01
    p0, _ = tr.pose(np.array([t[-1] - 1e-4])); p1, _ = tr.pose(np.array([t[-1] + 1e-4]))
    assert np.linalg.norm(v - (p1 - p0)[0] / 2e-4) < 0.05


def test_pose_graph_closes_loop_with_anchor():
    """Square loop with drifting odometry; the anchor is seen at start and end."""
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    T_bc = make_T(CAM_IMU_PRESETS["landscape_left"], np.zeros(3))
    anchor = make_T(wall_marker_rotation(90), [0, 0, 1.4])  # on wall y=0, facing +y
    h = 0.075
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])

    def cam_looking_at_anchor(pos):
        zc = np.array([0, -1.0, 0]); yc = np.array([0, 0, -1.0]); xc = np.cross(yc, zc)
        return make_T(np.stack([xc, yc, zc], 1), pos) @ invert_T(T_bc)  # body pose

    path = [np.array([x, 1.5, 1.4]) for x in np.linspace(0, 1, 6)] + \
           [np.array([1, y, 1.4]) for y in np.linspace(1.5, 3, 6)[1:]] + \
           [np.array([x, 3, 1.4]) for x in np.linspace(1, 0, 6)[1:]] + \
           [np.array([0, y, 1.4]) for y in np.linspace(3, 1.5, 6)[1:]]
    T_true = np.array([cam_looking_at_anchor(p) for p in path])
    odo = relative_poses(T_true)
    drift = make_T(so3_exp([0, 0, 0.01]), [0.02, 0, 0])
    T_drift = [T_true[0]]
    for Z in odo:
        T_drift.append(T_drift[-1] @ Z @ drift)
    T_drift = np.array(T_drift)

    class D:  # minimal detection
        def __init__(self, T_wb):
            T_cw = invert_T(T_wb @ T_bc)
            Xc = (obj @ anchor[:3, :3].T + anchor[:3, 3]) @ T_cw[:3, :3].T + T_cw[:3, 3]
            uv = Xc[:, :2] / Xc[:, 2:] @ K[:2, :2].T + K[:2, 2]
            self.marker_id, self.corners_px = 0, uv
            self.T_cam_marker = T_cw @ anchor
            self.reprojection_error_px = 0.1

    dets = [[D(T_true[0])]] + [[] for _ in range(len(path) - 2)] + [[D(T_true[-1])]]
    res = optimize(np.arange(len(path)), T_drift, odo, dets, {0: anchor}, {}, K, np.zeros(5), T_bc, 0.15)
    before = np.linalg.norm(T_drift[-1][:3, 3] - T_true[-1][:3, 3])
    after = np.linalg.norm(res.T_wb_nodes[-1][:3, 3] - T_true[-1][:3, 3])
    assert after < 0.25 * before


def test_cam_imu_calibration_recovers_rotation_and_offset():
    rng = np.random.default_rng(0)
    R_bc = CAM_IMU_PRESETS["landscape_left"]
    td = 0.04
    imu_t = np.arange(0, 20, 0.005)
    w_b = np.c_[0.6 * np.sin(1.3 * imu_t), 0.5 * np.sin(0.7 * imu_t + 1), 0.4 * np.cos(1.1 * imu_t)]
    from src.calibration.cam_imu_calibration import GyroIntegrator

    gi = GyroIntegrator(imu_t, w_b)
    frame_t = np.arange(0.5, 19, 1 / 30)
    kfs = []
    for i in range(0, len(frame_t) - 5, 5):
        R_b1b2 = gi.relative(np.array([frame_t[i] + td]), np.array([frame_t[i + 5] + td])).as_matrix()[0]
        R_c1c2 = R_bc.T @ R_b1b2 @ R_bc @ so3_exp(rng.normal(scale=0.002, size=3))
        kfs.append(VOKeyframe(i + 5, i, R_c1c2.T, None, 100, 100, 2.0, True))
    cal = calibrate_cam_imu(kfs, frame_t, imu_t, w_b, None)
    assert cal is not None and cal.reliable
    assert abs(cal.time_offset_s - td) < 0.005
    assert np.allclose(cal.R_bc_snapped, R_bc)


def test_video_offset_cross_correlation():
    from src.acquisition.normalize_sensor_logger import estimate_video_offset

    rng = np.random.default_rng(1)
    t_imu = np.arange(0, 40, 0.01)
    sig = np.abs(np.convolve(rng.normal(size=len(t_imu)), np.ones(30) / 30, mode="same"))
    imu = pd.DataFrame({"time_ns": (t_imu * 1e9).astype(np.int64), "gx": sig, "gy": 0 * sig, "gz": 0 * sig})
    true_off = 7.3
    frame_t = np.arange(0, 25, 1 / 30)
    motion = np.interp(frame_t + true_off, t_imu, sig) * 400
    off, corr = estimate_video_offset(frame_t, motion, imu)
    assert abs(off - true_off) < 0.05 and corr > 0.9


def test_umeyama_recovers_transform():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 3))
    R = so3_exp([0.3, -0.2, 0.5]); t = np.array([1.0, -2, 0.5])
    R2, t2 = umeyama_se3(A, A @ R.T + t)
    assert np.allclose(R2, R, atol=1e-8) and np.allclose(t2, t, atol=1e-8)


@pytest.mark.skipif(not (ROOT / "data/raw/sim_simple/video.mp4").exists(), reason="run src.acquisition.synthetic first")
def test_end_to_end_simple_path(tmp_path):
    from src.pipeline import PipelineConfig, process_run

    s = process_run(ROOT / "data/raw/sim_simple", tmp_path, None,
                    PipelineConfig(methods=("vio", "ekf_slam"), use_cache=False, save_frames_every=0))
    assert s["methods"]["ekf_slam"]["ate_rmse_m"] < 0.1
    assert s["methods"]["ekf_slam"]["ate_rmse_m"] < s["methods"]["vio"]["ate_rmse_m"]


def test_chessboard_calibration_recovers_K(tmp_path):
    from src.calibration.camera_calibration import calibrate_from_images

    sq, cols, rows = 60, 10, 7                     # 9x6 inner corners
    board = np.full(((rows + 2) * sq, (cols + 2) * sq), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                board[(r + 1) * sq:(r + 2) * sq, (c + 1) * sq:(c + 2) * sq] = 0
    K = np.array([[800.0, 0, 640], [0, 800, 360], [0, 0, 1]])
    s = 0.025 / sq                                 # metres per board pixel
    rng = np.random.default_rng(0)
    paths = []
    for i in range(14):
        R = so3_exp(rng.uniform(-0.45, 0.45, 3))
        t = np.array([rng.uniform(-0.1, 0.0), rng.uniform(-0.08, 0.0), rng.uniform(0.45, 0.7)])
        # homography board-pixel -> image for the plane z=0 (board coords in metres = pixel * s)
        H = K @ np.c_[R[:, 0] * s, R[:, 1] * s, t]
        img = cv2.warpPerspective(board, H, (1280, 720), borderValue=200)
        p = tmp_path / f"cb_{i:02d}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    intr = calibrate_from_images(paths, (9, 6), 25.0)
    assert intr.rms_reprojection_error < 0.5
    assert abs(intr.K[0][0] - 800) < 15 and abs(intr.K[0][2] - 640) < 15
