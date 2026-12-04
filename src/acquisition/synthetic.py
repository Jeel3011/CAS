"""Synthetic dataset generator: a textured room with ArUco markers on the walls,
a hand-held phone trajectory, a rendered camera video, a phone-grade IMU log and
exact ground truth.

Why: it lets every stage (detection, VO, EKF, pose graph, relocalization,
metrics) be validated against perfect ground truth, and gives a controlled
experiment to put next to the real phone recordings.

The output folder has exactly the layout of a real run (see dataset.py) plus
``gt_camera.csv`` and ``intrinsics.yaml``.

    python -m src.acquisition.synthetic --scenario loop --out data/raw/sim_loop
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from src.utils.transforms import CAM_IMU_PRESETS, so3_exp, so3_log, wall_marker_rotation

GRAVITY = np.array([0.0, 0.0, -9.81])

# Room: x in [0, W], y in [0, D], z in [0, H].  World Z is up.
ROOM_W, ROOM_D, ROOM_H = 7.0, 5.0, 3.0
PPM = 400  # texture pixels per metre
MARKER_SIZE = 0.15

# id: (wall, position along wall (m, world coordinate), height z)
MARKER_LAYOUT = {
    0: ("south", 2.0, 1.50),
    1: ("south", 3.8, 1.35),
    2: ("south", 5.4, 1.60),
    3: ("east", 1.6, 1.45),
    4: ("east", 3.4, 1.55),
    # north wall intentionally empty -> marker-loss segment
    5: ("west", 3.3, 1.40),
    6: ("west", 1.8, 1.60),
}


@dataclass
class Face:
    name: str
    origin: np.ndarray  # texture (0,0) in world
    u: np.ndarray       # texture +x direction (unit)
    v: np.ndarray       # texture +y direction (unit)
    normal: np.ndarray  # inward normal
    size: tuple[float, float]  # (Lu, Lv) metres
    yaw_deg: float | None = None  # for walls: heading of inward normal


def make_faces() -> list[Face]:
    W, D, H = ROOM_W, ROOM_D, ROOM_H
    faces = []

    def wall(name, yaw, origin, length):
        Rm = wall_marker_rotation(yaw)
        return Face(name, np.array(origin, float), Rm[:, 0], np.array([0, 0, -1.0]), Rm[:, 2], (length, H), yaw)

    faces.append(wall("south", 90.0, (W, 0, H), W))
    faces.append(wall("east", 180.0, (W, D, H), D))
    faces.append(wall("north", 270.0, (0, D, H), W))
    faces.append(wall("west", 0.0, (0, 0, H), D))
    faces.append(Face("floor", np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), (W, D)))
    faces.append(Face("ceiling", np.array([0, 0, H], float), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                      np.array([0, 0, -1.0]), (W, D)))
    return faces


def _smooth_noise(h: int, w: int, scale_px: int, rng) -> np.ndarray:
    small = rng.normal(size=(max(2, h // scale_px), max(2, w // scale_px))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def make_texture(face: Face, rng) -> np.ndarray:
    w, h = int(face.size[0] * PPM), int(face.size[1] * PPM)
    if face.name == "floor":
        tex = 120 + 25 * _smooth_noise(h, w, 12, rng)
        tile = int(0.5 * PPM)
        tex[:, ::tile] = 60
        tex[::tile, :] = 60
    elif face.name == "ceiling":
        tex = 200 + 10 * _smooth_noise(h, w, 40, rng)
        for _ in range(8):
            x, y = rng.integers(0, w - 300), rng.integers(0, h - 150)
            tex[y:y + 120, x:x + 280] = 250
    else:
        base = rng.uniform(140, 190)
        tex = base + 30 * _smooth_noise(h, w, 10, rng) + 15 * _smooth_noise(h, w, 60, rng)
        # "Posters", frames and stripes give the VO front-end corners to track.
        for _ in range(int(face.size[0] * 7)):
            pw, ph = rng.integers(40, 260), rng.integers(40, 260)
            x, y = rng.integers(0, w - pw), rng.integers(int(0.15 * h), h - ph)
            col = rng.uniform(20, 240)
            tex[y:y + ph, x:x + pw] = col + 25 * _smooth_noise(ph, pw, 8, rng)
        for _ in range(int(face.size[0] * 4)):
            x = rng.integers(0, w)
            cv2.circle(tex, (int(x), int(rng.integers(0, h))), int(rng.integers(8, 40)), float(rng.uniform(0, 255)), -1)
        tex[int(0.92 * h):, :] = 70  # skirting board
    return np.clip(tex, 0, 255).astype(np.uint8)


def place_markers(faces: list[Face], textures: dict[str, np.ndarray]) -> dict[int, dict]:
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    by_name = {f.name: f for f in faces}
    gt = {}
    msize = int(round(MARKER_SIZE * PPM))
    margin = int(0.02 * PPM)
    for mid, (wall, along, z) in MARKER_LAYOUT.items():
        f = by_name[wall]
        # world point on wall
        if wall in ("south", "north"):
            p = np.array([along, 0.0 if wall == "south" else ROOM_D, z])
        else:
            p = np.array([ROOM_W if wall == "east" else 0.0, along, z])
        a = float((p - f.origin) @ f.u)
        b = float((p - f.origin) @ f.v)
        img = cv2.aruco.generateImageMarker(aruco_dict, mid, msize)
        tex = textures[wall]
        cx, cy = int(round(a * PPM)), int(round(b * PPM))
        x0, y0 = cx - msize // 2, cy - msize // 2
        tex[y0 - margin:y0 + msize + margin, x0 - margin:x0 + msize + margin] = 255
        tex[y0:y0 + msize, x0:x0 + msize] = img
        # exact centre of the pasted marker in world
        a_c, b_c = (x0 + msize / 2) / PPM, (y0 + msize / 2) / PPM
        centre = f.origin + a_c * f.u + b_c * f.v
        gt[mid] = {"x": float(centre[0]), "y": float(centre[1]), "z": float(centre[2]), "yaw_deg": float(f.yaw_deg)}
    return gt


class Renderer:
    def __init__(self, K: np.ndarray, width: int, height: int, seed: int = 0) -> None:
        self.K, self.w, self.h = K, width, height
        rng = np.random.default_rng(seed)
        self.faces = make_faces()
        self.textures = {f.name: make_texture(f, rng) for f in self.faces}
        self.marker_gt = place_markers(self.faces, self.textures)
        u, v = np.meshgrid(np.arange(width) + 0.0, np.arange(height) + 0.0)
        rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
        self.rays_c = rays.reshape(-1, 3)

    def render(self, T_wc: np.ndarray) -> np.ndarray:
        c = T_wc[:3, 3]
        d = self.rays_c @ T_wc[:3, :3].T
        n_faces = len(self.faces)
        tt = np.full((n_faces, d.shape[0]), np.inf)
        for i, f in enumerate(self.faces):
            denom = d @ f.normal
            num = (f.origin - c) @ f.normal
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(denom < -1e-9, num / denom, np.inf)
            tt[i] = np.where(t > 0, t, np.inf)
        idx = np.argmin(tt, axis=0)
        tmin = tt[idx, np.arange(d.shape[0])]
        P = c + tmin[:, None] * d
        out = np.zeros(d.shape[0], np.float32)
        for i, f in enumerate(self.faces):
            m = idx == i
            if not m.any():
                continue
            rel = P[m] - f.origin
            mx = np.full(d.shape[0], -1, np.float32)
            my = np.full(d.shape[0], -1, np.float32)
            mx[m] = rel @ f.u * PPM - 0.5
            my[m] = rel @ f.v * PPM - 0.5
            sampled = cv2.remap(self.textures[f.name], mx.reshape(self.h, self.w), my.reshape(self.h, self.w),
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out[m] = sampled.reshape(-1)[m]
        return out.reshape(self.h, self.w)


# --------------------------------------------------------------------------- trajectories
SCENARIOS = {
    # Closed loop round the room, camera looking at the walls (outward, right of walking direction).
    "loop": dict(waypoints=[(2.0, 1.5), (5.5, 1.5), (5.5, 3.5), (1.5, 3.5), (1.5, 1.5), (2.8, 1.5)],
                 speed=0.8, still_start=2.0, still_end=1.5, light=1.0, noise=2.0, blur=0,
                 description="Closed-loop rectangle (includes a marker-free north wall segment)"),
    # Starts facing the empty north wall -> relocalization against a previously built map.
    "repeat": dict(waypoints=[(4.5, 3.5), (1.5, 3.5), (1.5, 1.5), (5.5, 1.5), (5.5, 3.0)],
                   speed=0.8, still_start=2.0, still_end=1.5, light=1.0, noise=2.0, blur=0,
                   description="Repeat run: different start, used to relocalize in an existing map"),
    # Difficult condition: faster walk, dim light, sensor noise and motion blur.
    "difficult": dict(waypoints=[(2.0, 1.5), (5.5, 1.5), (5.5, 3.5), (1.5, 3.5), (1.5, 1.5), (2.8, 1.5)],
                      speed=1.3, still_start=2.0, still_end=1.5, light=0.45, noise=6.0, blur=3,
                      description="Difficult: fast walk (1.3 m/s), low light, noise, motion blur"),
    # Simple straight/L path along the south wall.
    "simple": dict(waypoints=[(1.5, 1.5), (5.5, 1.5), (5.5, 3.0)],
                   speed=0.7, still_start=2.0, still_end=1.5, light=1.0, noise=2.0, blur=0,
                   description="Simple L-shaped path"),
}


class Trajectory:
    """p(t), R_wc(t) for a person walking a polyline with the camera looking right (at the walls)."""

    def __init__(self, waypoints, speed, still_start, still_end, cam_height=1.45, seed=0):
        pts = np.array(waypoints, float)
        # densify the polyline so the spline stays close to it (corners slightly rounded)
        dense = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(2, int(np.linalg.norm(b - a) / 0.5))
            for k in range(1, n + 1):
                dense.append(a + (b - a) * k / n)
        dense = np.array(dense)
        # light corner rounding
        sm = dense.copy()
        for _ in range(3):
            sm[1:-1] = 0.25 * sm[:-2] + 0.5 * sm[1:-1] + 0.25 * sm[2:]
        seg = np.linalg.norm(np.diff(sm, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        self.length = float(s[-1])
        self.spline = CubicSpline(s, sm, bc_type="natural")
        self.speed, self.t0, self.cam_h = speed, still_start, cam_height
        self.ramp = 1.0
        self.walk_T = self.length / speed + self.ramp  # with symmetric cosine ramps
        self.duration = still_start + self.walk_T + still_end
        rng = np.random.default_rng(seed + 7)
        self.phase = rng.uniform(0, 2 * np.pi, size=4)

    def _arc(self, t):
        """Arc length s(t) with cosine speed ramps."""
        t = np.asarray(t, float)
        tau = np.clip(t - self.t0, 0, self.walk_T)
        r, v, T = self.ramp, self.speed, self.walk_T
        # speed profile: ramps up over r, constant, ramps down over r. integral done piecewise.
        s = np.where(tau < r, v * (tau / 2 - r / (2 * np.pi) * np.sin(np.pi * tau / r)), 0.0)
        s = np.where((tau >= r) & (tau <= T - r), v * r / 2 + v * (tau - r), s)
        td = tau - (T - r)
        s = np.where(tau > T - r, v * r / 2 + v * (T - 2 * r) + v * (td / 2 + r / (2 * np.pi) * np.sin(np.pi * td / r)), s)
        return np.clip(s, 0, self.length)

    def _walking(self, t):
        tau = np.asarray(t, float) - self.t0
        x = np.clip(np.minimum(tau, self.walk_T - tau) / self.ramp, 0, 1)
        return x**3 * (x * (6 * x - 15) + 10)  # smootherstep: C2, so the IMU sees no impulses

    def pose(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.atleast_1d(np.asarray(t, float))
        s = self._arc(t)
        xy = self.spline(s)
        tan = self.spline(s, 1)
        heading = np.arctan2(tan[:, 1], tan[:, 0])
        w = self._walking(t)
        f = 1.8  # step frequency
        z = self.cam_h + w * 0.02 * np.sin(2 * np.pi * f * t + self.phase[0])
        lateral = w * 0.015 * np.sin(np.pi * f * t + self.phase[1])
        pos = np.stack([xy[:, 0] - lateral * np.sin(heading), xy[:, 1] + lateral * np.cos(heading), z], axis=1)
        look = heading - np.pi / 2  # camera looks to the right of the walking direction
        slow = 0.1 + 0.9 * w  # a standing person sways much less than a walking one
        look = look + slow * 0.06 * np.sin(0.7 * t + self.phase[2])
        pitch = np.deg2rad(3.0) * w * np.sin(2 * np.pi * f * t + self.phase[3]) + slow * np.deg2rad(2.0) * np.sin(0.4 * t)
        roll = np.deg2rad(2.0) * w * np.sin(np.pi * f * t + self.phase[2]) + slow * np.deg2rad(1.0) * np.sin(0.3 * t)
        Rs = []
        for psi, pt, rl in zip(look, pitch, roll):
            zc = np.array([np.cos(psi), np.sin(psi), 0.0])
            yc = np.array([0.0, 0.0, -1.0])
            xc = np.cross(yc, zc)
            R0 = np.stack([xc, yc, zc], axis=1)
            Rs.append(R0 @ so3_exp(np.array([pt, 0, 0])) @ so3_exp(np.array([0, 0, rl])))
        return pos, np.array(Rs)


def synth_imu(traj: Trajectory, R_bc: np.ndarray, rate_hz: float, rng, noise_scale: float = 1.0):
    """Specific force and angular rate in the body (IMU) frame from the true motion."""
    h = 1e-3
    t = np.arange(0.0, traj.duration, 1.0 / rate_hz)
    p_m, R_m = traj.pose(t - h)
    p_0, R_0 = traj.pose(t)
    p_p, R_p = traj.pose(t + h)
    acc_w = (p_p - 2 * p_0 + p_m) / h**2
    Rwb_m = R_m @ R_bc.T
    Rwb_0 = R_0 @ R_bc.T
    Rwb_p = R_p @ R_bc.T
    gyro = np.array([so3_log(a.T @ b) / (2 * h) for a, b in zip(Rwb_m, Rwb_p)])
    f_b = np.einsum("nji,nj->ni", Rwb_0, acc_w - GRAVITY)
    ba = np.array([0.04, -0.03, 0.05]) * noise_scale
    bg = np.array([0.004, -0.003, 0.002]) * noise_scale
    acc = f_b + ba + rng.normal(scale=0.03 * noise_scale, size=f_b.shape)
    gyr = gyro + bg + rng.normal(scale=0.002 * noise_scale, size=gyro.shape)
    return t, acc, gyr, dict(accel_bias=ba.tolist(), gyro_bias=bg.tolist())


def generate(scenario: str, out_dir: Path, fps: float = 30.0, width: int = 960, height: int = 540,
             seed: int = 0, imu_rate: float = 100.0, cam_imu: str = "landscape_left") -> Path:
    cfg = SCENARIOS[scenario]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed * 1000 + sum(map(ord, scenario)))
    f = 0.78 * width
    K = np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])
    renderer = Renderer(K, width, height, seed=seed)  # same room (seed) for every scenario
    traj = Trajectory(cfg["waypoints"], cfg["speed"], cfg["still_start"], cfg["still_end"], seed=seed)
    R_bc = CAM_IMU_PRESETS[cam_imu]

    t0_ns = 1_700_000_000_000_000_000
    # IMU
    t_imu, acc, gyr, biases = synth_imu(traj, R_bc, imu_rate, rng, noise_scale=1.5 if scenario == "difficult" else 1.0)
    pd.DataFrame({"time_ns": (t0_ns + t_imu * 1e9).astype(np.int64),
                  "ax": acc[:, 0], "ay": acc[:, 1], "az": acc[:, 2],
                  "gx": gyr[:, 0], "gy": gyr[:, 1], "gz": gyr[:, 2]}).to_csv(out_dir / "imu.csv", index=False)

    # Video
    t_cam = np.arange(0.0, traj.duration, 1.0 / fps)
    pos, Rwc = traj.pose(t_cam)
    writer = cv2.VideoWriter(str(out_dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    blur_n = cfg["blur"]
    for i, tc in enumerate(t_cam):
        if blur_n:
            sub_t = tc + np.linspace(-0.012, 0.0, blur_n)
            sp, sR = traj.pose(sub_t)
            img = np.mean([renderer.render(_T(r, p)) for p, r in zip(sp, sR)], axis=0)
        else:
            img = renderer.render(_T(Rwc[i], pos[i]))
        img = img * cfg["light"] + rng.normal(scale=cfg["noise"], size=img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    writer.release()

    frame_ns = (t0_ns + t_cam * 1e9).astype(np.int64)
    pd.DataFrame({"frame_idx": np.arange(len(t_cam)), "time_ns": frame_ns}).to_csv(out_dir / "timestamps.csv", index=False)
    q = Rotation.from_matrix(Rwc).as_quat()
    pd.DataFrame({"frame_idx": np.arange(len(t_cam)), "time_ns": frame_ns,
                  "tx": pos[:, 0], "ty": pos[:, 1], "tz": pos[:, 2],
                  "qx": q[:, 0], "qy": q[:, 1], "qz": q[:, 2], "qw": q[:, 3]}).to_csv(out_dir / "gt_camera.csv", index=False)

    with open(out_dir / "marker_gt.yaml", "w") as fh:
        yaml.safe_dump({"marker_size_m": MARKER_SIZE, "dictionary": "DICT_4X4_50",
                        "convention": "yaw_deg = heading of the marker's outward face normal; world Z up",
                        "markers": renderer.marker_gt}, fh, sort_keys=False)
    with open(out_dir / "intrinsics.yaml", "w") as fh:
        yaml.safe_dump({"image_width": width, "image_height": height, "K": K.tolist(), "dist": [0.0] * 5,
                        "rms_reprojection_error": 0.0}, fh, sort_keys=False)
    with open(out_dir / "meta.yaml", "w") as fh:
        yaml.safe_dump({"source": "synthetic", "scenario": scenario, "description": cfg["description"],
                        "path_length_m": round(traj.length, 2), "duration_s": round(traj.duration, 2),
                        "speed_mps": cfg["speed"], "cam_imu": cam_imu, "imu_rate_hz": imu_rate, "fps": fps,
                        "imu_biases": biases, "room_m": [ROOM_W, ROOM_D, ROOM_H], "seed": seed}, fh, sort_keys=False)
    return out_dir


def _T(Rm, p):
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = p
    return T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="loop")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = args.out or Path("data/raw") / f"sim_{args.scenario}"
    generate(args.scenario, out, fps=args.fps, seed=args.seed)
    print(f"Wrote synthetic run '{args.scenario}' to {out}")


if __name__ == "__main__":
    main()
