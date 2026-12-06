"""Monocular visual-odometry front-end (keyframe based).

* Shi–Tomasi corners tracked frame-to-frame with pyramidal KLT (forward–backward checked).
* A keyframe is declared when the median feature displacement since the last
  keyframe exceeds a threshold (or a max time elapses).
* Between consecutive keyframes we estimate the essential matrix (5-point,
  RANSAC) and decompose it into a relative rotation ``R_c2c1`` and a unit
  translation direction.  Monocular VO cannot observe metric scale: the EKF gets
  scale from the IMU and from the ArUco markers.

The output (one ``VOKeyframe`` per keyframe) is consumed by the EKF as a
relative-pose measurement between a cloned keyframe pose and the current pose.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VOKeyframe:
    frame_idx: int
    prev_frame_idx: int
    R_c2c1: np.ndarray          # rotation: x_c2 = R_c2c1 x_c1 + t
    dir_c1: np.ndarray | None   # unit direction of camera motion, expressed in camera-1 frame
    n_inliers: int
    n_tracked: int
    parallax_deg: float         # median de-rotated parallax (translation observability)
    ok: bool
    x1: np.ndarray | None = None  # (N,2) normalized image coords at the previous keyframe
    x2: np.ndarray | None = None  # (N,2) normalized image coords at this keyframe


class VisualOdometry:
    def __init__(self, K: np.ndarray, dist: np.ndarray, image_width: int, max_width: int = 960,
                 max_features: int = 400, kf_parallax_px: float = 60.0, kf_max_frames: int = 15,
                 min_translation_parallax_deg: float = 0.7) -> None:
        self.scale = min(1.0, max_width / float(image_width))
        self.K = K.astype(np.float64)
        self.dist = np.asarray(dist, np.float64)
        self.max_features = max_features
        self.kf_parallax_px = kf_parallax_px * self.scale * (image_width / 960.0)
        self.kf_max_frames = kf_max_frames
        self.min_tpar = min_translation_parallax_deg
        self.prev_gray: np.ndarray | None = None
        self.pts_cur: np.ndarray | None = None   # (N,2) current positions (scaled image)
        self.pts_kf: np.ndarray | None = None    # (N,2) positions at last keyframe (scaled image)
        self.kf_idx: int | None = None
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.last_track_count = 0

    # ------------------------------------------------------------------ helpers
    def _prep(self, frame: np.ndarray) -> np.ndarray:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.scale < 1.0:
            gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return gray

    def _detect(self, gray: np.ndarray, existing: np.ndarray | None) -> np.ndarray:
        mask = np.full(gray.shape, 255, np.uint8)
        if existing is not None:
            for x, y in existing.astype(int):
                cv2.circle(mask, (int(x), int(y)), 12, 0, -1)
        n = self.max_features - (0 if existing is None else len(existing))
        if n <= 10:
            return np.zeros((0, 2), np.float32)
        p = cv2.goodFeaturesToTrack(gray, maxCorners=n, qualityLevel=0.01, minDistance=12, mask=mask, blockSize=7)
        return np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2)

    def _normalize(self, pts_scaled: np.ndarray) -> np.ndarray:
        pts = (pts_scaled / self.scale).reshape(-1, 1, 2).astype(np.float64)
        return cv2.undistortPoints(pts, self.K, self.dist).reshape(-1, 2)

    # ------------------------------------------------------------------ main
    def process(self, frame_idx: int, frame: np.ndarray) -> VOKeyframe | None:
        gray = self._prep(frame)
        if self.prev_gray is None:
            self.prev_gray = gray
            self.pts_cur = self._detect(gray, None)
            self.pts_kf = self.pts_cur.copy()
            self.n_at_kf = len(self.pts_cur)
            self.kf_idx = frame_idx
            return None

        if len(self.pts_cur):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.pts_cur.reshape(-1, 1, 2), None, **self.lk)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **self.lk)
            fb = np.linalg.norm(p0r.reshape(-1, 2) - self.pts_cur, axis=1)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
            h, w = gray.shape
            p1 = p1.reshape(-1, 2)
            good &= (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h)
            self.pts_cur = p1[good]
            self.pts_kf = self.pts_kf[good]
        self.prev_gray = gray
        self.last_track_count = len(self.pts_cur)

        disp = np.median(np.linalg.norm(self.pts_cur - self.pts_kf, axis=1)) if len(self.pts_cur) else 0.0
        need_kf = (disp > self.kf_parallax_px or frame_idx - self.kf_idx >= self.kf_max_frames
                   # re-key when tracks are being lost, relative to what the keyframe started with:
                   # texture-poor walls only yield ~100 corners, and an absolute threshold
                   # (35 % of max_features) then forced a keyframe on every frame (~1 cm baselines).
                   or len(self.pts_cur) < max(30, 0.5 * getattr(self, "n_at_kf", self.max_features)))
        if not need_kf:
            return None

        result = self._relative_pose(frame_idx)
        # new keyframe: replenish features
        new = self._detect(gray, self.pts_cur)
        self.pts_cur = np.vstack([self.pts_cur, new]).astype(np.float32)
        self.pts_kf = self.pts_cur.copy()
        self.n_at_kf = len(self.pts_cur)
        self.kf_idx = frame_idx
        return result

    def _relative_pose(self, frame_idx: int) -> VOKeyframe:
        n = len(self.pts_cur)
        if n < 20:
            return VOKeyframe(frame_idx, self.kf_idx, np.eye(3), None, 0, n, 0.0, False)
        x1 = self._normalize(self.pts_kf)
        x2 = self._normalize(self.pts_cur)
        fail = VOKeyframe(frame_idx, self.kf_idx, np.eye(3), None, 0, n, 0.0, False,
                          x1.astype(np.float32), x2.astype(np.float32))
        E, inl = cv2.findEssentialMat(x1, x2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.0 / self.K[0, 0])
        if E is None or E.shape != (3, 3):
            return fail
        n_inl, R, t, inl2 = cv2.recoverPose(E, x1, x2, np.eye(3), mask=inl.copy())
        if n_inl < 15:
            return fail
        m = inl2.ravel() > 0
        b1 = np.c_[x1[m], np.ones(m.sum())]
        b2 = np.c_[x2[m], np.ones(m.sum())]
        b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
        b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
        rb1 = b1 @ R.T
        par = np.degrees(np.arccos(np.clip(np.sum(rb1 * b2, axis=1), -1, 1)))
        parallax = float(np.median(par))
        t = t.ravel()
        direction = -R.T @ t
        direction /= np.linalg.norm(direction) + 1e-12
        ok_t = parallax >= self.min_tpar
        return VOKeyframe(frame_idx, self.kf_idx, R, direction if ok_t else None, int(n_inl), n, parallax, True,
                          x1.astype(np.float32), x2.astype(np.float32))


def translation_direction_known_rotation(x1: np.ndarray, x2: np.ndarray, R_c2c1: np.ndarray, f_px: float,
                                         min_parallax_deg: float = 0.4, iters: int = 120, rng=None):
    """Unit direction of camera motion (in camera-1 frame) given the rotation.

    With R known (from the gyro/EKF) the epipolar constraint x2ᵀ[t]ₓR x1 = 0 is
    linear in t:  t · (R x1 × x2) = 0.  Two correspondences fix t (2-point RANSAC),
    the inliers are refined by SVD and the sign is chosen by cheirality.  Unlike
    the 5-point essential matrix this stays well conditioned when the scene is a
    single wall plane and the camera translates sideways (bas-relief ambiguity).
    Returns (dir_c1 or None, n_inliers, derotated parallax in degrees).
    """
    if x1 is None or len(x1) < 12:
        return None, 0, 0.0
    b1 = np.c_[x1, np.ones(len(x1))]
    b2 = np.c_[x2, np.ones(len(x2))]
    b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    rb1 = b1 @ R_c2c1.T
    par = np.degrees(np.arccos(np.clip(np.sum(rb1 * b2, axis=1), -1, 1)))
    parallax = float(np.median(par))
    if parallax < min_parallax_deg:
        return None, 0, parallax
    A = np.cross(rb1, b2)
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    thresh = 2.0 / f_px
    rng = rng or np.random.default_rng(0)
    best_inl, best_cnt = None, 0
    for _ in range(iters):
        i, j = rng.choice(len(A), 2, replace=False)
        t = np.cross(An[i], An[j])
        nt = np.linalg.norm(t)
        if nt < 1e-6:
            continue
        t /= nt
        # angular distance of b2 from the epipolar plane spanned by t and R·b1
        err = np.abs(A @ t) / (np.linalg.norm(np.cross(t, rb1), axis=1) + 1e-12)
        inl = err < thresh
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt, best_inl = cnt, inl
    if best_inl is None or best_cnt < 10:
        return None, best_cnt, parallax
    _, _, Vt = np.linalg.svd(An[best_inl])
    t = Vt[-1]
    # cheirality: depth λ1 of the points in camera 1 must be positive
    c = np.cross(b2[best_inl], rb1[best_inl])
    lam1 = -np.sum(c * np.cross(b2[best_inl], t), axis=1) / (np.sum(c * c, axis=1) + 1e-12)
    if np.median(lam1) < 0:
        t = -t
    d = -R_c2c1.T @ t
    return d / np.linalg.norm(d), best_cnt, parallax
