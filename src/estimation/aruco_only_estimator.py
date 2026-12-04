"""Baseline: camera trajectory from ArUco observations alone (no IMU, no VO).

For each frame the camera pose is computed from the best visible *mapped* marker:
    ^W T_C = ^W T_M (^C T_M)^-1
Unmapped markers seen together with a mapped one are added to the map
(^W T_Mi = ^W T_C ^C T_Mi, running average). When no mapped marker is visible
the last pose is held — this is exactly the failure mode the VIO fixes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from src.detection.aruco_detector import MarkerDetection
from src.mapping.landmark_map import LandmarkMap
from src.utils.transforms import make_T, wall_marker_rotation


@dataclass
class PoseEstimate:
    frame_idx: int
    T_world_cam: np.ndarray | None
    source: str  # "anchor" | "landmark" | "hold" | "none"
    marker_id: int | None


class ArucoOnlyEstimator:
    def __init__(self, landmark_map: LandmarkMap, max_dist: float = 5.0) -> None:
        self.map = landmark_map
        self.max_dist = max_dist
        self.last_pose: np.ndarray | None = None

    def step(self, frame_idx: int, detections: list[MarkerDetection]) -> PoseEstimate:
        dets = [d for d in detections if np.linalg.norm(d.T_cam_marker[:3, 3]) <= self.max_dist]
        if not self.map.landmarks and dets:
            first = min(dets, key=lambda d: d.reprojection_error_px)
            self.map.set_anchor(first.marker_id, make_T(wall_marker_rotation(0.0), np.zeros(3)))
        anchored = [d for d in dets if d.marker_id in self.map.anchors]
        pool = anchored if anchored else [d for d in dets if d.marker_id in self.map.landmarks]
        if pool:
            best = min(pool, key=lambda d: np.linalg.norm(d.T_cam_marker[:3, 3]))
            T_wc = self.map.camera_pose_from_marker(best.marker_id, best.T_cam_marker)
            self.last_pose = T_wc
            for d in dets:
                if d.marker_id not in self.map.anchors:
                    self.map.observe(d.marker_id, T_wc, d.T_cam_marker)
            return PoseEstimate(frame_idx, T_wc, "anchor" if anchored else "landmark", best.marker_id)
        if self.last_pose is None:
            return PoseEstimate(frame_idx, None, "none", None)
        return PoseEstimate(frame_idx, self.last_pose.copy(), "hold", None)

    def run(self, detections_per_frame: Iterable[tuple[int, list[MarkerDetection]]]) -> list[PoseEstimate]:
        return [self.step(idx, dets) for idx, dets in detections_per_frame]

