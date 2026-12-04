"""Trajectory + ArUco landmark map plots (top-down, 3D, error vs time, uncertainty)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"gt": "#222222", "aruco_only": "#9a9a9a", "vio": "#d9822b", "ekf_slam": "#2b6cd9", "pose_graph": "#1f9d55"}
LABELS = {"gt": "Ground truth", "aruco_only": "ArUco-only (baseline)", "vio": "VIO only",
          "ekf_slam": "EKF-SLAM (VIO + ArUco)", "pose_graph": "Pose graph (loop closure)"}


def _marker_glyph(ax, T, mid, color, filled=True, label=None):
    p = T[:3, 3]
    n = T[:3, 2]  # outward normal
    ax.scatter(p[0], p[1], s=70, marker="s", c=color if filled else "none", edgecolors=color, linewidths=1.5,
               zorder=6, label=label)
    ax.plot([p[0], p[0] + 0.3 * n[0]], [p[1], p[1] + 0.3 * n[1]], color=color, lw=1, zorder=6)
    ax.annotate(f"M{mid}", (p[0], p[1]), textcoords="offset points", xytext=(5, 5), fontsize=8, color=color)


def plot_top_down(trajectory_xyz: np.ndarray, landmarks: dict | None = None, title: str = "Trajectory (top-down)",
                  out_path: Path | None = None) -> None:
    """Single trajectory + marker positions (dict id -> xyz or 4x4)."""
    fig, ax = plt.subplots(figsize=(8, 7))
    ok = np.all(np.isfinite(trajectory_xyz), axis=1)
    xyz = trajectory_xyz[ok]
    ax.plot(xyz[:, 0], xyz[:, 1], "-", lw=1.5, label="Estimated trajectory")
    if len(xyz):
        ax.plot(*xyz[0, :2], "go", ms=9, label="Start")
        ax.plot(*xyz[-1, :2], "rs", ms=9, label="End")
    for mid, v in (landmarks or {}).items():
        v = np.asarray(v)
        if v.shape == (4, 4):
            _marker_glyph(ax, v, mid, "#e07b00")
        else:
            ax.scatter(v[0], v[1], c="orange", s=80, marker="^", edgecolors="black", zorder=5)
            ax.annotate(f"M{mid}", (v[0], v[1]), textcoords="offset points", xytext=(6, 6))
    _finish(ax, title)
    _save(fig, out_path)


def plot_3d(trajectory_xyz: np.ndarray, landmarks: dict | None = None, title: str = "Trajectory (3D)",
            out_path: Path | None = None) -> None:
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    xyz = trajectory_xyz[np.all(np.isfinite(trajectory_xyz), axis=1)]
    ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], "-", lw=1.5, label="Camera trajectory")
    if len(xyz):
        ax.scatter(*xyz[0], c="g", s=50, label="Start")
        ax.scatter(*xyz[-1], c="r", s=50, label="End")
    if landmarks:
        pts = np.array([np.asarray(v)[:3, 3] if np.asarray(v).shape == (4, 4) else v for v in landmarks.values()])
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c="orange", s=80, marker="s", edgecolors="black", label="ArUco markers")
        for mid, p in zip(landmarks, pts):
            ax.text(p[0], p[1], p[2], f" M{mid}", fontsize=8)
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    ax.set_title(title)
    ax.legend()
    _save(fig, out_path)


def plot_comparison(outputs: dict, T_gt, gt_markers: dict, landmarks: dict, title: str, out_path: Path,
                    methods=None) -> None:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    if T_gt is not None:
        ax.plot(T_gt[:, 0, 3], T_gt[:, 1, 3], "--", color=COLORS["gt"], lw=1.5, label=LABELS["gt"])
    for name, out in outputs.items():
        if methods and name not in methods:
            continue
        xyz = out.T_wc[:, :3, 3]
        ok = np.all(np.isfinite(xyz), axis=1)
        ax.plot(xyz[ok, 0], xyz[ok, 1], "-", color=COLORS.get(name), lw=1.6 if name != "aruco_only" else 1.0,
                label=LABELS.get(name, name), alpha=0.95)
        if ok.any():
            ax.plot(*xyz[ok][0, :2], "o", color=COLORS.get(name), ms=6)
            ax.plot(*xyz[ok][-1, :2], "x", color=COLORS.get(name), ms=8, mew=2)
    first = True
    for mid, T in gt_markers.items():
        _marker_glyph(ax, T, mid, "#555555", filled=False, label="Surveyed marker" if first else None)
        first = False
    first = True
    for mid, T in landmarks.items():
        _marker_glyph(ax, np.asarray(T), mid, "#e07b00", label="Estimated marker" if first else None)
        first = False
    _finish(ax, title)
    _save(fig, out_path)


def plot_error_vs_time(t, errors: dict, marker_visible, out_path: Path, loop_events=None) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    _shade_gaps(ax, t, marker_visible)
    for name, e in errors.items():
        ax.plot(t, e, color=COLORS.get(name), lw=1.4, label=LABELS.get(name, name))
    for ev in loop_events or []:
        ax.axvline(ev["t"], color="#1f9d55", ls=":", lw=1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [m]")
    ax.set_title("Position error vs time (grey = no marker visible)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(bottom=0)
    _save(fig, out_path)


def plot_uncertainty(t, sigma, marker_visible, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.5))
    _shade_gaps(ax, t, marker_visible)
    s = np.linalg.norm(sigma, axis=1)
    ax.plot(t, s, color=COLORS["ekf_slam"], lw=1.4, label="EKF position σ (‖σxyz‖)")
    ax.set_xlabel("time [s]"); ax.set_ylabel("σ [m]")
    ax.set_title("EKF position uncertainty: grows without markers, collapses on re-observation")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(bottom=0)
    _save(fig, out_path)


def _shade_gaps(ax, t, visible):
    if visible is None or not len(t):
        return
    start = None
    for i, v in enumerate(visible):
        if not v and start is None:
            start = t[i]
        if v and start is not None:
            ax.axvspan(start, t[i], color="#cccccc", alpha=0.5, lw=0)
            start = None
    if start is not None:
        ax.axvspan(start, t[-1], color="#cccccc", alpha=0.5, lw=0)


def _finish(ax, title):
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8)


def _save(fig, out_path):
    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
    plt.close(fig)


def save_all_plots(out_dir: Path, fe, outputs: dict, T_gt, gt_markers: dict, summary: dict) -> None:
    t = fe.frame_t
    visible = np.array([bool(d) for d in fe.detections])
    best = summary.get("best_method") or next(iter(outputs), None)
    lms = outputs[best].landmarks if best else {}
    plot_comparison(outputs, T_gt, gt_markers, lms, f"{summary['run']} — trajectories and marker map (top-down)",
                    out_dir / "trajectory_comparison.png")
    if best:
        plot_3d(outputs[best].T_wc[:, :3, 3], lms, f"{summary['run']} — {LABELS.get(best, best)} (3D)",
                out_dir / "trajectory_3d.png")
        plot_top_down(outputs[best].T_wc[:, :3, 3], lms, f"{summary['run']} — {LABELS.get(best, best)}",
                      out_dir / "trajectory_topdown.png")
    if T_gt is not None:
        errs = {n: np.linalg.norm(o.T_wc[:, :3, 3] - T_gt[:, :3, 3], axis=1) for n, o in outputs.items()}
        loops = outputs["ekf_slam"].extra.get("loop_events") if "ekf_slam" in outputs else None
        plot_error_vs_time(t, errs, visible, out_dir / "error_vs_time.png", loops)
    if "ekf_slam" in outputs:
        plot_uncertainty(t, outputs["ekf_slam"].extra["_pos_sigma"], visible, out_dir / "ekf_uncertainty.png")
