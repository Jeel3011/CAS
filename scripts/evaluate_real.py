"""Quantitative evaluation of the real phone recordings (E1–E5) against the room survey.

Ground truth (Project.pdf §9 allows "surveyed marker locations"):
  * marker map       — tape-measured marker poses in data/marker_gt_room.yaml
  * camera reference — at every frame where a *check marker* is detected close-up, the camera pose
                       implied by that marker's surveyed pose:  ^W T_C = ^W T_M (^C T_M)^-1.
                       Check markers are surveyed markers that are not used as the anchor (M0)
                       and whose survey is trusted (M3/M4 excluded: first tape reading was off by
                       one marker width; the re-measurement was not recorded).

Metrics per run and method: position error e_p(k) = ||p_est(k) - p_ref(k)|| at check frames
(RMSE / median / max), heading error, endpoint drift and drift per metre for VIO, error at
re-acquisition after the longest marker-free segment, loop-closure residual, marker-map position /
orientation error, relocalization time, detection rate, reset (failure) rate and runtime.

    python scripts/evaluate_real.py            # -> results/real_eval/{real_eval.md, real_eval.json, *.png}
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mapping.landmark_map import marker_gt_poses  # noqa: E402
from src.utils.transforms import invert_T, so3_log  # noqa: E402

GT_FILE = ROOT / "data" / "marker_gt_room.yaml"
OUT = ROOT / "results" / "real_eval"
ANCHOR = 0
CHECK_IDS = {1, 2, 5, 6}
MAP_EXCLUDE = {0, 3, 4}          # anchor + markers with an unreliable survey
MAX_REF_DIST = 3.0               # m: only close-up detections define the reference pose
MAX_REF_REPROJ = 1.5             # px

RUNS = [  # (experiment, raw run, results folder, description)
    ("E1", "E1_L2", "E1_L2_gt", "Simple path (L-shape), markers 0→4"),
    ("E2+E3", "E3_loop", "E3_loop_gt", "Marker loss (20 s) + closed loop 0→6→0"),
    ("E4", "E4_repeat", "E4_reloc_gt", "Repeat run, relocalized against the E3 map"),
    ("E5", "E5_hard", "E5_hard", "Difficult: fast walk (≈2× speed, motion blur)"),
]
METHODS = [("aruco_only", "ArUco-only"), ("vio", "VIO-only"), ("ekf_slam", "EKF-SLAM"), ("pose_graph", "Pose graph")]
COLORS = {"aruco_only": "#257de0", "vio": "#f47230", "ekf_slam": "#00b894", "pose_graph": "#f2a600"}


def load_traj(path: Path, n: int) -> np.ndarray:
    """(n,4,4) camera poses ^W T_C from a trajectory CSV; NaN where missing."""
    from scipy.spatial.transform import Rotation
    T = np.full((n, 4, 4), np.nan)
    if not path.exists():
        return T
    d = pd.read_csv(path)
    for r in d.itertuples(index=False):
        q = np.array([r.qx, r.qy, r.qz, r.qw], float)
        if not (np.all(np.isfinite(q)) and np.isfinite(r.tx)) or np.linalg.norm(q) < 1e-9:
            continue
        M = np.eye(4)
        M[:3, :3] = Rotation.from_quat(q).as_matrix()
        M[:3, 3] = [r.tx, r.ty, r.tz]
        T[int(r.frame_idx)] = M
    return T


def heading(R: np.ndarray) -> float:
    """Yaw of the camera optical axis (camera z) in the world XY plane, degrees."""
    z = R[:, 2]
    return float(np.degrees(np.arctan2(z[1], z[0])))


def reference_poses(fe, gt: dict, ids: set[int]) -> dict[int, np.ndarray]:
    ref = {}
    for k, ds in enumerate(fe.detections):
        best = None
        for d in ds:
            if d.marker_id not in ids or d.marker_id not in gt:
                continue
            dist = float(np.linalg.norm(d.T_cam_marker[:3, 3]))
            if dist > MAX_REF_DIST or d.reprojection_error_px > MAX_REF_REPROJ:
                continue
            if best is None or dist < best[0]:
                best = (dist, gt[d.marker_id] @ invert_T(d.T_cam_marker))
        if best is not None:
            ref[k] = best[1]
    return ref


def longest_gap(fe) -> tuple[int, int] | None:
    """(last frame before, first frame after) the longest run of frames without any detection."""
    best, start = None, None
    for k, ds in enumerate(fe.detections):
        if not ds and start is None:
            start = k
        elif ds and start is not None:
            if best is None or k - start > best[1] - best[0]:
                best = (start - 1, k)
            start = None
    return best


def evaluate_run(exp, raw, res, desc, gt):
    rdir = ROOT / "results" / res
    fe = pickle.load(open(rdir / "frontend.pkl", "rb"))["fe"]
    # same ID whitelist as the pipeline (the cached front-end still holds phantom IDs such as 17/37)
    fe.detections = [[d for d in ds if d.marker_id in gt] for ds in fe.detections]
    summ = json.load(open(rdir / "summary.json"))
    n = len(fe.frame_t)
    t = np.asarray(fe.frame_t)
    ref = reference_poses(fe, gt, CHECK_IDS)
    ref_all = reference_poses(fe, gt, CHECK_IDS | {ANCHOR})
    kref = np.array(sorted(ref))
    out = {"experiment": exp, "run": raw, "results": res, "description": desc,
           "duration_s": float(t[-1] - t[0]), "frames": n, "check_frames": int(len(kref)),
           "detection": {k: summ["detection"][k] for k in ("detection_rate_pct", "detections_per_id", "mean_reproj_px",
                                                          "longest_gap_frames")},
           "longest_gap_s": float(summ["detection"]["longest_gap_frames"] / summ["meta"].get("fps", 30.0)),
           "frontend_fps": summ["frontend"]["fps"], "anchor_mode": summ["anchor_mode"], "methods": {}}
    gap = longest_gap(fe)
    k_after = None
    if gap is not None:  # first frame after the gap that has a reference pose (any surveyed marker incl. anchor)
        after = [k for k in sorted(ref_all) if k >= gap[1]]
        k_after = after[0] if after else None
    curves = {}
    for m, label in METHODS:
        if m not in summ["methods"]:
            continue
        ms = summ["methods"][m]
        T = load_traj(rdir / f"trajectory_{m}.csv", n)
        ok = [k for k in kref if np.isfinite(T[k, 0, 3])]
        row = {"label": label, "runtime_s": ms.get("runtime_s"), "fps": ms.get("fps")}
        if m == "aruco_only":  # frames where the baseline only holds its last pose
            row["held_pct"] = 100.0 * ms.get("hold_frames", 0) / n
        if ok:
            e = np.array([np.linalg.norm(T[k, :3, 3] - ref[k][:3, 3]) for k in ok])
            h = np.array([abs((heading(T[k, :3, :3]) - heading(ref[k][:3, :3]) + 180) % 360 - 180) for k in ok])
            row.update(pos_rmse_m=float(np.sqrt(np.mean(e**2))), pos_median_m=float(np.median(e)),
                       pos_max_m=float(e.max()), heading_median_deg=float(np.median(h)),
                       heading_rmse_deg=float(np.sqrt(np.mean(h**2))), endpoint_err_m=float(e[-1]))
            curves[m] = (t[ok] - t[0], e)
            p = T[:, :3, 3]
            p = p[np.all(np.isfinite(p), axis=1)]
            row["path_length_m"] = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
        if k_after is not None and np.isfinite(T[k_after, 0, 3]):
            row["err_after_gap_m"] = float(np.linalg.norm(T[k_after, :3, 3] - ref_all[k_after][:3, 3]))
        if "marker_map" in ms and ms["marker_map"].get("n"):
            pm = {int(i): v for i, v in ms["marker_map"]["per_marker"].items() if int(i) not in MAP_EXCLUDE}
            if pm:
                pe = np.array([v["pos_err_m"] for v in pm.values()])
                re = np.array([v["rot_err_deg"] for v in pm.values()])
                row["map"] = {"ids": sorted(pm), "pos_rmse_m": float(np.sqrt(np.mean(pe**2))),
                              "pos_max_m": float(pe.max()), "rot_rmse_deg": float(np.sqrt(np.mean(re**2))),
                              "per_marker": pm}
        if ms.get("loop_events"):
            row["loop_events"] = ms["loop_events"]
        if "reloc_events_s" in ms:
            row["resets"] = len(ms["reloc_events_s"])
            row["resets_per_min"] = 60.0 * len(ms["reloc_events_s"]) / out["duration_s"]
        if "stats" in ms:
            st = ms["stats"]
            tot = st.get("marker_updates", 0) + st.get("marker_rejected", 0)
            row["marker_update_accept_pct"] = 100.0 * st.get("marker_updates", 0) / tot if tot else None
        if "init_time_s" in ms:
            row["init_time_s"] = ms["init_time_s"]
        out["methods"][m] = row
    if gap is not None:
        out["gap"] = {"from_s": float(t[gap[0]] - t[0]), "to_s": float(t[gap[1]] - t[0]),
                      "ref_frame_after_s": None if k_after is None else float(t[k_after] - t[0])}
    if exp == "E4":  # relocalization: time to the first marker fix and the error over the first seconds
        T = load_traj(rdir / "trajectory_ekf_slam.csv", n)
        first_det = next((k for k, ds in enumerate(fe.detections) if ds), None)
        early = [k for k in kref if t[k] - t[0] < 3.0 and np.isfinite(T[k, 0, 3])]
        # consistency with the map actually used for relocalization (all markers of the E3 map)
        mp = yaml.safe_load(open(ROOT / "results" / "E3_loop_gt" / "landmark_map.yaml"))["markers"]
        map_T = {int(i): np.array(v["T_world_marker"], float) for i, v in mp.items()}
        mref = reference_poses(fe, map_T, set(map_T))
        mk = [k for k in sorted(mref) if np.isfinite(T[k, 0, 3])]
        me = np.array([np.linalg.norm(T[k, :3, 3] - mref[k][:3, 3]) for k in mk])
        me3 = np.array([np.linalg.norm(T[k, :3, 3] - mref[k][:3, 3]) for k in mk if t[k] - t[0] < 3.0])
        out["relocalization"] = {
            "map": "results/E3_loop_gt/landmark_map.yaml",
            "first_fix_s": None if first_det is None else float(t[first_det] - t[0]),
            "vs_map_median_m": float(np.median(me)) if len(me) else None,
            "vs_map_first_3s_median_m": float(np.median(me3)) if len(me3) else None,
            "vs_map_frames": int(len(me)),
            "standalone_gap_m": json.load(open(ROOT / "results" / "E4_repeat" / "summary.json"))["methods"]["ekf_slam"]["start_end_gap_m"]
            if (ROOT / "results" / "E4_repeat" / "summary.json").exists() else None,
        }
    return out, curves


def fmt(x, nd=2, unit=""):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}{unit}"


def plots(all_curves, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8})
    # 1) position error over time, one panel per experiment
    fig, axes = plt.subplots(len(results), 1, figsize=(8.5, 2.3 * len(results)), sharex=False)
    for ax, r in zip(np.atleast_1d(axes), results):
        cur = all_curves[r["experiment"]]
        for m, label in METHODS:
            if m in cur and m != "aruco_only":
                ax.plot(*cur[m], ".", ms=3, color=COLORS[m], label=label)
        if "gap" in r:
            ax.axvspan(r["gap"]["from_s"], r["gap"]["to_s"], color="#e3e3e3", zorder=0, label="longest marker-free segment")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylabel("position error [m]")
        ax.set_title(f'{r["experiment"]}: {r["description"]}', loc="left", fontsize=10)
    axes[-1].set_xlabel("time [s]")
    axes[0].legend(loc="upper left", ncol=4, frameon=False, fontsize=8, markerscale=3)
    fig.tight_layout()
    fig.savefig(OUT / "error_vs_time.png", dpi=160)
    plt.close(fig)
    # 2) RMSE per experiment and method (grouped bars, one axis)
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    exps = [r["experiment"] for r in results]
    w = 0.26
    for j, (m, label) in enumerate([x for x in METHODS if x[0] != "aruco_only"]):
        vals = [r["methods"].get(m, {}).get("pos_rmse_m", np.nan) for r in results]
        xs = np.arange(len(exps)) + (j - 1) * w
        b = ax.bar(xs, vals, w - 0.03, color=COLORS[m], label=label)
        for x, v in zip(xs, vals):
            if np.isfinite(v):
                ax.text(x, v * 1.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#191919")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(exps)), exps)
    ax.set_ylabel("position RMSE at check frames [m]")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_ylim(0.2, 25)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "rmse_by_experiment.png", dpi=160)
    plt.close(fig)


def map_plot(gt):
    """Surveyed vs estimated marker positions (E3 loop) with the E3 trajectories."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rdir = ROOT / "results" / "E3_loop_gt"
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for m, label in METHODS[1:]:
        p = pd.read_csv(rdir / f"trajectory_{m}.csv")
        if m == "vio":
            p = p[(p.tx.abs() < 15) & (p.ty.abs() < 15)]
        ax.plot(p.tx, p.ty, "-", lw=1.2 if m != "vio" else 0.8, color=COLORS[m], label=label, alpha=0.9)
    for f, mk, label in [("landmark_map_ekf_slam.yaml", "o", "EKF marker estimate"),
                         ("landmark_map_pose_graph.yaml", "s", "Pose-graph marker estimate")]:
        mm = yaml.safe_load(open(rdir / f))["markers"]
        xy = np.array([np.array(v["T_world_marker"])[:2, 3] for v in mm.values()])
        ax.plot(xy[:, 0], xy[:, 1], mk, ms=7, mfc="white", mec=COLORS["ekf_slam" if "EKF" in label else "pose_graph"],
                mew=2, label=label, ls="none")
    for i, T in gt.items():
        ax.plot(T[0, 3], T[1, 3], "k^", ms=9)
        ax.annotate(f"M{i}", (T[0, 3], T[1, 3]), xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.plot([], [], "k^", label="Surveyed marker (tape)")
    ax.plot([0, 5.2, 5.2, 0, 0], [0, 0, 2.85, 2.85, 0], color="#999999", lw=1, ls="--")
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, 9.5)
    ax.set_ylim(-3.5, 4.5)
    ax.set_xlabel("X [m] (into the room)")
    ax.set_ylabel("Y [m] (along the marker-0 wall)")
    ax.set_title("E2+E3 loop: trajectories and marker map vs. room survey (dashed = surveyed walls)", fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "e3_map_vs_survey.png", dpi=160)
    plt.close(fig)


def markdown(results) -> str:
    L = ["# Real-data evaluation (phone recordings, 2026-12-06)", "",
         f"Ground truth: tape survey `{GT_FILE.relative_to(ROOT)}` (marker size 14.4 cm). Camera reference = pose implied by "
         f"a surveyed check marker ({', '.join(f'M{i}' for i in sorted(CHECK_IDS))}) seen within {MAX_REF_DIST:.0f} m. "
         "M0 is the anchor; M3/M4 are excluded from scoring (survey error).", ""]
    L += ["## Runs", "", "| Exp | Run | What | Duration | Detection rate | Longest gap | Check frames |", "|---|---|---|---|---|---|---|"]
    for r in results:
        L.append(f'| {r["experiment"]} | `{r["run"]}` | {r["description"]} | {r["duration_s"]:.1f} s | '
                 f'{r["detection"]["detection_rate_pct"]:.0f}% | {r["longest_gap_s"]:.1f} s | {r["check_frames"]} |')
    L += ["", "## Trajectory error at check frames (position RMSE / median heading error)", "",
          "| Exp | VIO-only | EKF-SLAM | Pose graph |", "|---|---|---|---|"]
    for r in results:
        c = []
        for m in ("vio", "ekf_slam", "pose_graph"):
            x = r["methods"].get(m, {})
            c.append(f'{fmt(x.get("pos_rmse_m"))} m / {fmt(x.get("heading_median_deg"), 1)}°' if "pos_rmse_m" in x else "–")
        L.append(f'| {r["experiment"]} | ' + " | ".join(c) + " |")
    L += ["", "## Drift and marker loss", "",
          "Error at the first surveyed-marker frame after the longest marker-free segment (EKF value is before its marker update / relocalization). "
          "Loop update = EKF marker residual before → after the loop-closure update (after any relocalization reset).", "",
          "| Exp | Marker-free segment | VIO at re-acq. | EKF at re-acq. | Pose graph at re-acq. | Loop update (EKF) | VIO endpoint drift | VIO drift rate |",
          "|---|---|---|---|---|---|---|---|"]
    for r in results:
        v, e, pg = r["methods"].get("vio", {}), r["methods"].get("ekf_slam", {}), r["methods"].get("pose_graph", {})
        g = r.get("gap")
        le = (e.get("loop_events") or [None])[-1]
        lu = f'{fmt(le["error_before_m"], 3)} → {fmt(le["error_after_m"], 3)} m' if le else "–"
        L.append(f'| {r["experiment"]} | {fmt(g and g["from_s"], 1)}–{fmt(g and g["to_s"], 1)} s | {fmt(v.get("err_after_gap_m"))} m | '
                 f'{fmt(e.get("err_after_gap_m"))} m | {fmt(pg.get("err_after_gap_m"))} m | {lu} | {fmt(v.get("endpoint_err_m"))} m | '
                 f'{fmt(60 * v["endpoint_err_m"] / r["duration_s"] if v.get("endpoint_err_m") is not None else None, 1)} m/min |')
    L += ["", "## Marker map vs. survey (check markers)", "", "| Exp | EKF pos RMSE | EKF rot RMSE | Pose-graph pos RMSE | Pose-graph rot RMSE | Markers |", "|---|---|---|---|---|---|"]
    for r in results:
        e, p = r["methods"].get("ekf_slam", {}).get("map"), r["methods"].get("pose_graph", {}).get("map")
        if e or p:
            L.append(f'| {r["experiment"]} | {fmt(e and e["pos_rmse_m"])} m | {fmt(e and e["rot_rmse_deg"], 1)}° | {fmt(p and p["pos_rmse_m"])} m | '
                     f'{fmt(p and p["rot_rmse_deg"], 1)}° | {", ".join(f"M{i}" for i in (e or p)["ids"])} |')
    L += ["", "## Robustness and runtime", "", "| Exp | EKF resets / min | Marker updates accepted | Front-end fps | EKF fps | Pose-graph runtime |", "|---|---|---|---|---|---|"]
    for r in results:
        e, p = r["methods"].get("ekf_slam", {}), r["methods"].get("pose_graph", {})
        L.append(f'| {r["experiment"]} | {fmt(e.get("resets_per_min"), 1)} | {fmt(e.get("marker_update_accept_pct"), 0)}% | '
                 f'{fmt(r["frontend_fps"], 0)} | {fmt(e.get("fps"), 0)} | {fmt(p.get("runtime_s"), 1)} s |')
    e4 = next((r for r in results if "relocalization" in r), None)
    if e4:
        rl = e4["relocalization"]
        L += ["", "## Relocalization (E4)", "",
              f'- Map loaded from `{rl["map"]}` (built in the E3 run). First marker fix at t = {fmt(rl["first_fix_s"])} s.',
              f'- EKF position vs. the pose implied by the loaded map (all marker frames, n = {rl["vs_map_frames"]}): median {fmt(rl["vs_map_median_m"], 3)} m; '
              f'first 3 s: {fmt(rl["vs_map_first_3s_median_m"], 3)} m.',
              '- The error vs. the *survey* (table above) includes the E3 map\'s own error, because the run is expressed in that map.',
              f'- Same video without the stored map (bootstrap frame, 150 mm assumed size): start–end inconsistency {fmt(rl["standalone_gap_m"], 1)} m.']
    return "\n".join(L) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = marker_gt_poses(yaml.safe_load(open(GT_FILE)))
    results, curves = [], {}
    for exp, raw, res, desc in RUNS:
        if not (ROOT / "results" / res / "frontend.pkl").exists():
            print(f"skip {exp}: results/{res} missing")
            continue
        r, c = evaluate_run(exp, raw, res, desc, gt)
        results.append(r)
        curves[exp] = c
    json.dump(results, open(OUT / "real_eval.json", "w"), indent=2, default=float)
    md = markdown(results)
    (OUT / "real_eval.md").write_text(md)
    plots(curves, results)
    map_plot(gt)
    print(md)


if __name__ == "__main__":
    main()
