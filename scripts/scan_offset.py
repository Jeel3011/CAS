"""Scan the extra camera->IMU time offset of a processed run.

Matches VO keyframe rotation angles with gyro-integrated angles over a grid of extra offsets;
a sharp minimum near 0 confirms the import offset (used to verify every real run's sync).

    PYTHONPATH=. python scripts/scan_offset.py E3_loop_gt     # name of a results/<name> folder with frontend.pkl
"""
import pickle
import sys
from pathlib import Path

import numpy as np

from src.acquisition.dataset import load_run
from src.calibration.cam_imu_calibration import GyroIntegrator, initial_still_segment, stationary_mask
from src.utils.transforms import so3_log

res = sys.argv[1]
summ_run = res.replace("_gt", "").replace("_reloc", "_repeat") if not Path(f"data/raw/{res}").exists() else res
run = load_run(Path(f"data/raw/{summ_run}"))
fe = pickle.load(open(f"results/{res}/frontend.pkl", "rb"))["fe"]
t0 = run.frame_timestamps_ns[0]
imu_t = (run.imu.time_ns.to_numpy() - t0) / 1e9
gyr = run.imu[["gx", "gy", "gz"]].to_numpy(float)
acc = run.imu[["ax", "ay", "az"]].to_numpy(float)
print("imu covers %.1f..%.1f s relative to first frame; video 0..%.1f" % (imu_t[0], imu_t[-1], fe.frame_t[-1]))
seg = initial_still_segment(imu_t, stationary_mask(imu_t, acc, gyr))
bg = gyr[seg].mean(0) if seg is not None else None
kfs = [fe.vo_kfs[k] for k in sorted(fe.vo_kfs)]
P = [(fe.frame_t[k.prev_frame_idx], fe.frame_t[k.frame_idx], np.linalg.norm(so3_log(k.R_c2c1.T))) for k in kfs if k.ok]
P = [p for p in P if p[2] > np.deg2rad(1)]
t1 = np.array([p[0] for p in P]); t2 = np.array([p[1] for p in P]); mc = np.array([p[2] for p in P])
print("VO rotation pairs (>1 deg):", len(P), " total VO rotation %.0f deg" % np.rad2deg(mc.sum()))
gi = GyroIntegrator(imu_t, gyr, bg)


def cost(td):
    ok = (t1 + td > imu_t[0]) & (t2 + td < imu_t[-1])
    e = np.sort((np.linalg.norm(gi.relative(t1[ok] + td, t2[ok] + td).as_rotvec(), axis=1) - mc[ok]) ** 2)
    return np.mean(e[:max(5, int(.7 * len(e)))])


g = np.arange(-6, 6, 0.02)
c = np.array([cost(x) for x in g])
o = np.argsort(c)
print("best extra offsets (s, residual deg):", [(round(float(g[i]), 2), round(float(np.rad2deg(np.sqrt(c[i]))), 2)) for i in o[:6]])
print("residual at 0: %.2f deg" % np.rad2deg(np.sqrt(cost(0))))
