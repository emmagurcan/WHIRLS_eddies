"""
LAVD on AVISO/CMEMS geostrophic velocities, seeded around the first WHIRLS
drifter deployment (1 July 2026, 32 drifters D-503..D-630 at 12.83E, 36.82S).

Output: data/LAVD/lavd_<t0>_<ndays>d.nc (LAVD, IVD, daily particle trajectories,
vortex boundaries) and a quick-look figure in figures/LAVD/.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import cmocean

import lavd

BASE = Path("/Users/emmagurcan/Documents/France/ENS/Speich/WHIRLS")
DIR_SSH = BASE / "data/SSH/april_nov"
DIR_OUT = BASE / "data/LAVD"
DIR_FIG = BASE / "figures/LAVD"

# ---------------- settings ----------------
T0 = "2026-07-01"                 # first drifter deployment
NDAYS = 30                        # forward integration (90 d: no coherent eddy near the drifters)
DEPLOY = (12.829605, -36.817525)  # D-503 .. D-630
SEED_BOX = [9.0, 17.0, -39.5, -33.5]
RES = 1 / 32
DT = 0.125                        # RK4 step (days)
# extraction (ContourExtraction.m); min_length in km here (MATLAB: 1.15 deg)
N_LEVELS = 100
MIN_LENGTH_KM = 100.0
DEFICIENCY = 2.5                  # convexity deficiency (%), see README note
PEAK_SIZE = 15                    # LAVD maxima closer than PEAK_SIZE*RES (~0.5 deg) are merged
# ------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--t0", default=T0)
ap.add_argument("--ndays", type=int, default=NDAYS)
ap.add_argument("--deficiency", type=float, default=DEFICIENCY)
ap.add_argument("--peak-size", type=int, default=PEAK_SIZE)
ap.add_argument("--min-length-km", type=float, default=MIN_LENGTH_KM)
args = ap.parse_args()
T0, NDAYS, DEFICIENCY, MIN_LENGTH_KM = args.t0, args.ndays, args.deficiency, args.min_length_km
PEAK_SIZE = args.peak_size

DIR_OUT.mkdir(parents=True, exist_ok=True)
DIR_FIG.mkdir(parents=True, exist_ok=True)
tag = f"{T0.replace('-', '')}_{NDAYS:+d}d_cd{DEFICIENCY:g}"

ds = lavd.run_lavd_aviso(DIR_SSH, T0, NDAYS, SEED_BOX, res=RES, dt=DT)
x, y = ds.lon0.values, ds.lat0.values
bnd = lavd.extract_vortices(ds.LAVD.values, x, y, n_levels=N_LEVELS,
                            min_length=MIN_LENGTH_KM, length_metric="km",
                            deficiency_thresh=DEFICIENCY, peak_size=PEAK_SIZE)
for i, b in enumerate(bnd):
    b["id"] = i
    print(f"  vortex {i}: centre ({b['xp']:.2f}E, {b['yp']:.2f}N), "
          f"peak {b['peak']:.2e} s-1, boundary level {b['level']:.2e}")

ds.attrs["vortices_json"] = json.dumps([{k: (np.asarray(v).tolist() if k in ("x", "y") else float(v))
                                         for k, v in b.items()} for b in bnd])
ds.to_netcdf(DIR_OUT / f"lavd_{tag}.nc")
print("saved", DIR_OUT / f"lavd_{tag}.nc")

# ---------------- quick look ----------------
fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
pc = ax.pcolormesh(x, y, ds.LAVD * 1e5, cmap=cmocean.cm.amp, shading="auto")
for b in bnd:
    ax.plot(b["x"], b["y"], color="#00bcd4", lw=2)
    ax.plot(b["xp"], b["yp"], "o", mfc="#00bcd4", mec="k", ms=4)
    ax.text(b["xp"], b["yp"] + 0.15, str(b["id"]), ha="center", fontsize=8)
ax.plot(*DEPLOY, "*", ms=12, mfc="gold", mec="k", label="drifter deployment 1 Jul")
ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(y))))
ax.set(xlabel="lon", ylabel="lat",
       title=f"LAVD, AVISO, t0 = {T0}, {NDAYS:+d} days, CD $\\leq$ {DEFICIENCY:g}%")
ax.legend(loc="lower left", fontsize=7)
fig.colorbar(pc, ax=ax, shrink=0.7, label=r"LAVD / T  [$10^{-5}$ s$^{-1}$]")
fig.savefig(DIR_FIG / f"lavd_{tag}.png", bbox_inches="tight")
print("saved", DIR_FIG / f"lavd_{tag}.png")
