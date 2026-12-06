"""
Validate lavd.py against the MATLAB Demo2 (2D/examples/Ocean/Demo2.m):
same data, same parameters, same vorticity scheme (mode='matlab').
Compare with Fig. 11-12 of Haller et al. (2016): Agulhas rings near 0-8E, 30-34S.
"""
from pathlib import Path
import time
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import cmocean

import lavd

HERE = Path(__file__).resolve().parent
MAT = HERE / "Lagrangian-Averaged-Vorticity-Deviation-LAVD/2D/data/Ocean_geostrophic_velocity.mat"
FIG = HERE.parents[1] / "figures/LAVD"
FIG.mkdir(parents=True, exist_ok=True)

d = sio.loadmat(MAT)
lon, lat, t = d["lon"].ravel(), d["lat"].ravel(), d["time"].ravel().astype(float)
# UT, VT: (lat, lon, time), deg/day -> GriddedField wants (time, lat, lon)
field = lavd.GriddedField(t, lat, lon, u=np.moveaxis(d["UT"], -1, 0), v=np.moveaxis(d["VT"], -1, 0))

t0, tf = t[0], t[0] + 90
n, m = 390, 210
x = np.linspace(-4, 9, n)
y = np.linspace(-35, -28, m)
XI, YI = np.meshgrid(x, y)
rho = 0.5 * (x[1] - x[0])

tic = time.time()
times = np.linspace(t0, tf, 600)               # Nt = 600 output times, as in Demo2
times, X, Y, left = lavd.advect(field, XI, YI, t0, tf, dt=0.05, t_out=times)
W = lavd.vorticity_along(field, times, X, Y, mode="matlab", rho=rho)
L, IVD = lavd.lavd_from_vorticity(times, W)    # plain mean, as in MATLAB
L = L.reshape(m, n)
print(f"done in {time.time() - tic:.0f} s, {left.sum()} particles left")

bnd = lavd.extract_vortices(L, x, y, n_levels=50, min_length=1.15, deficiency_thresh=1)
for b in bnd:
    print(f"  centre ({b['xp']:.2f}, {b['yp']:.2f}), LAVD peak {b['peak']:.2f}, level {b['level']:.2f}")

fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
pc = ax.pcolormesh(x, y, L, cmap=cmocean.cm.amp, shading="auto")
for b in bnd:
    ax.plot(b["x"], b["y"], "c", lw=2)
    ax.plot(b["xp"], b["yp"], "o", mfc="c", mec="k", ms=4)
ax.set_aspect("equal")
ax.set(xlabel="lon", ylabel="lat", title=f"LAVD (Demo2 data, t0 = {d['date_str'][0]}, 90 d), Python")
fig.colorbar(pc, ax=ax, shrink=0.7, label="LAVD [deg-day units]")
fig.savefig(FIG / "validate_demo2.png", bbox_inches="tight")
print("saved", FIG / "validate_demo2.png")
