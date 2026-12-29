"""
haller_t14.py: copy of haller_dipole.py (15 Dec 2026 version: all drifters, only those touching or
entering the eddy are shown) set up for the MVP transect 14 cyclone. t0 = 10 Jul 2026, before the
drifters reach it (1 Jul drifters inside it 17-26 Jul; transect 14 on 20-21 Jul). Only the parameter
cell and a few dipole-specific lines change (marked "T14"); the method is the same.
    python haller_t14.py --cds 0.001,0.01      # d_max values to test (fractions)

Original description:
Haller et al. (2016, JFM 795) section 10.5 applied to the WHIRLS dipole, starting on the
day the first drifters were launched (1 July 2026), with the convexity deficiency bound
d_max tested at 0.1 % (Haller), 1 %, 2.5 % and 4 %, and the 1 July drifters compared with
the LAVD material vortices and the TOEddies contours of the dipole.

This file is the script version of haller_dipole.ipynb: the notebook is built from this file
(one notebook cell per "# %%" block), so both run the same code. Run the script for the
heavy part (particles, boundary advection); the results are cached in data/LAVD/ and the
notebook (or a second script run) then only redraws the figures.

    python haller_dipole.py                      # t0 = 1 Jul, T = 30 d, 1/8 deg daily
    python haller_dipole.py --T 90               # longer window
    python haller_dipole.py --haller-data        # 1/4 deg, 7-day maps (degraded AVISO)
    python haller_dipole.py --recompute          # ignore the caches

Haller's settings (sec. 10.5), kept as in the paper:
    t1 = t0 + 90 days, dx0 = 1/50 deg, LAVD / IVD maxima closer than 0.2 deg ignored,
    d_max = 1e-3, l_min = 2 pi 20 km, bilinear vorticity for LAVD, cubic for IVD,
    Eulerian vortices = same extraction applied to IVD(x, t0).
Not Haller: d_max = 1, 2.5, 4 % (sensitivity, LAVD only; the IVD vortices keep d_max = 0.1 %),
fixed-step RK4 instead of ode113, 300 contour levels. Seeding and extraction over 6-16E,
maps at t0 drawn over 10-16E (PLOT_EXT).

Outputs (<ftag> = <t0>_<T>d, + _q7d for --haller-data; <cd> = cd0.1, cd1, cd2.5, cd4;
<run> = haller_<t0>_T<T>d, + _quarterdeg-7day for --haller-data: one figure folder per run)
    data/LAVD/haller_dipole_<t0>_+<T>d.nc                LAVD field (cache)
    data/LAVD/haller_dipole_<t0>_+<T>d_boundaries.pkl    boundaries + advected curves (cache)
    figures/LAVD/<run>/haller_dipole_fig10_<ftag>_<cd>.png     LAVD field, Lagrangian boundaries at t0 and t1
    figures/LAVD/<run>/haller_dipole_fig11_<ftag>_<cd>.png     Lagrangian / Eulerian / TOEddies at t0; IVD t0, t1
    figures/LAVD/<run>/haller_dipole_advected_<ftag>.png       dipole boundaries advected (one row per family)
    figures/LAVD/<run>/haller_dipole_dmax_sensitivity_<ftag>.png
    figures/LAVD/<run>/haller_dipole_metrics_<ftag>.csv
    figures/LAVD/<run>/haller_dipole_area_<ftag>.png/.csv  area and length of the dipole LAVD vortices vs time
    figures/LAVD/<run>/haller_drifters_maps_<ftag>_<cd>.png    drifters, LAVD material vortices, TOEddies
    figures/LAVD/<run>/haller_drifters_timeseries_<ftag>_<cd>.png
    figures/LAVD/<run>/haller_drifters_inside_<ftag>_<cd>.csv  % of drifters inside each eddy, per day
"""

# %%
from pathlib import Path
import argparse
import json
import pickle

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import cmocean
from matplotlib.path import Path as MplPath
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import ConvexHull

import lavd
import drifters_io

# %% [markdown]
# ## Paths and parameters
# Edit this cell to change the run. With the script, `--t0`, `--T`, `--haller-data` and
# `--recompute` override the values here.

# %%
import os
BASE = Path(os.environ.get("WHIRLS_BASE", "/Users/emmagurcan/Documents/France/ENS/Speich/WHIRLS"))
DIR_SSH = BASE / "data/SSH/april_nov"
DIR_TOE = BASE / "data/TOEDDIES/TOEDDIES_better_ADT"   # TOEddies contours at t0 (better ADT)
DIR_TOE_DAILY = BASE / "data/TOEDDIES/AVISO_BIG"       # TOEddies every day (to follow the dipole)
DIR_OUT = BASE / "data/LAVD"
FIG_ROOT = BASE / "figures/LAVD"                     # one sub-folder per run (DIR_FIG below)

# ---------------- Haller et al. (2016) sec. 10.5 ----------------
T_DAYS = 30
RES = 1 / 50                     # dx0
PEAK_SEP_DEG = 0.2               # maxima closer than this are ignored
D_MAX = 1e-3                     # Haller's convexity deficiency bound (fraction)
L_MIN_KM = 2 * np.pi * 20.0      # arclength threshold
# ---------------- this study ----------------
T0 = "2026-07-10"                # T14: before the drifters reach the cyclone (17-26 Jul) and transect 14 (20-21 Jul)
EVENT = "all"                    # drifters compared with the vortices: "all" (every deployment) or one event, e.g. "2026-07-01"
CD_LIST = (1e-3, 1e-2, 2.5e-2, 4e-2)   # d_max tested for the LAVD vortices (1e-3 = Haller)
CD_IVD = D_MAX                   # d_max for the Eulerian (IVD) vortices
BOX = [10.0, 18.0, -43.5, -37.0]  # T14   # particle seeding box = area where the vortices are extracted
PLOT_EXT = [11.0, 17.5, -43.0, -37.5]  # T14   # extent of the t0 maps (plotting only, no effect on the run)
DT = 0.125                       # RK4 step (days)
N_LEVELS = 300                   # LAVD contour levels between min and max over BOX
N_PTS = 1000                     # initial points per material curve
SEG_MAX_DEG = 0.05               # advected curves are refined daily: segments > 0.05 deg get new points
MAX_PTS = 400_000                # per curve
SNAP_DAYS = (30, 60, 90)         # columns of the advected-boundaries figure (<= T_DAYS)
MAP_DAYS = (1, 5, 10, 20, 30)    # panels of the drifter maps
N_DRIFT_DAYS = 30                # how long the drifters are followed
TOE_CONTOUR = "max_speed_contour"   # TOEddies contour for the drifter inside test ("outermost_contour")
TOUCH_KM = 10.0                  # a drifter "touches" an eddy when closer than this to its TOEddies TOE_CONTOUR
DRIFT_EXT = [9.0, 22.0, -44.0, -36.5]  # T14   # extent of the drifter maps
DEGRADE = False                  # True: 1/4 deg, 7-day maps (= --haller-data)
RECOMPUTE = False                # True: ignore the caches (= --recompute)

C_LAG, C_EUL, C_TOE = "#D55E00", "#009E73", "#0072B2"   # Okabe-Ito
C_AC, C_CYC, C_VIRT, C_LAVD = "#CC3311", "#0072B2", "#E69F00", "#009E73"   # anticyclones red, cyclones blue
# eddies discussed, with their centre at t0 (LAVD centres on 1 Jul). On 17 Jul they are:
# dipole cyclone (12.85, -37.0), dipole anticyclone (11.0, -37.3), 9E cyclone (8.9, -38.4)
# T14: the cyclone that MVP transect 14 ends in (TOEddies better-ADT cyclone 17 at 14.19E 40.19S on 20 Jul);
# on 10 Jul its TOEddies extremum is at 14.69E 39.94S and its max-speed contour centroid near 14.2E 39.9S
TARGETS = {"T14 cyclone": dict(xy=(14.45, -39.95), pol="cyclone", color=C_CYC)}
DIPOLE = ("T14 cyclone",)   # T14   # eddies compared with the drifters

# %%
# command line (ignored in Jupyter: parse_known_args skips the kernel's arguments)
ap = argparse.ArgumentParser()
ap.add_argument("--t0", default=T0)
ap.add_argument("--T", type=int, default=T_DAYS, help="integration time (days)")
ap.add_argument("--recompute", action="store_true")
ap.add_argument("--cds", default=None, help="T14: comma-separated d_max values (fractions)")
ap.add_argument("--haller-data", action="store_true",
                help="degrade AVISO to Haller's data: 1/4 deg (2x2 block mean of ADT), one map every "
                     "7 days, geostrophic velocity from ADT (Haller eq. 10.8-10.9)")
args, _ = ap.parse_known_args()
T_DAYS = args.T
DEGRADE = DEGRADE or args.haller_data
RECOMPUTE = RECOMPUTE or args.recompute
if args.cds:
    CD_LIST = tuple(float(c) for c in args.cds.split(","))
SNAP_DAYS = tuple(d for d in SNAP_DAYS if d <= T_DAYS) or (T_DAYS,)
MAP_DAYS = tuple(d for d in MAP_DAYS if d <= N_DRIFT_DAYS)

t0 = pd.Timestamp(args.t0)
t1 = t0 + pd.Timedelta(days=T_DAYS)
T_LOAD = max(T_DAYS, N_DRIFT_DAYS)           # velocity needed for the drifters too
tag = f"{t0:%Y%m%d}_+{T_DAYS}d" + ("_q7d" if DEGRADE else "")
ftag = f"{t0:%Y%m%d}_{T_DAYS}d" + ("_q7d" if DEGRADE else "")
DATA_LABEL = "AVISO 1/4 deg, 7-day (degraded)" if DEGRADE else "AVISO 1/8 deg"
DIR_OUT.mkdir(parents=True, exist_ok=True)
DIR_FIG = FIG_ROOT / (f"haller_{t0:%Y%m%d}_T{T_DAYS}d" + ("_quarterdeg-7day" if DEGRADE else ""))
DIR_FIG.mkdir(parents=True, exist_ok=True)
f_nc = DIR_OUT / f"haller_dipole_{tag}.nc"
f_pkl = DIR_OUT / f"haller_dipole_{tag}_boundaries.pkl"


def cdtag(cd):
    return f"cd{100 * cd:g}"                 # 1e-3 -> cd0.1, 2.5e-2 -> cd2.5


def lavd_fam(cd):
    return f"LAVD_{cdtag(cd)}"


print(f"t0 = {t0:%Y-%m-%d}, T = {T_DAYS} d, {DATA_LABEL}, d_max tested: {[f'{100 * c:g} %' for c in CD_LIST]}")

# %%
# ---------------------------------------------------------------------------
def resample_closed(x, y, n):
    """n points equally spaced in arclength along a closed curve."""
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    si = np.linspace(0, s[-1], n + 1)
    return np.interp(si, s, x), np.interp(si, s, y)


def broken(x, y, jump=0.5):
    """For drawing: NaN-break segments longer than `jump` deg (points frozen at the
    domain edge after leaving it would otherwise draw long straight lines)."""
    x, y = np.asarray(x, float).copy(), np.asarray(y, float).copy()
    j = np.flatnonzero(np.hypot(np.diff(x), np.diff(y)) > jump)
    return np.insert(x, j + 1, np.nan), np.insert(y, j + 1, np.nan)


def length_km(x, y):
    return lavd._arclength(np.asarray(x), np.asarray(y), "km")


def deficiency(x, y):
    """Convexity deficiency (hull area - area) / area, as a fraction."""
    area = 0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))
    return (ConvexHull(np.column_stack([x, y])).volume - area) / area


def cubic_ivd(zeta2d, lat, lon, lat_q, lon_q, zbar):
    """IVD(x, t) = |zeta(x, t) - <zeta>(t)| with cubic-spline vorticity (Haller sec. 9)."""
    spl = RectBivariateSpline(lat, lon, zeta2d, kx=3, ky=3)
    return np.abs(spl(lat_q, lon_q) - zbar), spl


def refine(x, y):
    """Insert points (linear) where neighbours are more than SEG_MAX_DEG apart."""
    if len(x) >= MAX_PTS:
        return x, y
    d = np.hypot(np.diff(x) * np.cos(np.deg2rad(y[:-1])), np.diff(y))
    n_new = np.clip(np.ceil(d / SEG_MAX_DEG).astype(int), 1, None)
    if (n_new == 1).all():
        return x, y
    f = np.concatenate([np.arange(k) / k for k in n_new])
    i = np.repeat(np.arange(len(d)), n_new)
    xn = x[i] + f * (x[i + 1] - x[i])
    yn = y[i] + f * (y[i + 1] - y[i])
    return np.r_[xn, x[-1]], np.r_[yn, y[-1]]

# %% [markdown]
# ## Velocity field
# Loaded from t0 to t0 + max(T, N_DRIFT_DAYS) on a box 20 deg larger than BOX (the Agulhas
# carries particles far in 90 days).

# %%
vel_box = [BOX[0] - 20, min(BOX[1] + 28, 45.0), BOX[2] - 20, BOX[3] + 20]
t_load = t0 + pd.Timedelta(days=T_LOAD)
print(f"loading AVISO {t0:%Y-%m-%d} -> {t_load:%Y-%m-%d}, box {vel_box}")
ds = lavd.load_aviso(DIR_SSH, t0, t_load, vel_box)
if DEGRADE:
    # 1/4 deg: 2x2 block mean (a block touching land is land)
    ds = ds[["adt"]].coarsen(latitude=2, longitude=2, boundary="trim").mean(skipna=False)
    # 7-day sampling: t0, t0+7, ..., covering t_load
    keep = [t0 + pd.Timedelta(days=7 * k) for k in range(int(np.ceil(T_LOAD / 7)) + 1)]
    ds = ds.sel(time=keep)
    # geostrophic velocity from ADT on the sphere (Haller eq. 10.8-10.9)
    g, OMEGA = 9.81, 7.2921e-5
    phi = np.deg2rad(ds.latitude.values)[:, None]
    f = 2 * OMEGA * np.sin(phi)
    eta = ds.adt.values
    deta_dphi = np.gradient(eta, phi[:, 0], axis=1)
    deta_dlam = np.gradient(eta, np.deg2rad(ds.longitude.values), axis=2)
    ds["ugos"] = (ds.adt.dims, -g / (f * lavd.R_EARTH) * deta_dphi)
    ds["vgos"] = (ds.adt.dims, g / (f * lavd.R_EARTH * np.cos(phi)) * deta_dlam)
    print(f"Haller data: {ds.sizes['latitude']} x {ds.sizes['longitude']} at 1/4 deg, "
          f"{ds.sizes['time']} maps every 7 days")
field, _ = lavd.aviso_field(ds, t_ref=t0)
k0 = int(np.argmin(np.abs(field.t - 0)))
k1 = int(np.argmin(np.abs(field.t - T_DAYS)))
glon, glat = field.lon, field.lat

lon0 = np.arange(BOX[0], BOX[1] + RES / 2, RES)
lat0 = np.arange(BOX[2], BOX[3] + RES / 2, RES)
XI, YI = np.meshgrid(lon0, lat0)

# %% [markdown]
# ## Particles and LAVD (slow: a few minutes; cached in data/LAVD/)

# %%
cached = False
if f_nc.exists() and not RECOMPUTE:
    with xr.open_dataset(f_nc) as o:
        out = o.load()
    cached = (np.isclose(out.attrs.get("res_deg", -1), RES)
              and np.allclose(np.atleast_1d(out.attrs.get("seed_box", [0])), BOX)
              and np.isclose(out.attrs.get("rk4_dt_days", -1), DT))
    if not cached:
        print(f"{f_nc.name} was made with other RES / BOX / DT: recomputing")
if cached:
    print("reading", f_nc)
    LAVD = out.LAVD.values
    valid = out.valid.values
    zbar = out.zbar.values
else:
    print(f"{XI.size} particles ({len(lon0)} x {len(lat0)}), RK4 dt = {DT} d")
    times, X, Y, left = lavd.advect(field, XI, YI, 0.0, float(T_DAYS), dt=DT)
    W = lavd.vorticity_along(field, times, X, Y, mode="grid")      # bilinear (Haller)
    ocean0 = ~np.isnan(ds.ugos.isel(time=k0).interp(
        longitude=xr.DataArray(XI.ravel()), latitude=xr.DataArray(YI.ravel())).values)
    valid = (ocean0 & ~left)
    wts = np.where(valid, np.cos(np.deg2rad(YI.ravel())), 0.0)
    zbar = (W * wts).sum(1) / wts.sum()                               # <zeta>(t) over U(t)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    LAVD = trapz(np.abs(W - zbar[:, None]), times * lavd.DAY, axis=0)  # dimensionless (s^-1 * s)
    LAVD = np.where(valid, LAVD, np.nan).reshape(XI.shape)
    valid = valid.reshape(XI.shape)
    X1, Y1 = X[-1].reshape(XI.shape), Y[-1].reshape(XI.shape)
    out = xr.Dataset(
        {"LAVD": (("lat0", "lon0"), LAVD, {"long_name": f"LAVD_t0^t0+{T_DAYS}d", "units": "1"}),
         "valid": (("lat0", "lon0"), valid),
         "lon1": (("lat0", "lon0"), X1.astype(np.float32), {"long_name": "longitude at t1"}),
         "lat1": (("lat0", "lon0"), Y1.astype(np.float32), {"long_name": "latitude at t1"}),
         "zbar": (("time",), zbar, {"long_name": "<zeta>(t) over the advected domain", "units": "s-1"})},
        coords={"lon0": lon0, "lat0": lat0, "time": t0 + pd.to_timedelta(times, unit="D")},
        attrs={"reference": "Haller et al. 2016 JFM 795, sec. 10.5", "t0": str(t0.date()),
               "T_days": T_DAYS, "res_deg": RES, "rk4_dt_days": DT, "seed_box": BOX,
               "vel_box": vel_box, "n_left_domain": int(left.sum()), "source": str(DIR_SSH),
               "degraded_quarter_deg_7day": int(DEGRADE)})
    out.to_netcdf(f_nc)
    print("saved", f_nc)
    del X, Y, W

# IVD at t0 on the seed grid (cubic), masked on land only
IVD0, spl0 = cubic_ivd(field.fields["zeta"][k0], glat, glon, lat0, lon0, zbar[0])
ocean_seed = ~np.isnan(ds.ugos.isel(time=k0).interp(longitude=lon0, latitude=lat0).values)
IVD0[~ocean_seed] = np.nan

# %% [markdown]
# ## Vortex boundaries at t0
# Algorithm 1, steps (ii)-(iii): LAVD vortices for each d_max of CD_LIST, IVD vortices with
# CD_IVD, and the TOEddies contours of t0.

# %%
kw = dict(n_levels=N_LEVELS, min_length=L_MIN_KM, length_metric="km",
          peak_radius=PEAK_SEP_DEG / RES)
bLAVD = {}
for cd in CD_LIST:
    print(f"Lagrangian (LAVD), d_max = {cd:g}" + ("  [Haller]" if cd == D_MAX else "  [not Haller]"))
    bLAVD[cd] = lavd.extract_vortices(LAVD, lon0, lat0, deficiency_thresh=cd * 100, **kw)
print(f"Eulerian (IVD at t0), d_max = {CD_IVD:g}:")
bE = lavd.extract_vortices(IVD0, lon0, lat0, deficiency_thresh=CD_IVD * 100, **kw)


def polarity(xc, yc):
    z = spl0(yc, xc)[0, 0]
    return "cyclone" if z * yc > 0 else "anticyclone"     # SH cyclone: zeta < 0


def read_toe(day):
    """TOEddies (better ADT) max-speed and outermost contours of `day` centred in BOX."""
    rows = []
    for kind, pol in (("cyclones", "cyclone"), ("anticyclones", "anticyclone")):
        for cont, name in (("maxspeed", "max-speed"), ("outcontour", "outermost")):
            f = DIR_TOE / f"{day:%Y%m%d}_{kind}_{cont}.geojson"
            if not f.exists():
                continue
            g = gpd.read_file(f)
            for _, r in g.iterrows():
                if r.get("r_eq_area", 1) is not None and r.get("r_eq_area", 1) < 0:
                    continue
                geom = r.geometry
                geoms = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
                for p in geoms:
                    xy = np.asarray(p.exterior.coords)
                    cx, cy = xy[:, 0].mean(), xy[:, 1].mean()
                    if BOX[0] < cx < BOX[1] and BOX[2] < cy < BOX[3]:
                        rows.append(dict(x=xy[:, 0], y=xy[:, 1], pol=pol, contour=name,
                                         eddy_index=int(r["eddy_index"]), xp=cx, yp=cy))
    return rows


bT = read_toe(t0)
print(f"TOEddies at t0: {len(bT)} contours in the box")

families = []
for fam, lst in ([(lavd_fam(cd), bLAVD[cd]) for cd in CD_LIST] + [("Eulerian", bE), ("TOEddies", bT)]):
    for i, b in enumerate(lst):
        b["family"] = fam
        b["id"] = i
        if fam != "TOEddies":
            b["pol"] = polarity(b["xp"], b["yp"])
            b["contour"] = "IVD" if fam == "Eulerian" else "LAVD"
        families.append(b)
for b in families:
    print(f"  {b['family']:10s} {b['id']:2d} {b['pol']:11s} {b['contour']:10s} "
          f"centre {b['xp']:6.2f}E {b['yp']:6.2f}N  L = {length_km(b['x'], b['y']):5.0f} km")


def pick(fam, contour=None):
    """For each target eddy, the boundary of `fam` (same polarity) whose t0 centre is
    closest to the target centre (< 0.6 deg)."""
    out_ = {}
    for name, tg in TARGETS.items():
        (cx, cy), best, dmin = tg["xy"], None, 0.6
        for b in families:
            if b["family"] != fam or (contour and b["contour"] != contour) or b["pol"] != tg["pol"]:
                continue
            d = np.hypot((b["xp"] - cx) * np.cos(np.deg2rad(cy)), b["yp"] - cy)
            if d < dmin:
                best, dmin = b, d
        if best is not None:
            out_[name] = best
    return out_


ROWS = [(lavd_fam(cd), None) for cd in CD_LIST] + [("Eulerian", None), ("TOEddies", "max-speed")]
picked = {fam: pick(fam, cont) for fam, cont in ROWS}
# T14: d_max used for the area and drifter figures = smallest d_max that finds the T14 cyclone
CD_FOCUS = next((cd for cd in sorted(CD_LIST) if DIPOLE[0] in picked[lavd_fam(cd)]), max(CD_LIST))
print(f"d_max used for the area / drifter figures: {CD_FOCUS:g}")
for fam, ps in picked.items():
    for name, b in ps.items():
        b["target"] = name
    found = ", ".join(f"{n} (id {b['id']})" for n, b in ps.items()) or "none"
    print(f"{fam:12s} target eddies found: {found}")

# %% [markdown]
# ## Advection of all t0 boundaries (material curves) to t1
# Slow: the curves are refined every day so that the filaments stay resolved. Cached in
# data/LAVD/*_boundaries.pkl (recomputed if the parameters change).

# %%
cache_key = dict(t0=str(t0.date()), T=T_DAYS, res=RES, box=BOX, dt=DT, cds=list(CD_LIST),
                 cd_ivd=CD_IVD, n_levels=N_LEVELS, l_min=L_MIN_KM, peak=PEAK_SEP_DEG,
                 snap=list(SNAP_DAYS), maps=list(MAP_DAYS), degrade=DEGRADE, n_pts=N_PTS,
                 seg=SEG_MAX_DEG, max_pts=MAX_PTS, targets={k: v["xy"] for k, v in TARGETS.items()})
adv = None
if f_pkl.exists() and not RECOMPUTE and cached:
    with open(f_pkl, "rb") as fh:
        adv = pickle.load(fh)
    if adv.get("key") != cache_key:
        print(f"{f_pkl.name} was made with other parameters: recomputing")
        adv = None
if adv is not None:
    print("reading", f_pkl)
    for b, a in zip(families, adv["curves"]):
        b.update(a)
else:
    # snapshots kept: SNAP_DAYS for the target eddies, MAP_DAYS for every LAVD vortex
    keep_days = [set(SNAP_DAYS) | set(MAP_DAYS) if "target" in b else set() for b in families]
    for j, b in enumerate(families):
        if b["contour"] == "LAVD":
            keep_days[j] |= set(MAP_DAYS)
    print(f"advecting {len(families)} boundaries (daily refinement) ...")
    curves = [resample_closed(np.asarray(b["x"]), np.asarray(b["y"]), N_PTS) for b in families]
    cen = (np.array([b["xp"] for b in families]), np.array([b["yp"] for b in families]))
    for day in range(T_DAYS):
        xa = np.concatenate([c[0] for c in curves] + [cen[0]])
        ya = np.concatenate([c[1] for c in curves] + [cen[1]])
        _, XA, YA, _ = lavd.advect(field, xa, ya, float(day), float(day + 1), dt=DT,
                                   t_out=np.array([day + 1.0]), verbose=False)
        pos, new = 0, []
        for c in curves:
            n = len(c[0])
            new.append(refine(XA[0, pos:pos + n], YA[0, pos:pos + n]))
            pos += n
        curves, cen = new, (XA[0, pos:], YA[0, pos:])
        for j, b in enumerate(families):
            if day + 1 in keep_days[j]:
                b.setdefault("snap", {})[day + 1] = (curves[j][0].astype(np.float32),
                                                     curves[j][1].astype(np.float32),
                                                     cen[0][j], cen[1][j])
        if (day + 1) % 15 == 0:
            print(f"  day {day + 1}: {sum(len(c[0]) for c in curves)} points on the curves")
    for j, b in enumerate(families):
        b["x1"], b["y1"] = curves[j][0].astype(np.float32), curves[j][1].astype(np.float32)
        b["xp1"], b["yp1"] = cen[0][j], cen[1][j]
    with open(f_pkl, "wb") as fh:
        pickle.dump({"key": cache_key,
                     "curves": [{k: b[k] for k in ("x1", "y1", "xp1", "yp1", "snap") if k in b}
                                for b in families]}, fh, protocol=4)
    print("saved", f_pkl)

# %% [markdown]
# ## Coherence metrics
# Length, stretch L1/L0, convexity deficiency at t0 and t1, area, and the % of each eddy's t0
# area inside a LAVD vortex of the same polarity (one column per d_max).

# %%
inside0 = {}
rows = []
for b in families:
    m0 = lavd.particles_inside(b, XI, YI) & valid.ravel()
    inside0[(b["family"], b["id"])] = m0
    L0, L1 = length_km(b["x"], b["y"]), length_km(b["x1"], b["y1"])
    rows.append(dict(family=b["family"], id=b["id"], polarity=b["pol"], contour=b["contour"],
                     target=b.get("target", ""),
                     lon0=b["xp"], lat0=b["yp"], lon1=b["xp1"], lat1=b["yp1"],
                     length_t0_km=L0, length_t1_km=L1, stretch=L1 / L0,
                     cd_t0_pct=100 * deficiency(b["x"], b["y"]),
                     cd_t1_pct=100 * deficiency(b["x1"], b["y1"]),
                     area_t0_km2=m0.sum() * (RES * 111.195) ** 2 * np.cos(np.deg2rad(b["yp"]))))
met = pd.DataFrame(rows)
for i, r in met.iterrows():
    m = inside0[(r["family"], r["id"])]
    for cd in CD_LIST:
        lag = [inside0[(lavd_fam(cd), b["id"])] for b in families
               if b["family"] == lavd_fam(cd) and b["pol"] == r["polarity"]]
        met.loc[i, f"pct_in_{lavd_fam(cd)}"] = (100 * (m & np.any(lag, axis=0)).sum() / max(m.sum(), 1)
                                                if lag else 0.0)
pd.set_option("display.width", 220)
print(met[met["target"] != ""].round(2).to_string())
met.to_csv(DIR_FIG / f"haller_dipole_metrics_{ftag}.csv", index=False)
print("saved", DIR_FIG / f"haller_dipole_metrics_{ftag}.csv")

# %% [markdown]
# ## Figures (Haller Fig. 10 / 11 analogues)

# %%
def setup(ax, ext):
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(ext[2:]))))
    ax.set_xlabel("Longitude (deg.)")
    ax.set_ylabel("Latitude (deg.)")


def draw_land(ax, k):
    m = np.isnan(ds.ugos.values[k])
    ax.contourf(glon, glat, m, levels=[0.5, 1.5], colors="0.75", zorder=5)


def draw_family(ax, fam, when="t0", color=None, lw=1.6, label_ids=False):
    for b in families:
        if b["family"] != fam:
            continue
        x, y = (b["x"], b["y"]) if when == "t0" else broken(b["x1"], b["y1"])
        ls = "--" if b["contour"] == "outermost" else "-"
        ax.plot(x, y, color=color, lw=lw, ls=ls, zorder=6)
        xp, yp = (b["xp"], b["yp"]) if when == "t0" else (b["xp1"], b["yp1"])
        ax.plot(xp, yp, "o" if b["pol"] == "cyclone" else "s", ms=4, mfc=color, mec="k",
                mew=0.5, zorder=7)
        if label_ids:
            ax.text(xp + 0.08, yp + 0.08, str(b["id"]), fontsize=7, color=color, zorder=8, clip_on=True)


ext0 = PLOT_EXT
allx = np.concatenate([b["x1"] for b in families] + [np.array(BOX[:2])])
ally = np.concatenate([b["y1"] for b in families] + [np.array(BOX[2:])])
ok = np.isfinite(allx) & np.isfinite(ally)
# ext1 = [max(np.floor(np.percentile(allx[ok], 0.5)) - 0.5, vel_box[0]),
#         min(np.ceil(np.percentile(allx[ok], 99.5)) + 0.5, vel_box[1]),
#         max(np.floor(np.percentile(ally[ok], 0.5)) - 0.5, vel_box[2]),
#         min(np.ceil(np.percentile(ally[ok], 99.5)) + 0.5, vel_box[3])]
ext1 = [9, 20, -42, -33]
print("t1 plotting extent", ext1)

# IVD at t1 over ext1, with the vorticity at exactly t1 (linear in time between maps)
lon_t1 = np.arange(ext1[0], ext1[1] + RES / 2, RES)
lat_t1 = np.arange(ext1[2], ext1[3] + RES / 2, RES)
ka = int(np.searchsorted(field.t, T_DAYS, side="right") - 1)
kb = min(ka + 1, len(field.t) - 1)
wb = 0.0 if kb == ka else (T_DAYS - field.t[ka]) / (field.t[kb] - field.t[ka])
zeta_t1 = (1 - wb) * field.fields["zeta"][ka] + wb * field.fields["zeta"][kb]
IVD1, _ = cubic_ivd(zeta_t1, glat, glon, lat_t1, lon_t1, zbar[-1])
land1 = np.isnan(ds.ugos.isel(time=k1).interp(longitude=lon_t1, latitude=lat_t1).values)
IVD1[land1] = np.nan
adt0 = ds.adt.values[k0]

f10 = 1e5
leg_pol = [mlines.Line2D([], [], ls="", marker="o", mfc="w", mec="k", label="cyclone centre"),
           mlines.Line2D([], [], ls="", marker="s", mfc="w", mec="k", label="anticyclone centre")]


def cd_label(cd):
    return f"d_max = {cd:g} ({100 * cd:g} %)" + (" [Haller]" if cd == D_MAX else "")

# %%
# ---- Figure 10 analogue, one per d_max -------------------------------------------
fig, axs = plt.subplots(len(CD_LIST), 2, figsize=(8, 3.3 * len(CD_LIST)), dpi=150, gridspec_kw=dict(width_ratios=[1, 1.15]))
axs_iter = 0
for cd in CD_LIST:
    fam = lavd_fam(cd)
    ax = axs[axs_iter, 0]
    pc = ax.pcolormesh(lon0, lat0, LAVD, cmap=cmocean.cm.amp, shading="auto", rasterized=True)
    draw_family(ax, fam, "t0", color="#56B4E9", lw=2, label_ids=True)
    setup(ax, ext0)
    fig.colorbar(pc, ax=ax, shrink=0.75, label=r"LAVD$_{t_0}^{t_0+T}$")
    ax.set_title(f"LCS, d_max = {cd}",
                 fontsize=9)
    ax = axs[axs_iter, 1]
    draw_land(ax, k1)
    dip = [picked[fam][n] for n in DIPOLE if n in picked[fam]]   # dipole AC / C only
    for b in dip:
        ax.plot(b["x"], b["y"], color=C_LAG, lw=1.6)
        ax.plot(*broken(b["x1"], b["y1"]), color="k", lw=1.0)
        ax.plot([b["xp"], b["xp1"]], [b["yp"], b["yp1"]], ":", color="0.4", lw=0.8)
        ax.plot(b["xp1"], b["yp1"], "o" if b["pol"] == "cyclone" else "s", ms=4, mfc="k", mec="k")
        ax.text(b["xp1"] + 0.1, b["yp1"] + 0.1, str(b["id"]), fontsize=7)
    if not dip:
        ax.text(0.5, 0.5, f"No dipole LAVD vortex\nat d_max = {cd:g}",
                transform=ax.transAxes, ha="center", va="center", fontsize=11, color=C_LAG)
    setup(ax, ext1)
    ax.legend(handles=[mlines.Line2D([], [], color=C_LAG, label=f"t0 = {t0:%d %b}"),
                       mlines.Line2D([], [], color="k", label=f"t1 = t0 + {T_DAYS} d ({t1:%d %b})")] + leg_pol,
              fontsize=5, loc="upper right")
    ax.set_title(f"Dipole LCS boundaries at t0 and t1, d_max = {cd}", fontsize=9)
    axs_iter +=1

fig.suptitle(f"{DATA_LABEL}; t0 = {t0:%d %b %Y}, T = {T_DAYS} d", y=1.01, fontsize=10)
fig.tight_layout()
f = DIR_FIG / f"haller_dipole_fig10_all_{ftag}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %%
# ---- Figure 10 analogue, one per d_max -------------------------------------------
for cd in CD_LIST:
    fam = lavd_fam(cd)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), dpi=150, gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axs[0]
    pc = ax.pcolormesh(lon0, lat0, LAVD, cmap=cmocean.cm.amp, shading="auto", rasterized=True)
    draw_family(ax, fam, "t0", color="#56B4E9", lw=2, label_ids=True)
    setup(ax, ext0)
    fig.colorbar(pc, ax=ax, shrink=0.75, label=r"LAVD$_{t_0}^{t_0+T}$")
    ax.set_title(f"(a) Rotationally coherent Lagrangian vortices, t0 = {t0:%d %b %Y}, T = {T_DAYS} d",
                 fontsize=9)
    ax = axs[1]
    draw_land(ax, k1)
    for b in families:
        if b["family"] == fam:
            ax.plot(b["x"], b["y"], color=C_LAG, lw=1.6)
            ax.plot(*broken(b["x1"], b["y1"]), color="k", lw=1.0)
            ax.plot([b["xp"], b["xp1"]], [b["yp"], b["yp1"]], ":", color="0.4", lw=0.8)
            ax.plot(b["xp1"], b["yp1"], "o" if b["pol"] == "cyclone" else "s", ms=4, mfc="k", mec="k")
            ax.text(b["xp1"] + 0.1, b["yp1"] + 0.1, str(b["id"]), fontsize=7)
    if not bLAVD[cd]:
        ax.text(0.5, 0.5, f"No LAVD contour satisfies\nd_max = {cd:g}, l_min = {L_MIN_KM:.0f} km",
                transform=ax.transAxes, ha="center", va="center", fontsize=11, color=C_LAG)
    setup(ax, ext1)
    ax.legend(handles=[mlines.Line2D([], [], color=C_LAG, label=f"t0 = {t0:%d %b}"),
                       mlines.Line2D([], [], color="k", label=f"t1 = t0 + {T_DAYS} d ({t1:%d %b})")] + leg_pol,
              fontsize=7, loc="lower left")
    ax.set_title("(b) Initial (red) and final (black) Lagrangian vortex boundaries", fontsize=9)
    fig.suptitle(f"{DATA_LABEL}; {cd_label(cd)}", y=1.01, fontsize=10)
    fig.tight_layout()
    f = DIR_FIG / f"haller_dipole_fig10_{ftag}_{cdtag(cd)}.png"
    fig.savefig(f, bbox_inches="tight")
    plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
    print("saved", f)

# %%
# ---- Figure 11 analogue, one per d_max (only panel a changes) -----------------------
vmax = np.nanpercentile(IVD0, 99.5) * f10
for cd in CD_LIST:
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.2), dpi=150, gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    ax = axs[0]
    ax.contour(glon, glat, adt0, levels=np.arange(-1, 2, 0.05), colors="0.75", linewidths=0.5)
    draw_family(ax, "TOEddies", "t0", color=C_TOE, lw=1.3)
    draw_family(ax, "Eulerian", "t0", color=C_EUL, lw=1.8)
    draw_family(ax, lavd_fam(cd), "t0", color=C_LAG, lw=2.2)
    setup(ax, ext0)
    ax.legend(handles=[mlines.Line2D([], [], color=C_LAG, lw=2, label=f"Lagrangian (LAVD), {cd_label(cd)}"),
                       mlines.Line2D([], [], color=C_EUL, lw=2, label=f"Eulerian (IVD), d_max = {CD_IVD:g}"),
                       mlines.Line2D([], [], color=C_TOE, label="TOEddies max-speed"),
                       mlines.Line2D([], [], color=C_TOE, ls="--", label="TOEddies outermost"),
                       mlines.Line2D([], [], color="0.75", lw=0.5, label="ADT, 5 cm")] + leg_pol,
              fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3, frameon=False)
    ax.set_title(f"(a) Lagrangian, Eulerian and TOEddies vortices at t0 = {t0:%d %b %Y}", fontsize=9)
    ax = axs[1]
    pc = ax.pcolormesh(lon0, lat0, IVD0 * f10, cmap=cmocean.cm.amp, vmin=0, vmax=vmax,
                       shading="auto", rasterized=True)
    draw_family(ax, "Eulerian", "t0", color="#56B4E9", lw=2, label_ids=True)
    setup(ax, ext0)
    ax.set_title(r"(b) Eulerian vortices and IVD$(x, t_0)$", fontsize=9)
    fig.colorbar(pc, ax=ax, shrink=0.75, label=r"IVD [$10^{-5}$ s$^{-1}$]")
    ax = axs[2]
    pc = ax.pcolormesh(lon_t1, lat_t1, IVD1 * f10, cmap=cmocean.cm.amp, vmin=0, vmax=vmax,
                       shading="auto", rasterized=True)
    draw_land(ax, k1)
    draw_family(ax, "Eulerian", "t1", color="#56B4E9", lw=1.2, label_ids=True)
    setup(ax, ext1)
    ax.set_title(rf"(c) Eulerian vortices advected to $t_1$ = {t1:%d %b %Y}, IVD$(x, t_1)$", fontsize=9)
    fig.colorbar(pc, ax=ax, shrink=0.75, label=r"IVD [$10^{-5}$ s$^{-1}$]")
    fig.suptitle(f"{DATA_LABEL}; LAVD {cd_label(cd)}", y=1.01, fontsize=10)
    fig.tight_layout()
    f = DIR_FIG / f"haller_dipole_fig11_{ftag}_{cdtag(cd)}.png"
    fig.savefig(f, bbox_inches="tight")
    plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
    print("saved", f)

# %%
# ---- target eddies in each family, advected (rows: LAVD per d_max, IVD, TOEddies) -----
cols_ = [0] + list(SNAP_DAYS)
allp = [b for _, ps in picked.items() for b in ps.values()]
extd = {0: PLOT_EXT}
for d in SNAP_DAYS:
    px = np.concatenate([b["snap"][d][0] for b in allp]) if allp else np.array([np.nan])
    py = np.concatenate([b["snap"][d][1] for b in allp]) if allp else np.array([np.nan])
    okp = np.isfinite(px) & np.isfinite(py)
    extd[d] = ([np.percentile(px[okp], 0.5) - 1, np.percentile(px[okp], 99.5) + 1,
                np.percentile(py[okp], 0.5) - 1, np.percentile(py[okp], 99.5) + 1]
               if okp.any() else ext0)
names = {lavd_fam(cd): f"LAVD, {cd_label(cd)}" for cd in CD_LIST}
names.update({"Eulerian": f"Eulerian (IVD), d_max = {CD_IVD:g}", "TOEddies": "TOEddies max-speed"})
fig, axs = plt.subplots(len(ROWS), len(cols_), figsize=(5 * len(cols_), 4 * len(ROWS)), dpi=120,
                        squeeze=False)
for r, (fam, _) in enumerate(ROWS):
    ps = picked[fam]
    for c, d in enumerate(cols_):
        ax = axs[r, c]
        kd = int(np.argmin(np.abs(field.t - d)))
        ax.contour(glon, glat, ds.adt.values[kd], levels=np.arange(-1, 2, 0.05), colors="0.82",
                   linewidths=0.4)
        draw_land(ax, kd)
        for name, b in ps.items():
            col = TARGETS[name]["color"]
            x, y, xp, yp = (b["x"], b["y"], b["xp"], b["yp"]) if d == 0 else b["snap"][d]
            ax.plot(*broken(x, y), color=col, lw=0.8 if d else 1.8)
            ax.plot(xp, yp, "o" if b["pol"] == "cyclone" else "s", ms=5, mfc=col, mec="k", zorder=7)
            if d:
                st = length_km(x, y) / length_km(b["x"], b["y"])
                ax.text(0.02, 0.97 - 0.07 * list(ps).index(name), f"{name}: L/L0 = {st:,.0f}",
                        transform=ax.transAxes, fontsize=7, color=col, va="top",
                        bbox=dict(fc="w", ec="none", alpha=0.7, pad=1))
        setup(ax, extd[d])
        ax.set_title(f"{names[fam]}, {'t0' if d == 0 else f't0 + {d} d'} "
                     f"({(t0 + pd.Timedelta(days=d)):%d %b})", fontsize=8)
        if not ps:
            ax.text(0.5, 0.5, "no boundary", transform=ax.transAxes, ha="center")
axs[0, 0].legend(handles=[mlines.Line2D([], [], color=tg["color"], lw=2, label=n_)
                          for n_, tg in TARGETS.items()], fontsize=7, loc="lower left")
fig.suptitle(f"Boundaries at t0 advected as material curves ({DATA_LABEL}); "
             "L/L0 = boundary length relative to t0", y=1.0)
fig.tight_layout()
f = DIR_FIG / f"haller_dipole_advected_{ftag}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %%
# ---- LAVD boundaries for each d_max ----------------------------------------------------
fig, axs = plt.subplots(1, len(CD_LIST), figsize=(5.6 * len(CD_LIST), 4.8), dpi=150, squeeze=False)
for ax, cd in zip(axs[0], CD_LIST):
    pc = ax.pcolormesh(lon0, lat0, LAVD, cmap=cmocean.cm.amp, shading="auto", rasterized=True)
    for b in bT:
        if b["contour"] == "max-speed":
            ax.plot(b["x"], b["y"], color=C_TOE, lw=1, ls="-")
    for b in bLAVD[cd]:
        ax.plot(b["x"], b["y"], color="#56B4E9", lw=2)
        ax.plot(b["xp"], b["yp"], "o" if b["pol"] == "cyclone" else "s", ms=3, mfc="#56B4E9", mec="k")
    setup(ax, ext0)
    ax.set_title(f"d_max = {cd}", fontsize=9)
    ax.legend(handles=[mlines.Line2D([], [], color=C_TOE, label=f"TOEddies max-speed contours"),
                    mlines.Line2D([], [], color="#56B4E9", label=f"LAVD boundaries")], fontsize=7, loc="lower left")
fig.colorbar(pc, ax=axs, shrink=0.8, label=r"LAVD$_{t_0}^{t_0+T}$")
fig.suptitle(f"{DATA_LABEL} t0 = {t0:%d %b %Y}, T = {T_DAYS} d", fontsize=10)

f = DIR_FIG / f"haller_dipole_dmax_sensitivity_{ftag}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %% [markdown]
# ## Area of the dipole's LAVD vortices vs time
# Check that a LAVD vortex, followed as a material curve, keeps its area while its boundary
# stretches. Each dipole LAVD boundary (for every d_max that finds it) is advected day by day
# with the same refinement as above; the enclosed area is computed on a sinusoidal (equal-area)
# projection and the length along the curve. Saved in <run>/haller_dipole_area_<ftag>.csv and
# read from there next time if the run settings (saved next to it in .key.json) are unchanged.
# If the numerical curve crosses itself, the shoelace area is no longer the enclosed area:
# a drift in A/A0 then measures the numerical error of the advected boundary.

# %%
def area_km2(x, y):
    """Area enclosed by a closed lon/lat curve (km^2), sinusoidal equal-area projection."""
    R = 6371.0
    px = R * np.deg2rad(x) * np.cos(np.deg2rad(y))
    py = R * np.deg2rad(y)
    px, py = np.r_[px, px[0]], np.r_[py, py[0]]
    return 0.5 * abs(np.dot(px[:-1], py[1:]) - np.dot(px[1:], py[:-1]))


f_area = DIR_FIG / f"haller_dipole_area_{ftag}.csv"
f_area_key = f_area.with_suffix(".key.json")   # settings of the run that wrote f_area
area_key = json.dumps(cache_key, sort_keys=True, default=str)
area_eddies = [(cd, n, b) for cd in CD_LIST for n, b in picked[lavd_fam(cd)].items() if n in DIPOLE]
if not area_eddies:
    area_df = None
    print(f"No dipole eddy is a LAVD vortex for any d_max in {CD_LIST} (T = {T_DAYS} d): no area figure")
elif (f_area.exists() and f_area_key.exists() and not RECOMPUTE
      and f_area_key.read_text() == area_key):
    print("reading", f_area)
    area_df = pd.read_csv(f_area)
else:
    print(f"advecting {len(area_eddies)} dipole LAVD boundaries day by day over {T_DAYS} days ...")
    curves = [resample_closed(np.asarray(b["x"], float), np.asarray(b["y"], float), N_PTS)
              for _, _, b in area_eddies]
    rows = []
    for day in range(T_DAYS + 1):
        for (cd, n, b), (x, y) in zip(area_eddies, curves):
            rows.append(dict(d_max=cd, eddy=n, polarity=b["pol"], day=day,
                             date=(t0 + pd.Timedelta(days=day)).date(),
                             area_km2=area_km2(x, y), length_km=length_km(x, y), n_pts=len(x),
                             at_max_pts=len(x) >= MAX_PTS))
        if day == T_DAYS:
            break
        xa = np.concatenate([c[0] for c in curves])
        ya = np.concatenate([c[1] for c in curves])
        _, XA, YA, _ = lavd.advect(field, xa, ya, float(day), float(day + 1), dt=DT,
                                   t_out=np.array([day + 1.0]), verbose=False)
        pos, new = 0, []
        for c in curves:
            m = len(c[0])
            new.append(refine(XA[0, pos:pos + m], YA[0, pos:pos + m]))
            pos += m
        curves = new
    area_df = pd.DataFrame(rows)
    g = area_df.groupby(["d_max", "eddy"])
    area_df["area_rel"] = area_df["area_km2"] / g["area_km2"].transform("first")
    area_df["length_rel"] = area_df["length_km"] / g["length_km"].transform("first")
    area_df.to_csv(f_area, index=False)
    f_area_key.write_text(area_key)
    print("saved", f_area)

if area_df is not None:
    print(area_df[area_df["day"].isin([0, 5, 10, 20, 30, 60, 90])]
          [["d_max", "eddy", "day", "area_km2", "area_rel", "length_rel", "n_pts"]].round(3).to_string(index=False))

# %%
# ---- figure: area, A/A0 and L/L0 vs time for the dipole, one d_max -----------------------
D_AREA = CD_FOCUS                    # T14 (was 2.5e-2)
rows_ = [(n, TARGETS[n]["pol"]) for n in DIPOLE]   # T14
fig, axs = plt.subplots(2, 3, figsize=(16, 7.5), dpi=150, sharex=True)
for r, (n, pol) in enumerate(rows_):
    col = TARGETS[n]["color"]
    g = (area_df[(area_df["eddy"] == n) & np.isclose(area_df["d_max"], D_AREA)]
         if area_df is not None else pd.DataFrame())
    if g.empty:
        for ax in axs[r]:
            ax.text(0.5, 0.5, f"{n}: no LAVD vortex\nat d_max = {100 * D_AREA:g} %",
                    transform=ax.transAxes, ha="center", va="center", color=col)
        axs[r, 0].set_ylabel(n)
        continue
    g = g.sort_values("day")
    a0, l0 = g["area_km2"].iloc[0], g["length_km"].iloc[0]
    axs[r, 0].plot(g["day"], g["area_km2"], color=col, lw=1.8)
    axs[r, 0].set(ylabel=r"area (km$^2$)", ylim=(0, None),
                  title=f"{n}: area (A0 = {a0:,.0f} km$^2$)")
    axs[r, 1].plot(g["day"], g["area_km2"] / a0, color=col, lw=1.8)
    axs[r, 1].axhline(1, color="k", lw=0.6)
    axs[r, 1].set(ylabel="area / area at t0", title=f"{n}: A / A0")
    axs[r, 2].plot(g["day"], g["length_km"] / l0, color=col, lw=1.8)
    axs[r, 2].set(yscale="log", ylabel="length / length at t0",
                  title=f"{n}: L / L0 (L0 = {l0:,.0f} km)")
    capped = g[g["at_max_pts"]]
    if len(capped):
        for ax in axs[r]:
            ax.axvline(capped["day"].iloc[0], color=col, lw=0.6, ls=":")
for ax in axs[-1]:
    ax.set_xlabel(f"days since t0 = {t0:%d %b %Y}")
fig.suptitle(f"Dipole LAVD vortices, d_max = { D_AREA:g}", fontsize=10)
fig.tight_layout()
f = DIR_FIG / f"haller_dipole_area_3panel_{ftag}_{cdtag(D_AREA)}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %%
# ---- figure: A/A0 and L/L0 vs time, one row per dipole eddy ---------------------------
if area_df is not None:
    eddies = [n for n in DIPOLE if n in set(area_df["eddy"])]
    styles = ["-", "--", "-.", ":"]
    fig, axs = plt.subplots(len(eddies), 2, figsize=(12, 3.8 * len(eddies)), dpi=150,
                            squeeze=False, sharex=True)
    for r, n in enumerate(eddies):
        col = TARGETS[n]["color"]
        # d_max values that give the same t0 boundary (same area and length) share one line
        sub = area_df[area_df["eddy"] == n]
        t0rows = sub[sub["day"] == 0].copy()
        t0rows["key"] = list(zip(t0rows["area_km2"].round(3), t0rows["length_km"].round(3)))
        for i, (_, grp_) in enumerate(t0rows.groupby("key", sort=False)):
            cds = sorted(grp_["d_max"])
            g = sub[sub["d_max"] == cds[0]]
            cdl = ", ".join(f"{100 * c:g}" for c in cds)
            lab = f"d_max = {cdl} %, A0 = {g['area_km2'].iloc[0]:,.0f} km$^2$"
            axs[r, 0].plot(g["day"], 100 * g["area_rel"], styles[i % 4], color=col, lw=1.8, label=lab)
            axs[r, 1].plot(g["day"], g["length_rel"], styles[i % 4], color=col, lw=1.8,
                           label=f"d_max = {cdl} %")
            capped = g[g["at_max_pts"]]
            if len(capped):
                axs[r, 0].axvline(capped["day"].iloc[0], color=col, lw=0.6, ls=":")
        axs[r, 0].axhline(100, color="k", lw=0.6)
        axs[r, 0].set(ylabel="area / area at t0 (%)", title=f"{n}: area enclosed by the LAVD boundary")
        axs[r, 1].set(yscale="log", ylabel="length / length at t0",
                      title=f"{n}: boundary length (same curve)")
        axs[r, 0].legend(fontsize=7)
        axs[r, 1].legend(fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel(f"days since t0 = {t0:%d %b %Y}")
    fig.suptitle(f"Dipole LAVD vortices advected as material curves ({DATA_LABEL}, T = {T_DAYS} d). "
                 "Dotted vertical line: curve reached MAX_PTS (less accurate after)", fontsize=9)
    fig.tight_layout()
    f = DIR_FIG / f"haller_dipole_area_{ftag}.png"
    fig.savefig(f, bbox_inches="tight")
    plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
    print("saved", f)

# %% [markdown]
# ## All drifters vs the dipole's LAVD material vortices and TOEddies
# * Real drifters: cleaned in-water fixes (drifters_clean.py), interpolated to t0 + k days.
# * Inside a LAVD material vortex on day k: the drifter position, advected back to t0 with
#   AVISO, falls inside the t0 LAVD boundary (exact for a material curve, however much it
#   has filamented).
# * Inside TOEddies: the dipole eddies are followed day by day in TOEddies (AVISO_BIG): the
#   centre of the same polarity closest to the previous day's (< 0.5 deg); a drifter is
#   inside if it lies in that eddy's TOE_CONTOUR of the day.
# * Virtual drifters: AVISO particles released at each real drifter's first in-water fix.
# * All drifters in the water during the window (EVENT = "all"), whatever their deployment date. Drifters
#   launched before t0 start at their t0 position (their virtual drifter is released there too).
# * Only the drifters that interact with a target eddy are kept for the figures: on at least one day they are
#   inside its LAVD material vortex, inside its tracked TOEddies TOE_CONTOUR, or closer than TOUCH_KM to that
#   contour. The full list, with the number of days of each kind, is saved in haller_drifters_interacting_*.csv.

# %%
ND = N_DRIFT_DAYS
days = np.arange(ND + 1, dtype=float)
dtimes = t0 + pd.to_timedelta(days, unit="D")
if EVENT == "all":
    grp, dep_ev = drifters_io.drifters_clean.load_clean()        # every deployment event
else:
    grp, dep_ev = drifters_io.load_event(EVENT)
# fixes of the window (+1 day margin for the interpolation at t0)
grp = grp[(grp["time"] >= t0 - pd.Timedelta(days=1)) & (grp["time"] <= t0 + pd.Timedelta(days=ND + 1))].copy()
in_win = (grp["time"] >= t0) & (grp["time"] <= t0 + pd.Timedelta(days=ND))
ids = sorted(grp.loc[in_win, "id"].unique())
grp = grp[grp["id"].isin(ids)]
DRIFT_LABEL = "all drifters" if EVENT == "all" else f"drifters launched {EVENT}"
print(f"{len(ids)} drifters in the water between t0 = {t0:%d %b} and t0 + {ND} d ({DRIFT_LABEL})")
pos = drifters_io.positions_at(grp, dtimes)
RX = np.array([pos[i][0] for i in ids]).T          # (Nt, Nd)
RY = np.array([pos[i][1] for i in ids]).T
nvalid = np.isfinite(RX).sum(1)

# real positions advected back to t0
BX0, BY0 = np.full_like(RX, np.nan), np.full_like(RY, np.nan)
for k, d in enumerate(days):
    okk = np.isfinite(RX[k])
    if not okk.any():
        continue
    if d == 0:
        BX0[k, okk], BY0[k, okk] = RX[k, okk], RY[k, okk]
    else:
        _, bx, by, _ = lavd.advect(field, RX[k, okk], RY[k, okk], d, 0.0, dt=DT, t_out=[0.0], verbose=False)
        BX0[k, okk], BY0[k, okk] = bx[0], by[0]

# virtual drifters released at the real first fix in the window (launch, or t0 if launched before t0)
first = grp[grp["time"] >= t0].sort_values("time").groupby("id").first()
VX = np.full_like(RX, np.nan)
VY = np.full_like(RX, np.nan)
for j, did in enumerate(ids):
    r = first.loc[did]
    toff = (r["time"] - t0) / pd.Timedelta(days=1)
    kk = days >= toff
    _, X_, Y_, _ = lavd.advect(field, [r["lon"]], [r["lat"]], toff, float(ND), dt=DT,
                               t_out=days[kk], verbose=False)
    VX[kk, j], VY[kk, j] = X_[:, 0], Y_[:, 0]


def haversine_km(x1, y1, x2, y2):
    p1, p2 = np.deg2rad(y1), np.deg2rad(y2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.deg2rad(x2 - x1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


# separation real - virtual, at the same time since launch (column j: drifter j)
SEP = np.full_like(RX, np.nan)
for j, did in enumerate(ids):
    toff = (first.loc[did]["time"] - t0) / pd.Timedelta(days=1)
    tl = first.loc[did]["time"] + pd.to_timedelta(days, unit="D")       # launch + k days
    real = drifters_io.positions_at(grp[grp["id"] == did], tl)[did]
    kk = days + toff <= ND
    _, X_, Y_, _ = lavd.advect(field, [first.loc[did]["lon"]], [first.loc[did]["lat"]], toff,
                               float(ND), dt=DT, t_out=(days + toff)[kk], verbose=False)
    SEP[kk, j] = haversine_km(X_[:, 0], Y_[:, 0], real[0][kk], real[1][kk])

# %%
# ---- TOEddies every day (AVISO_BIG) and the dipole eddies followed in time -------------
EPOCH = pd.Timestamp("1950-01-01")
d0 = (t0 - EPOCH).days
tbox = [DRIFT_EXT[0] - 5, DRIFT_EXT[1] + 25, DRIFT_EXT[2] - 5, DRIFT_EXT[3] + 5]


def read_toe_daily(kind, layer):
    parts = []
    for s in sorted(DIR_TOE_DAILY.glob("Slice_*")):
        g = gpd.read_file(s / kind / f"{layer}.shp")
        g = g[(g["date"] >= d0) & (g["date"] <= d0 + ND) & g.geometry.notna()]
        parts.append(g.cx[tbox[0]:tbox[1], tbox[2]:tbox[3]])
    g = pd.concat(parts, ignore_index=True).drop_duplicates(["date", "eddy_index"])
    if layer == "max_speed_contour":
        g = g[g["r_eq_area"] > 0]                    # -100 = no max-speed contour
    return g


KIND = {"cyclone": "Cyclones", "anticyclone": "Anticyclones"}
toe_ext = {p: read_toe_daily(k, "extremum") for p, k in KIND.items()}
toe_cont = {(p, c): read_toe_daily(k, c) for p, k in KIND.items()
            for c in ("max_speed_contour", "outermost_contour")}


def xy_of(geom):
    g = geom.geoms[0] if geom.geom_type.startswith("Multi") else geom
    return np.asarray(g.exterior.coords if g.geom_type == "Polygon" else g.coords)[:, :2]


def toe_day(p, c, k):
    """[(eddy_index, xy)] of polarity p, contour c, on day k."""
    g = toe_cont[(p, c)]
    g = g[g["date"] == d0 + k]
    return [(int(r["eddy_index"]), xy_of(r.geometry)) for _, r in g.iterrows()]


def track(name, max_step=0.5, max_miss=3):
    """eddy_index of the TOEddies eddy of target `name` on each day (-1 when lost)."""
    tg = TARGETS[name]
    ext = toe_ext[tg["pol"]]
    idx = np.full(len(days), -1)
    (x, y), miss = tg["xy"], 0
    for k in range(len(days)):
        e = ext[ext["date"] == d0 + k]
        if len(e):
            ex, ey = e.geometry.x.values, e.geometry.y.values
            dd = np.hypot((ex - x) * np.cos(np.deg2rad(y)), ey - y)
            j = int(np.argmin(dd))
            if dd[j] < (0.75 if k == 0 else max_step * (1 + miss)):
                idx[k], x, y, miss = int(e["eddy_index"].values[j]), ex[j], ey[j], 0
                continue
        miss += 1
        if miss > max_miss:
            break
    return idx


toe_track = {n: track(n) for n in DIPOLE}
for n, idx in toe_track.items():
    miss = np.flatnonzero(idx < 0)
    print(f"TOEddies {n}: found on {np.sum(idx >= 0)} of {len(days)} days"
          + (f" (missing on days {', '.join(map(str, miss))})" if len(miss) else ""))

# % of drifters inside the tracked TOEddies contour (NaN when the eddy has no contour that day)
inside_toe = {}
toe_xy = {n: {} for n in DIPOLE}                 # contour of the tracked eddy, per day (maps)
for n in DIPOLE:
    m = np.zeros(RX.shape, bool)
    has = np.zeros(len(days), bool)
    for k in range(len(days)):
        if toe_track[n][k] < 0:
            continue
        for ei, xy in toe_day(TARGETS[n]["pol"], TOE_CONTOUR, k):
            if ei == toe_track[n][k]:
                okk = np.isfinite(RX[k])
                m[k, okk] = MplPath(xy).contains_points(np.column_stack([RX[k, okk], RY[k, okk]]))
                has[k] = True
                toe_xy[n][k] = xy
    inside_toe[n] = (m, has)


def pct(m, has=None):
    p = 100 * m.sum(1) / np.maximum(nvalid, 1)
    p = np.where(nvalid > 0, p, np.nan)
    return p if has is None else np.where(has, p, np.nan)

# %%
# ---- drifter figures, one pair per d_max ------------------------------------------------
TOE_LABEL = {"max_speed_contour": "max-speed", "outermost_contour": "outermost"}[TOE_CONTOUR]
aspect_d = 1 / np.cos(np.deg2rad(np.mean(DRIFT_EXT[2:])))
EDDY_STYLE = {n: dict(color=TARGETS[n]["color"], short="AC" if TARGETS[n]["pol"] == "anticyclone" else "C",
                      marker="s" if TARGETS[n]["pol"] == "anticyclone" else "o") for n in DIPOLE}

cd = CD_FOCUS   # T14 (was CD_LIST[2])
fam = lavd_fam(cd)
lav = {n: picked[fam].get(n) for n in DIPOLE}            # LAVD boundary of each dipole eddy (or None)
inside_lavd = {}
for n, b in lav.items():
    if b is None:
        continue
    p0 = MplPath(np.column_stack([b["x"], b["y"]]))
    m = np.zeros(RX.shape, bool)
    okk = np.isfinite(BX0)
    m[okk] = p0.contains_points(np.column_stack([BX0[okk], BY0[okk]]))
    inside_lavd[n] = m

# ---- keep only the drifters that interact with the target eddies ---------------------------
# interact = on at least one day: inside a target LAVD material vortex, inside the target's tracked
# TOEddies contour (TOE_CONTOUR), or closer than TOUCH_KM to that contour
import shapely


def km_to_contour(xy, x, y):
    """Distance (km) from points (x, y) to the closed curve xy (local equirectangular projection)."""
    c = np.cos(np.deg2rad(np.nanmean(xy[:, 1])))
    line = shapely.LineString(np.column_stack([xy[:, 0] * c, xy[:, 1]]) * 111.195)
    return shapely.distance(line, shapely.points(np.column_stack([x * c, y]) * 111.195))


touch_toe = {}
for n in DIPOLE:
    m = inside_toe[n][0].copy()
    for k, xy in toe_xy[n].items():
        okk = np.isfinite(RX[k])
        if okk.any():
            m[k, okk] |= km_to_contour(xy, RX[k, okk], RY[k, okk]) < TOUCH_KM
    touch_toe[n] = m
ev_of = grp.groupby("id")["event"].first()
inter = pd.DataFrame({"id": ids, "event": [ev_of[i] for i in ids]})
interact = np.zeros(len(ids), bool)
for n in DIPOLE:
    s = EDDY_STYLE[n]["short"]
    inter[f"days_in_LAVD_{s}"] = inside_lavd[n].sum(0) if n in inside_lavd else 0
    inter[f"days_in_TOEddies_{s}"] = inside_toe[n][0].sum(0)
    inter[f"days_touching_TOEddies_{s}"] = touch_toe[n].sum(0)
    interact |= (inter[f"days_in_LAVD_{s}"] > 0).values | (inter[f"days_touching_TOEddies_{s}"] > 0).values
inter["interacts"] = interact
inter.to_csv(DIR_FIG / f"haller_drifters_interacting_{ftag}_{cdtag(cd)}.csv", index=False)
print(f"{interact.sum()} of {len(ids)} drifters touch or enter a target eddy "
      f"(TOEddies {TOE_LABEL} contour + {TOUCH_KM:g} km, or LAVD {cd_label(cd)}):")
print(inter[inter["interacts"]].to_string(index=False))

sel = np.flatnonzero(interact)
ids = [ids[j] for j in sel]
RX, RY, BX0, BY0, VX, VY, SEP = (a[:, sel] for a in (RX, RY, BX0, BY0, VX, VY, SEP))
inside_lavd = {n: m[:, sel] for n, m in inside_lavd.items()}
inside_toe = {n: (m[:, sel], has) for n, (m, has) in inside_toe.items()}
grp = grp[grp["id"].isin(ids)]
nvalid = np.isfinite(RX).sum(1)
if not ids:
    print("No drifter interacts with the target eddies: the drifter figures below will be empty")

# table: % of active (interacting) drifters inside each eddy, per day
tab = pd.DataFrame({"day": days.astype(int), "date": dtimes.date, "n_active": nvalid})
for n in DIPOLE:
    s = EDDY_STYLE[n]["short"]
    tab[f"pct_in_LAVD_{s}"] = pct(inside_lavd[n]) if n in inside_lavd else np.nan
    tab[f"pct_in_TOEddies_{s}"] = pct(*inside_toe[n])
    tab[f"TOEddies_{s}_eddy_index"] = toe_track[n]
tab["median_sep_km"] = np.nanmedian(SEP, 1)
tab.to_csv(DIR_FIG / f"haller_drifters_inside_{ftag}_{cdtag(cd)}.csv", index=False)
print(f"\n{cd_label(cd)}: LAVD found " +
        (", ".join(n for n in DIPOLE if lav[n] is not None) or "neither dipole eddy"))
print(tab[tab["day"].isin([1, 5, 10, 20, 30, 45, 60, 90])].round(1).to_string(index=False))

# -- maps ------------------------------------------------------------------------
def draw_day(ax, k, tail=5):
    for p, col in (("cyclone", C_CYC), ("anticyclone", C_AC)):
        for c, ls in (("outermost_contour", "--"), ("max_speed_contour", "-")):
            for _, xy in toe_day(p, c, k):
                ax.plot(xy[:, 0], xy[:, 1], ls, color=col, lw=0.6, alpha=0.8)
    for n in DIPOLE:                                       # tracked dipole eddies, thick
        if k in toe_xy[n]:
            xy = toe_xy[n][k]
            ax.plot(xy[:, 0], xy[:, 1], color=EDDY_STYLE[n]["color"], lw=2.2)
    if k <= T_DAYS:
        for n, b in lav.items():                           # dipole LAVD boundaries only
            if b is not None and "snap" in b and k in b["snap"]:
                x, y = b["snap"][k][:2]
                ax.plot(*broken(x, y), color=C_LAVD, lw=2.0)
    k_ = max(0, k - tail)
    ax.plot(VX[k_:k + 1], VY[k_:k + 1], color=C_VIRT, lw=0.6)
    ax.plot(VX[k], VY[k], "o", mfc="none", mec=C_VIRT, ms=3.5)
    ax.plot(RX[k_:k + 1], RY[k_:k + 1], color="k", lw=0.6)
    ins_any = np.zeros(RX.shape[1], bool)
    for n, m in inside_lavd.items():
        ax.plot(RX[k][m[k]], RY[k][m[k]], EDDY_STYLE[n]["marker"], mfc=C_LAVD, mec="k", mew=0.5,
                ms=5, zorder=8)
        ins_any |= m[k]
    ax.plot(RX[k][~ins_any], RY[k][~ins_any], "o", mfc="k", mec="w", mew=0.3, ms=3.5, zorder=7)
    ax.set_xlim(DRIFT_EXT[:2])
    ax.set_ylim(DRIFT_EXT[2:])
    ax.set_aspect(aspect_d)
    ax.set_title(f"{dtimes[k]:%d %b %Y} (day {k})" + ("" if k <= T_DAYS else ", past LAVD window"),
                    fontsize=9)
# ---- bathymetry (etopo2) and land, for the drifter maps ------------------------------------
BATHY_LEVELS = [-4000, -3000, -2000, -1000, -200]          # m (200 m ~ shelf break)
trk_ext = [np.floor(np.nanmin(RX)) - 1, np.ceil(np.nanmax(RX)) + 1,
           np.floor(np.nanmin(RY)) - 1, np.ceil(np.nanmax(RY)) + 1]   # full-tracks panel
bbox_b = [min(DRIFT_EXT[0], trk_ext[0]) - 1, max(DRIFT_EXT[1], trk_ext[1]) + 1,
          min(DRIFT_EXT[2], trk_ext[2]) - 1, max(DRIFT_EXT[3], trk_ext[3]) + 1]
with xr.open_dataset(BASE / "data/bathymetry/etopo2.nc") as eb:
    topo = eb["topo"].sel(lon=slice(bbox_b[0], bbox_b[1]), lat=slice(bbox_b[2], bbox_b[3])).load()


def draw_bathy(ax):
    ax.contour(topo.lon, topo.lat, topo, levels=BATHY_LEVELS, colors="0.35", linewidths=0.4,
               alpha=0.5, zorder=1)
    ax.contourf(topo.lon, topo.lat, topo, levels=[0, 1e4], colors="0.75", zorder=5)   # continent
    ax.contour(topo.lon, topo.lat, topo, levels=[0], colors="0.3", linewidths=0.6, zorder=5)


fig, axs = plt.subplots(2, 3, figsize=(15, 10), dpi=150)
for ax, k in zip(axs.flat, MAP_DAYS[:5]):
    draw_day(ax, k)
    draw_bathy(ax)
    ax.set_xlim(DRIFT_EXT[:2])                             # contours must not widen the map
    ax.set_ylim(DRIFT_EXT[2:])
ax = axs.flat[min(len(MAP_DAYS), 5)]
# ax.plot(VX, VY, color=C_VIRT, lw=0.6)
ax.plot(RX, RY, color="k", lw=0.6)
for b in lav.values():                                     # dipole LAVD boundaries only
    if b is not None:
        ax.plot(b["x"], b["y"], color=C_LAVD, lw=1.5)
draw_bathy(ax)
ax.set_xlim(trk_ext[:2])
ax.set_ylim(trk_ext[2:])
ax.set_aspect(1 / np.cos(np.deg2rad(np.nanmean(RY))))
ax.set_title(f"Drifter Tracks {ND} days LAVD Boundaries T0", fontsize=9)
for ax in axs.flat[min(len(MAP_DAYS), 5) + 1:]:
    ax.axis("off")
handles = [mlines.Line2D([], [], color=C_LAVD, lw=2, label=f"LAVD material boundary ({cd_label(cd)})"),
            mlines.Line2D([], [], color=C_CYC, lw=0.8, label="TOEddies cyclone, max-speed (solid) / outer (dashed)"),
            mlines.Line2D([], [], color=C_AC, lw=0.8, label="TOEddies anticyclone"),
            mlines.Line2D([], [], color="0.3", lw=2.2, label=f"dipole eddy followed in TOEddies ({TOE_LABEL})"),
            mlines.Line2D([], [], color="k", marker="o", lw=0.6, ms=4, label="real drifter (5-day tail)"),
            mlines.Line2D([], [], color=C_VIRT, marker="o", mfc="none", lw=0.6, ms=4, label="virtual AVISO drifter"),
            mlines.Line2D([], [], color=C_LAVD, marker="o", mec="k", lw=0, ms=5, label="drifter inside LAVD cyclone"),
            mlines.Line2D([], [], color=C_LAVD, marker="s", mec="k", lw=0, ms=5, label="drifter inside LAVD anticyclone")]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.suptitle(f"LAVD (t0 {t0:%d %b}, {T_DAYS} d, {cd_label(cd)}) vs {DRIFT_LABEL} touching or entering the eddies "
                f"and TOEddies ({DATA_LABEL})", y=0.98)
f = DIR_FIG / f"haller_drifters_maps_{ftag}_{cdtag(cd)}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)
# -- time series ---------------------------------------------------------------------
from matplotlib.ticker import MultipleLocator

fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7), dpi=150, sharex=True)
for n in DIPOLE:
    st = EDDY_STYLE[n]
    if n in inside_lavd:
        a1.plot(days, pct(inside_lavd[n]), color=st["color"], lw=2.2,
                label=f"inside LAVD material {n.split()[-1]} ({st['short']})")
    else:
        a1.plot([], [], color=st["color"], lw=2.2,
                label=f"LAVD {n.split()[-1]}: not found at d_max = {cd:g}")
    a1.plot(days, pct(*inside_toe[n]), "--", color=st["color"], lw=1.5,
            label=f"inside TOEddies {n.split()[-1]} ({st['short']}, {TOE_LABEL} contour)")
if T_DAYS <= ND:
    a1.axvline(T_DAYS, color="k", lw=0.6)
a1.set(ylabel="% of active drifters", ylim=(-3, 103))
a1.legend(fontsize=7)
a1.set_title(f"LAVD {cd_label(cd)}, T = {T_DAYS} d", fontsize=9)
med = np.nanmedian(SEP, 1)
sd = np.nanstd(SEP, 1)
a2.fill_between(days, np.maximum(med - sd, 0), med + sd, color=C_VIRT, alpha=0.3, lw=0,
                label=r"median $\pm$ 1 standard deviation")
a2.plot(days, med, color=C_VIRT, lw=2, label="median")
# a2.set(xlabel="days since t0 (top) / since launch (bottom)",
#        ylabel="distance between deployed and simulated drifters (km)")
a1.set(xlabel="days since t0")
a2.set(xlabel="days since launch")
a2.set_title("deployed drifter vs AVISO geostrophy advected simulated drifters")
if T_DAYS <= ND:
    a2.axvline(T_DAYS, color="k", lw=0.6)
a2.legend(fontsize=7)
for ax in (a1, a2):
    ax.xaxis.set_major_locator(MultipleLocator(10))   # labelled tick every 10 days
    ax.xaxis.set_minor_locator(MultipleLocator(1))    # small tick every day
    ax.tick_params(axis="x", which="both", labelbottom=True)   # sharex hides a1's labels otherwise
    ax.set_xlim(0, ND)
fig.suptitle(f"{DRIFT_LABEL} touching or entering the eddies ({len(ids)})", fontsize=10)
fig.tight_layout()
f = DIR_FIG / f"haller_drifters_timeseries_{ftag}_{cdtag(cd)}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %% [markdown]
# ## Vorticity along the drifter tracks
# One drifter measures u, v at one point. Vorticity is a velocity *gradient*, so a single
# drifter's u, v cannot give it directly. Three estimates, from the hourly fixes:
# 1. **AVISO** zeta/f interpolated at the drifter's position and time (the mesoscale field the
# Shading: days when the drifter is inside the dipole LAVD vortex at the d_max of the drifter
# cell above (`cd`). Inside test as in that cell (position advected back to t0).

# %%
from itertools import combinations
from scipy.signal import butter, filtfilt
from scipy.spatial import cKDTree

OMEGA_E = 7.2921e-5
LP_HOURS = 36            # low-pass cut-off (h): removes inertial oscillations (2 pi / f ~ 20 h at 37 S)
MIN_SPEED = 0.05         # m/s: loop spin left out where the low-passed speed is smaller
VORT_DAYS = 30           # x-axis of the vorticity figures

th = np.arange(0, ND * 24 + 1) / 24.0                 # hourly time axis, days since t0
hpos = drifters_io.positions_at(grp, t0 + pd.to_timedelta(th, unit="D"))   # NaN across gaps > 12 h
HX = np.array([hpos[i][0] for i in ids]).T            # (Nh, Nd)
HY = np.array([hpos[i][1] for i in ids]).T
FC = 2 * OMEGA_E * np.sin(np.deg2rad(HY))             # Coriolis parameter (s^-1, < 0 here)

# hourly velocity from the positions (centred differences, m/s)
HU = np.gradient(np.deg2rad(HX), axis=0) * lavd.R_EARTH * np.cos(np.deg2rad(HY)) / 3600
HV = np.gradient(np.deg2rad(HY), axis=0) * lavd.R_EARTH / 3600

bb, aa = butter(4, 1 / LP_HOURS, fs=1.0)             # fs = 1 sample per hour


def lowpass(a):
    """Butterworth low-pass of each column, on every gap-free segment longer than 3 LP_HOURS."""
    out = np.full_like(a, np.nan)
    for j in range(a.shape[1]):
        ok = np.isfinite(a[:, j]).astype(int)
        edges = np.flatnonzero(np.diff(np.r_[0, ok, 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s > 3 * LP_HOURS:
                out[s:e, j] = filtfilt(bb, aa, a[s:e, j])
                out[s:s + LP_HOURS, j] = np.nan          # filter edge effects
                out[e - LP_HOURS:e, j] = np.nan
    return out


UL, VL = lowpass(HU), lowpass(HV)
# running mean over one inertial period (2 pi / |f| ~ 20 h at 37 S): also removes the inertial
# oscillations but needs only 10 h on each side (used for SWOT, whose passes are 1-2 days after launch)
N_INERT = int(round(2 * np.pi / abs(2 * OMEGA_E * np.sin(np.deg2rad(np.mean(DRIFT_EXT[2:])))) / 3600))
UI = pd.DataFrame(HU).rolling(N_INERT, center=True, min_periods=N_INERT).mean().values
VI = pd.DataFrame(HV).rolling(N_INERT, center=True, min_periods=N_INERT).mean().values

# 1. AVISO zeta at the drifters (bilinear in space, linear in time)
Z_AVISO = np.full_like(HX, np.nan)
for h in range(len(th)):
    ok = np.isfinite(HX[h])
    if ok.any():
        Z_AVISO[h, ok] = field(["zeta"], HX[h, ok], HY[h, ok], th[h])[0]


vort = pd.DataFrame({"id": np.repeat(np.array(ids)[None, :], len(th), 0).ravel(),
                     "day": np.repeat(th, len(ids)), "lon": HX.ravel(), "lat": HY.ravel(),
                     "u_lp": UL.ravel(), "v_lp": VL.ravel()})
vort = vort[np.isfinite(vort["lon"])]
vort.to_csv(DIR_FIG / f"haller_drifters_vorticity_{ftag}.csv", index=False)
print("saved", DIR_FIG / f"haller_drifters_vorticity_{ftag}.csv")

# %%
def shade_inside(ax, j):
    """Shade the days when drifter j is inside the dipole LAVD vortices."""
    for n, m in inside_lavd.items():
        on = m[:, j].astype(int)
        edges = np.flatnonzero(np.diff(np.r_[0, on, 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            ax.axvspan(days[s] - 0.5, days[e - 1] + 0.5, color=EDDY_STYLE[n]["color"], alpha=0.15, lw=0)


def toe_spans(n, j):
    """(first, last + 1) day indices of the periods when drifter j is inside the tracked TOEddies
    contour of eddy n (a day without a contour keeps the previous state)."""
    m, has = inside_toe[n]
    state, ins = False, np.zeros(len(days), bool)
    for k in range(len(days)):
        if has[k]:
            state = bool(m[k, j])
        ins[k] = state and np.isfinite(RX[k, j])
    edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def mark_toe(ax, j):
    """TOEddies: dashed lines (eddy colour) where drifter j enters / leaves the tracked contour,
    and a bar along the top of the panel while it is inside."""
    for n in DIPOLE:
        col = EDDY_STYLE[n]["color"]
        for s, e in toe_spans(n, j):
            a, b = days[s] - 0.5, days[e - 1] + 0.5
            ax.axvspan(a, b, ymin=0.96, ymax=1, color=col, lw=0, zorder=3)
            for x in (a, b):
                ax.axvline(x, color=col, lw=0.9, ls="--", zorder=3)


def toe_lavd_handles():
    """Legend entries for mark_toe and shade_inside."""
    hl = []
    for n in DIPOLE:
        col = EDDY_STYLE[n]["color"]
        hl.append(mlines.Line2D([], [], color=col, lw=0.9, ls="--",
                                label=f"enters / leaves TOEddies"))
        if n in inside_lavd:
            hl.append(plt.Rectangle((0, 0), 1, 1, color=col, alpha=0.15,
                                    label=f"inside LAVD {n} ({cd_label(cd)})"))
    return hl


ncol = 4
nrow = int(np.ceil(len(ids) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(16, 2.2 * nrow), dpi=150, sharex=True, sharey=True)
for j, did in enumerate(ids):
    ax = axs.flat[j]
    shade_inside(ax, j)
    mark_toe(ax, j)
    ax.plot(th, Z_AVISO[:, j] / FC[:, j], color="k", lw=1.0)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.axvline(T_DAYS, color="k", lw=0.5, ls=":")
    ax.set_title(f"{did} (launched {pd.Timestamp(ev_of[did]):%d %b})", fontsize=8, pad=2)
    ax.set_xlim(0, VORT_DAYS)
    ax.set_ylim(-1, 1)
for ax in axs.flat[len(ids):]:
    ax.axis("off")
for ax in axs[-1]:
    ax.set_xlabel("days since t0")
for ax in axs[:, 0]:
    ax.set_ylabel(r"$\zeta / f$")
handles = [mlines.Line2D([], [], color="k", label=r"AVISO $\zeta/f$ at the drifter ($> 0$: cyclonic)")]
handles += toe_lavd_handles()
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle(f"Vorticity along the {DRIFT_LABEL} touching or entering the eddies from AVISO", y=1.0)
fig.tight_layout(rect=(0, 0.03, 1, 1))
f = DIR_FIG / f"haller_drifters_vorticity_{ftag}_{cdtag(cd)}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %% [markdown]
# ## Dipole LAVD boundaries every day (for the SWOT maps and the animation)
# The two dipole boundaries at the d_max `cd` of the drifter cell, advected day by day as material
# curves (same refinement as above). Cached in data/LAVD/.

# %%
f_daily = DIR_OUT / f"haller_dipole_{tag}_dipole_daily_{cdtag(cd)}.pkl"
daily_key = dict(cache_key, cd_daily=cd)
lav_daily = None
if f_daily.exists() and not RECOMPUTE:
    with open(f_daily, "rb") as fh:
        tmp = pickle.load(fh)
    if tmp.get("key") == daily_key:
        lav_daily = tmp["curves"]
        print("reading", f_daily)
if lav_daily is None:
    names = [n for n in DIPOLE if lav[n] is not None]
    curves = [resample_closed(np.asarray(lav[n]["x"], float), np.asarray(lav[n]["y"], float), N_PTS)
              for n in names]
    lav_daily = {n: {0: (c[0].astype(np.float32), c[1].astype(np.float32))} for n, c in zip(names, curves)}
    print(f"advecting {names} day by day over {T_DAYS} days ...")
    for day in range(T_DAYS):
        if not curves:
            break
        xa = np.concatenate([c[0] for c in curves])
        ya = np.concatenate([c[1] for c in curves])
        _, XA, YA, _ = lavd.advect(field, xa, ya, float(day), float(day + 1), dt=DT,
                                   t_out=np.array([day + 1.0]), verbose=False)
        pos_, new = 0, []
        for c in curves:
            m = len(c[0])
            new.append(refine(XA[0, pos_:pos_ + m], YA[0, pos_:pos_ + m]))
            pos_ += m
        curves = new
        for n, c in zip(names, curves):
            lav_daily[n][day + 1] = (c[0].astype(np.float32), c[1].astype(np.float32))
    with open(f_daily, "wb") as fh:
        pickle.dump({"key": daily_key, "curves": lav_daily}, fh)
    print("saved", f_daily)

# %%
# ## SWOT passes over the drifters: submesoscale?
# data/SWOT holds the SWOT L3 LR Expert v3.0 passes of 30 Jun - 3 Jul (2 km swath, filtered SSH and
# geostrophic velocity). For each pass that crosses the drifters:
# * map of SWOT zeta/f (from `ugos_filtered`, `vgos_filtered`) with the ADT contours, the drifters
#   at the pass time (12-hour tails, arrows = velocity averaged over one inertial period, ~20 h), the dipole TOEddies contour and
#   LAVD boundary of that day;
# * drifter velocity (averaged over one inertial period) vs SWOT and AVISO geostrophic velocity at the drifter.
#   If SWOT explains the drifter velocity better than AVISO, the structures that only SWOT
#   resolves (< ~100 km, submesoscale to small mesoscale) matter for the drifters. The drifter
#   also carries Ekman and wind drift, which neither product contains.

# %%
DIR_SWOT = BASE / "data/SWOT"
SWOT_MAX_KM = 3.0        # a drifter is "on the swath" if a valid SWOT pixel is closer than this
SWOT_PAD = 1.0           # deg around the drifters in the SWOT maps
SWOT_SKIP = ("20260721",)   # passes left out (start date or any part of the file name)
SWOT_NCOL = 6            # panels per row in the SWOT maps
SWOT_ADT_STEP = 0.05     # m, ADT contour interval on the swath         # deg around the drifters in the SWOT maps


def swath_vorticity(lon, lat, u, v):
    """zeta = dv/dx - du/dy on the swath grid (lines x pixels), local metric coordinates."""
    x = np.deg2rad(lon) * lavd.R_EARTH * np.cos(np.deg2rad(lat))
    y = np.deg2rad(lat) * lavd.R_EARTH
    xi, xj = np.gradient(x)
    yi, yj = np.gradient(y)
    ui, uj = np.gradient(u)
    vi, vj = np.gradient(v)
    J = xi * yj - xj * yi
    return (yj * vi - yi * vj) / J - (-xj * ui + xi * uj) / J


def read_swot(f, ext):
    s = xr.open_dataset(f)
    lon = ((s.longitude.values + 180) % 360) - 180
    lat = s.latitude.values
    rows = np.flatnonzero(((lon > ext[0]) & (lon < ext[1]) & (lat > ext[2]) & (lat < ext[3])).any(1))
    if not len(rows):
        return None
    sl = slice(rows[0], rows[-1] + 1)
    bad = s.quality_flag.values[sl] != 0
    get = lambda v: np.where(bad, np.nan, s[v].values[sl])
    p = dict(lon=lon[sl], lat=lat[sl], u=get("ugos_filtered"), v=get("vgos_filtered"),
             adt=get("ssha_filtered") + s["mdt"].values[sl],
             time=pd.Timestamp(s.time.values[sl][len(rows) // 2]), name=f.name)
    p["zeta"] = swath_vorticity(p["lon"], p["lat"], p["u"], p["v"])
    p["f"] = 2 * OMEGA_E * np.sin(np.deg2rad(p["lat"]))
    return p


def u_aviso_ms(x, y, t):
    """AVISO geostrophic velocity (m/s) at points x, y and time t (days since t0)."""
    ud, vd = field(["u", "v"], x, y, t)
    return (ud * lavd.R_EARTH * lavd.DEG * np.cos(np.deg2rad(y)) / lavd.DAY,
            vd * lavd.R_EARTH * lavd.DEG / lavd.DAY)


swot_rows, passes = [], []
for fs in sorted(DIR_SWOT.glob("SWOT_*.nc")):
    if any(k in fs.name for k in SWOT_SKIP) or "(" in fs.name:     # skipped passes, duplicate downloads
        continue
    p = read_swot(fs, DRIFT_EXT)
    if p is None:
        continue
    tp = (p["time"] - t0) / pd.Timedelta(days=1)
    if tp < 0 or tp > ND:
        continue
    hx = np.array([np.interp(tp, th, HX[:, j], left=np.nan, right=np.nan) for j in range(len(ids))])
    hy = np.array([np.interp(tp, th, HY[:, j], left=np.nan, right=np.nan) for j in range(len(ids))])
    ul = np.array([np.interp(tp, th, UI[:, j]) for j in range(len(ids))])   # inertial-period mean
    vl = np.array([np.interp(tp, th, VI[:, j]) for j in range(len(ids))])
    ok = np.isfinite(p["u"]) & np.isfinite(p["v"]) & np.isfinite(p["zeta"])
    cosm = np.cos(np.deg2rad(np.nanmean(p["lat"])))
    tree = cKDTree(np.column_stack([p["lon"][ok] * cosm, p["lat"][ok]]) * 111.2)
    fin = np.isfinite(hx)
    dist = np.full(len(ids), np.inf)
    near = np.zeros(len(ids), int)
    if fin.any():
        dist[fin], near[fin] = tree.query(np.column_stack([hx[fin] * cosm, hy[fin]]) * 111.2)
    on = dist < SWOT_MAX_KM
    print(f"{p['name'][28:51]}  {p['time']:%d %b %H:%M}  day {tp:5.2f}: "
          f"{fin.sum()} drifters in the water, {on.sum()} on the swath")
    if not on.any():
        continue
    passes.append((p, tp, hx, hy, ul, vl, on))
    ua, va = u_aviso_ms(hx[on], hy[on], tp)
    za = field(["zeta"], hx[on], hy[on], tp)[0]
    fj = 2 * OMEGA_E * np.sin(np.deg2rad(hy[on]))
    for jj, j in enumerate(np.flatnonzero(on)):
        swot_rows.append(dict(pass_=p["name"][28:51], time=p["time"], id=ids[j], lon=hx[j], lat=hy[j],
                              u_drifter=ul[j], v_drifter=vl[j],
                              u_swot=p["u"][ok][near[j]], v_swot=p["v"][ok][near[j]],
                              u_aviso=ua[jj], v_aviso=va[jj],
                              zeta_f_swot=p["zeta"][ok][near[j]] / fj[jj], zeta_f_aviso=za[jj] / fj[jj]))
swot_tab = pd.DataFrame(swot_rows)
if len(swot_tab):
    swot_tab.to_csv(DIR_FIG / f"haller_drifters_swot_{ftag}.csv", index=False)
    for src in ("swot", "aviso"):
        du = np.hypot(swot_tab["u_drifter"] - swot_tab[f"u_{src}"], swot_tab["v_drifter"] - swot_tab[f"v_{src}"])
        print(f"|drifter - {src:5s}| velocity: median {du.median():.3f} m/s, rms {np.sqrt((du ** 2).mean()):.3f} m/s")
    print(swot_tab[["pass_", "id", "zeta_f_swot", "zeta_f_aviso"]].round(2).to_string(index=False))

# %%
# ---- SWOT maps, one panel per pass over the drifters -------------------------------------
# ---- SWOT maps, one panel per pass over the drifters -------------------------------------
if passes:
    allx = np.concatenate([q[2][q[6]] for q in passes])
    ally = np.concatenate([q[3][q[6]] for q in passes])
    sext = [allx.min() - SWOT_PAD, allx.max() + SWOT_PAD, ally.min() - SWOT_PAD, ally.max() + SWOT_PAD]
    ncol = min(SWOT_NCOL, len(passes))
    nrow = int(np.ceil(len(passes) / ncol))
    asp = (sext[3] - sext[2]) / ((sext[1] - sext[0]) * np.cos(np.deg2rad(np.mean(sext[2:]))))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.4 * ncol + 1.5, 3.4 * asp * nrow * 1.12 + 1.0), dpi=150,
                            squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.05, right=0.91, bottom=0.1, top=0.92, wspace=0.06, hspace=0.12)
    for i, (ax, (p, tp, hx, hy, ul, vl, on)) in enumerate(zip(axs.flat, passes)):
        k = int(round(tp))
        pc = ax.pcolormesh(p["lon"], p["lat"], p["zeta"] / p["f"], cmap=cmocean.cm.balance_r,
                           vmin=-1, vmax=1, shading="nearest", rasterized=True)
        ax.contour(p["lon"], p["lat"], p["adt"], levels=np.arange(-1, 2, SWOT_ADT_STEP), colors="0.3", linewidths=0.3)
        for n in DIPOLE:
            if k in toe_xy[n]:
                xy = toe_xy[n][k]
                ax.plot(xy[:, 0], xy[:, 1], color=EDDY_STYLE[n]["color"], lw=1.8)
            if n in lav_daily and k in lav_daily[n]:
                ax.plot(*broken(*lav_daily[n][k]), color=C_LAVD, lw=1.8)
        h = np.searchsorted(th, tp)
        for j in range(len(ids)):
            ax.plot(HX[max(h - 12, 0):h + 13, j], HY[max(h - 12, 0):h + 13, j], color="k", lw=0.6)
        ax.plot(hx[~on], hy[~on], "o", mfc="w", mec="k", ms=3.5)
        ax.plot(hx[on], hy[on], "o", mfc="k", mec="w", ms=4.5)
        ax.quiver(hx, hy, ul, vl, scale=8, width=0.004, color="k")
        ax.quiver([sext[0] + 0.3], [sext[2] + 0.3], [0.5], [0], scale=8, width=0.004, color="k")
        ax.text(sext[0] + 0.3, sext[2] + 0.45, "0.5 m/s", fontsize=6)
        setup(ax, sext)
        if i % ncol:
            ax.set_ylabel("")
        if i + ncol < len(passes):                 # x label only on the lowest panel of each column
            ax.set_xlabel("")
        ax.set_title(f"{p['time']:%d %b %H:%M} UTC (day {tp:.1f}), {on.sum()} on swath", fontsize=8)
    for ax in axs.flat[len(passes):]:
        ax.axis("off")
    fig.colorbar(pc, cax=fig.add_axes([0.925, 0.3, 0.01, 0.45]), label=r"SWOT $\zeta / f$ (blue: cyclonic, red: anticyclonic)")
    handles = [mlines.Line2D([], [], color="0.3", lw=0.5, label=f"SWOT ADT ({100 * SWOT_ADT_STEP:g} cm)"),
               mlines.Line2D([], [], color=C_LAVD, lw=1.8, label=f"LAVD dipole boundary ({cd_label(cd)})"),
               mlines.Line2D([], [], color=C_AC, lw=1.8, label=f"TOEddies anticyclone ({TOE_LABEL})"),
               mlines.Line2D([], [], color=C_CYC, lw=1.8, label=f"TOEddies cyclone ({TOE_LABEL})"),
               mlines.Line2D([], [], color="k", marker="o", mfc="k", lw=0.6, label="drifter on the swath (+-12 h track)"),
               mlines.Line2D([], [], color="k", marker="o", mfc="w", lw=0, label="drifter off the swath")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.48, 0.06))
    fig.suptitle("SWOT passes over the " + DRIFT_LABEL + " touching or entering the eddies", fontsize=10, y=0.97)
    f = DIR_FIG / f"haller_drifters_swot_maps_{ftag}.png"
    fig.savefig(f, bbox_inches="tight")
    plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
    print("saved", f)

else:
    print("no SWOT pass over the drifters")

# %%
# drifter vs SWOT / AVISO velocity: speed and direction
# SWOT: drifters on the swath at a pass time (swot_tab). AVISO: every drifter, every hour of the AVISO
# record (background, yellow). Drifter velocity = mean over one inertial period (UI, VI) in both cases.
SPD_MIN = 0.0    # m/s; raise (e.g. 0.05) to drop points where speed is too small for a meaningful direction
BIN_DEG = 15     # angular bin width of the rose (deg)

# --- AVISO geostrophic velocity at every drifter, every hour (not extrapolated past the last AVISO map)
hs = np.flatnonzero(th <= min(th[-1], field.t[-1]))
UA = np.full((len(hs), len(ids)), np.nan)
VA = np.full((len(hs), len(ids)), np.nan)
for i, h in enumerate(hs):
    okh = np.isfinite(HX[h])
    if okh.any():
        UA[i, okh], VA[i, okh] = u_aviso_ms(HX[h, okh], HY[h, okh], th[h])

pairs = {"swot": ((swot_tab["u_drifter"] + 1j * swot_tab["v_drifter"]).to_numpy(),
                  (swot_tab["u_swot"] + 1j * swot_tab["v_swot"]).to_numpy()),
         "aviso": ((UI[hs] + 1j * VI[hs]).ravel(), (UA + 1j * VA).ravel())}
style = {"swot": dict(col=C_CYC, label="SWOT", ms=4, alpha=1.0, z=5),
         "aviso": dict(col=C_VIRT, label="AVISO, all drifters, every hour", ms=1.5, alpha=0.25, z=1)}

# collect speeds and angle differences for each source
res = {}
for src, (w_d, w_g) in pairs.items():
    spd_d, spd_g = np.abs(w_d), np.abs(w_g)
    ok = np.isfinite(w_d) & np.isfinite(w_g) & (spd_d > SPD_MIN) & (spd_g > SPD_MIN)
    # signed angle from geostrophic to drifter velocity, wrapped to (-pi, pi]; >0 = drifter rotated counter-clockwise
    dth = np.angle(w_d[ok] * np.conj(w_g[ok]))
    mres = np.mean(np.exp(1j * dth))          # circular mean vector
    res[src] = dict(style[src], spd_g=spd_g[ok], spd_d=spd_d[ok], dth=dth,
                    mean_dir=np.angle(mres), R=np.abs(mres))

fig = plt.figure(figsize=(8, 5.6), dpi=150)
ax = fig.add_subplot(1, 2, 1)
axp = fig.add_subplot(1, 2, 2, projection="polar")

# --- (1) speed: drifter |u| vs geostrophic |u| (AVISO in the background, SWOT on top) ---
lim = 1.05 * max(np.nanpercentile(np.r_[r["spd_g"], r["spd_d"]], 99.9) for r in res.values())
for src in ("aviso", "swot"):
    r = res[src]
    ax.plot(r["spd_g"], r["spd_d"], "o", color=r["col"], ms=r["ms"], alpha=r["alpha"], mew=0,
            zorder=r["z"], rasterized=src == "aviso", label=f"{r['label']} (n={r['dth'].size})")
ax.plot([0, lim], [0, lim], color="0.5", lw=0.6, zorder=3)
ax.set(xlim=(0, 1.25), ylim=(0, lim), aspect="equal",
       xlabel="geostrophic speed (m/s)", ylabel=f"drifter speed (m/s)")
leg = ax.legend(fontsize=7, loc="upper left", markerscale=2)
for lh in leg.legend_handles if hasattr(leg, "legend_handles") else leg.legendHandles:
    lh.set_alpha(1)

# --- (2) rose of angle difference drifter - geostrophic, in % of each source's points ---
edges = np.deg2rad(np.arange(-180, 180 + BIN_DEG, BIN_DEG))
pct_ = {src: 100 * np.histogram(r["dth"], bins=edges)[0] / r["dth"].size for src, r in res.items()}
rmax = max(c.max() for c in pct_.values())
for src in ("aviso", "swot"):
    r = res[src]
    axp.bar(edges[:-1], pct_[src], width=np.diff(edges), align="edge", zorder=r["z"],
            color=r["col"], alpha=0.45 if src == "aviso" else 0.55, edgecolor=r["col"], lw=0.8,
            label=(f"{src.upper()}: circ. mean {np.degrees(r['mean_dir']):+.0f}°, "
                   f"mean |Δθ| {np.degrees(np.mean(np.abs(r['dth']))):.0f}°"))
    # arrow = circular mean direction, length ∝ R (R=1: all aligned, R=0: random directions)
    axp.annotate("", xy=(r["mean_dir"], r["R"] * rmax), xytext=(0, 0), zorder=r["z"] + 1,
                 arrowprops=dict(arrowstyle="-|>", color=r["col"], lw=2))
axp.set_theta_zero_location("N")   # 0° (perfect alignment) at the top
axp.set_theta_direction(1)         # positive = counter-clockwise
ticks = np.arange(0, 360, 45)         # ticks inside 0-360 (negative ticks shrink the polar axis to a half disc)
axp.set_xticks(np.deg2rad(ticks))
axp.set_xticklabels([f"{(t + 180) % 360 - 180:+d}°" if t else "0°" for t in ticks])
axp.set_rlabel_position(135)
axp.set_title("drifter angle − geostrophy angle", fontsize=8)
axp.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.06))

fig.suptitle("Drifter velocity vs SWOT and AVISO geostrophic velocity",
             fontsize=10)
fig.tight_layout()
f = DIR_FIG / f"haller_drifters_swot_velocity_{ftag}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %% [markdown]
# ## Animation: dipole LAVD boundaries, TOEddies and drifters over the LAVD window
# One frame per day from t0 to t0 + T: AVISO zeta/f, the two dipole LAVD boundaries advected
# as material curves (green), the dipole eddies followed in TOEddies (thick, max-speed contour)
# and the other TOEddies contours (thin), and the drifters with a 3-day tail (green square /
# circle: inside the LAVD anticyclone / cyclone). Saved as mp4 (ffmpeg) or gif.

# %%
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

ANIM_EXT = DRIFT_EXT
TAIL_DAYS = 3
FPS = 3
ix = (glon >= ANIM_EXT[0] - 0.5) & (glon <= ANIM_EXT[1] + 0.5)
iy = (glat >= ANIM_EXT[2] - 0.5) & (glat <= ANIM_EXT[3] + 0.5)
f_grid = 2 * OMEGA_E * np.sin(np.deg2rad(glat[iy]))[:, None]

fig, ax = plt.subplots(figsize=(8.5, 7), dpi=120)
sm = plt.cm.ScalarMappable(cmap=cmocean.cm.balance_r, norm=plt.Normalize(-0.6, 0.6))
fig.colorbar(sm, ax=ax, shrink=0.75, label=r"AVISO $\zeta / f$ (blue: cyclonic, red: anticyclonic)")
handles = [mlines.Line2D([], [], color=C_LAVD, lw=2.2, label=f"LAVD dipole boundary ({cd_label(cd)})"),
           mlines.Line2D([], [], color=C_AC, lw=2.2, label=f"TOEddies dipole anticyclone ({TOE_LABEL})"),
           mlines.Line2D([], [], color=C_CYC, lw=2.2, label=f"TOEddies dipole cyclone ({TOE_LABEL})"),
           mlines.Line2D([], [], color="k", marker="o", lw=0.6, ms=4, label=f"drifter ({TAIL_DAYS}-day tail)"),
           mlines.Line2D([], [], color=C_LAVD, marker="s", mec="k", lw=0, ms=6, label="inside LAVD anticyclone"),
           mlines.Line2D([], [], color=C_LAVD, marker="o", mec="k", lw=0, ms=6, label="inside LAVD cyclone")]

def frame(k):
    ax.clear()
    kk = k0 + k
    z = field.fields["zeta"][kk][np.ix_(iy, ix)] / f_grid
    ax.pcolormesh(glon[ix], glat[iy], z, cmap=sm.cmap, norm=sm.norm, shading="gouraud", rasterized=True)
    draw_bathy(ax)                                   # etopo2 contours + continent (drifter map cell)
    for p_, col in (("cyclone", C_CYC), ("anticyclone", C_AC)):
        for c, ls in (("outermost_contour", "--"), ("max_speed_contour", "-")):
            for _, xy in toe_day(p_, c, k):
                ax.plot(xy[:, 0], xy[:, 1], ls, color=col, lw=0.5, alpha=0.6)
    for n in DIPOLE:
        if k in toe_xy[n]:
            ax.plot(toe_xy[n][k][:, 0], toe_xy[n][k][:, 1], color=EDDY_STYLE[n]["color"], lw=2.2)
        if n in lav_daily and k in lav_daily[n]:
            ax.plot(*broken(*lav_daily[n][k]), color=C_LAVD, lw=2.2)
    h = k * 24
    hs = max(0, h - TAIL_DAYS * 24)
    ax.plot(HX[hs:h + 1], HY[hs:h + 1], color="k", lw=0.6)
    ins = np.zeros(len(ids), bool)
    for n, m in inside_lavd.items():
        ax.plot(RX[k][m[k]], RY[k][m[k]], EDDY_STYLE[n]["marker"], mfc=C_LAVD, mec="k", ms=6, zorder=8)
        ins |= m[k]
    ax.plot(RX[k][~ins], RY[k][~ins], "o", mfc="k", mec="w", mew=0.3, ms=4, zorder=7)
    setup(ax, ANIM_EXT)
    ax.set_title(f"{dtimes[k]:%d %b %Y}, day {k} of {T_DAYS}  ({DATA_LABEL})", fontsize=10)
    ax.legend(handles=handles, loc="lower left", fontsize=6.5, framealpha=0.85)


anim = FuncAnimation(fig, frame, frames=range(T_DAYS + 1), interval=1000 / FPS)
f = DIR_FIG / f"haller_dipole_animation_{ftag}_{cdtag(cd)}.mp4"
try:
    anim.save(f, writer=FFMpegWriter(fps=FPS, bitrate=2400))
except (FileNotFoundError, RuntimeError):
    f = f.with_suffix(".gif")
    anim.save(f, writer=PillowWriter(fps=FPS))
plt.close(fig)
print("saved", f)
if "ipykernel" in __import__("sys").modules:
    from IPython.display import Video, Image, display
    display(Video(str(f), embed=True) if f.suffix == ".mp4" else Image(str(f)))

# %% [markdown]
# ## Drifters inside the dipole eddies seen by SWOT: vorticity
# 13 Jul: dipole anticyclone; 23 Jul: dipole cyclone. Selected drifters: on the swath (closer than
# SWOT_MAX_KM to a valid pixel) and inside that eddy's TOEddies contour (TOE_CONTOUR) of the day,
# at the time of a SWOT pass of that date. For each case:
# * (a) SWOT zeta/f zoomed on the eddy, one map per pass, selected drifters labelled (+-12 h tracks);
# * (b) zeta/f along each selected drifter's track, +-12 h around the pass: SWOT (where the track
#   is on the swath) vs AVISO at the same positions. Differences = structures AVISO does not resolve;
# * (c) zeta/f of the selected drifters over +-WIN_DAYS: AVISO (lines), SWOT at every pass where
#   the drifter is on the swath (markers); loop spin (dotted) if SHOW_SPIN.
# The printed table also says if the drifter is inside the LAVD vortex (same test as the drifter cell).

# %%
CASES = []   # T14: the dipole SWOT case studies (13 Jul AC, 23 Jul C) do not apply; add (eddy, date) pairs here
WIN_DAYS = 6             # half-width of the time-series window (days)
ZOOM = 1.0               # deg added around the eddy contour in the maps
PAL = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2", "#CC79A7", "#F0E442"]  # Okabe-Ito
LS_CYCLE = ["-", "--", "-."]                                   # when there are more than 8 drifters
SHOW_SPIN = False        # True: also draw the loop spin 2 dtheta/dt / f in panel (c)
C_SWOT = "#CC79A7"       # Okabe-Ito reddish purple (AVISO stays black)
SWOT_HALF_H = 12         # hours of track sampled on each side of the pass
VORT_DAYS = 30  

def swot_sampler(p):
    """Function (x, y) -> SWOT zeta/f at the nearest valid pixel (NaN farther than SWOT_MAX_KM)."""
    ok = np.isfinite(p["zeta"])
    cosm = np.cos(np.deg2rad(np.nanmean(p["lat"])))
    tree = cKDTree(np.column_stack([p["lon"][ok] * cosm, p["lat"][ok]]) * 111.2)
    zf = (p["zeta"] / p["f"])[ok]

    def at(x, y):
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        out = np.full(x.shape, np.nan)
        fin = np.isfinite(x) & np.isfinite(y)
        if fin.any():
            d, i = tree.query(np.column_stack([x[fin] * cosm, y[fin]]) * 111.2)
            out[fin] = np.where(d < SWOT_MAX_KM, zf[i], np.nan)
        return out
    return at

# %% [markdown]
# ## Vorticity along the drifters seen by SWOT inside each dipole eddy
# Same panels as the figure above, one figure per case of CASES (13 Jul anticyclone, 23 Jul cyclone),
# with only the drifters that were on the swath inside the eddy's TOEddies contour at a pass of
# that date. Dashed grey lines: the passes of that date.

# %%
def drifters_seen(n, date):
    """Indices of the drifters on the swath and inside the TOEddies contour of eddy n at a pass on `date`,
    and the times (days since t0) of those passes."""
    js_, tps = set(), []
    for p, tp, hx, hy, ul, vl, on in passes:
        if f"{p['time']:%Y-%m-%d}" != date:
            continue
        k = int(round(tp))
        if k not in toe_xy[n]:
            continue
        tps.append(tp)
        fin = np.isfinite(hx)
        ins = np.zeros(len(ids), bool)
        ins[fin] = MplPath(toe_xy[n][k]).contains_points(np.column_stack([hx[fin], hy[fin]]))
        js_ |= set(np.flatnonzero(on & ins))
    return sorted(js_), tps

def aviso_zf(x, y, t):
    """AVISO zeta/f at points x, y, time t (days since t0)."""
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    out = np.full(x.shape, np.nan)
    fin = np.isfinite(x) & np.isfinite(y)
    if fin.any():
        out[fin] = field(["zeta"], x[fin], y[fin], t)[0] / (2 * OMEGA_E * np.sin(np.deg2rad(y[fin])))
    return out


samplers = {q[0]["name"]: swot_sampler(q[0]) for q in passes}

# %% [markdown]
# ## SWOT maps and drifter vorticity, one figure per dipole eddy
# Top: SWOT zeta/f at each pass of the date, zoomed on the eddy, selected drifters labelled (+-12 h tracks).
# Bottom: zeta/f along each selected drifter, in the drifter's map colour: AVISO (thin line) and SWOT
# (thick line, +-SWOT_HALF_H h around each pass; dot with a black edge = pass time).
# Shading: inside the LAVD vortex. Dashed lines in the eddy colour: the drifter enters / leaves the
# TOEddies contour (top bar: inside). Dotted grey lines: the passes of the date.
# Maps: zeta/f > 0 (cyclonic) blue, < 0 (anticyclonic) red.
# Needs the two cells above (drifters_seen, samplers, setup, broken, ZOOM, ...).

# %%
import matplotlib.patheffects as pe

# Okabe-Ito without the contour colours (TOEddies AC/C, LAVD), completed with Tol colours
PAL_DR = ["#000000", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442", "#332288", "#882255", "#999933"]
LS_DR = ["-", "--", ":"]           # cycled when there are more drifters than colours

for n, date in CASES:
    js_c, tps = drifters_seen(n, date)
    cps = [q for q in passes if f"{q[0]['time']:%Y-%m-%d}" == date and int(round(q[1])) in toe_xy[n]]
    if not js_c:
        print(f"{n}, {date}: no drifter on the swath inside the eddy")
        continue
    print(f"{n}, {date}: {', '.join(ids[j] for j in js_c)}")
    sty = {j: dict(color=PAL_DR[i % len(PAL_DR)], ls=LS_DR[(i // len(PAL_DR)) % len(LS_DR)])
           for i, j in enumerate(js_c)}

    ncol = min(4, len(js_c))
    nrow = int(np.ceil(len(js_c) / ncol))
    W = 4 * max(ncol, 2)
    top_h = 5.2 if ncol > 2 else 3.8
    fig = plt.figure(figsize=(W, top_h + 2.3 * nrow + 0.8), dpi=150)
    top, bot = fig.subfigures(2, 1, height_ratios=[top_h, 2.3 * nrow + 0.8])

    # ---- top: SWOT maps ----------------------------------------------------------------------
    xy_all = np.concatenate([toe_xy[n][int(round(q[1]))] for q in cps])
    zext = [xy_all[:, 0].min() - ZOOM, xy_all[:, 0].max() + ZOOM,
            xy_all[:, 1].min() - ZOOM, xy_all[:, 1].max() + ZOOM]
    maxs = top.subplots(1, len(cps), squeeze=False)[0]
    for c, (ax, (p, tp, hx, hy, ul, vl, on)) in enumerate(zip(maxs, cps)):
        k = int(round(tp))
        pc = ax.pcolormesh(p["lon"], p["lat"], p["zeta"] / p["f"], cmap=cmocean.cm.balance_r,
                           vmin=-1, vmax=1, shading="nearest", rasterized=True)
        ax.contour(p["lon"], p["lat"], p["adt"], levels=np.arange(-1, 2, SWOT_ADT_STEP), colors="0.3",
                   linewidths=0.3)
        ax.plot(toe_xy[n][k][:, 0], toe_xy[n][k][:, 1], color=EDDY_STYLE[n]["color"], lw=1.8)
        if n in lav_daily and k in lav_daily[n]:
            ax.plot(*broken(*lav_daily[n][k]), color=C_LAVD, lw=1.5)
        h = np.searchsorted(th, tp)
        tr = slice(max(h - 12, 0), h + 13)
        for j in range(len(ids)):
            if j in sty:
                ax.plot(HX[tr, j], HY[tr, j], color=sty[j]["color"], ls=sty[j]["ls"], lw=1.4)
                ax.plot(hx[j], hy[j], "o", mfc=sty[j]["color"], mec="w", ms=6, zorder=8)
                ax.text(hx[j] + 0.04, hy[j] + 0.04, ids[j], fontsize=6, color=sty[j]["color"], zorder=9,
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="w")])
            else:
                ax.plot(HX[tr, j], HY[tr, j], color="0.5", lw=0.5)
                ax.plot(hx[j], hy[j], "o", mfc="w", mec="0.5", ms=3)
        setup(ax, zext)
        if c:
            ax.set_ylabel("")
        ax.set_title(f"({'abcdefgh'[c]}) SWOT {p['time']:%d %b %H:%M} UTC (day {tp:.1f})", fontsize=9)
    top.colorbar(pc, ax=maxs, shrink=0.85, label=r"SWOT $\zeta/f$")

    # ---- bottom: vorticity along each drifter -------------------------------------------------
    axs = bot.subplots(nrow, ncol, sharex=True, sharey=True, squeeze=False)
    for ax, j in zip(axs.flat, js_c):
        col, ls = sty[j]["color"], sty[j]["ls"]
        shade_inside(ax, j)
        mark_toe(ax, j)
        ax.plot(th, Z_AVISO[:, j] / FC[:, j], color=col, ls=ls, lw=0.9, alpha=0.8)
        for p, tp, hx, hy, ul, vl, on in passes:
            if not on[j] or tp > VORT_DAYS:
                continue
            h = np.searchsorted(th, tp)
            hh = np.arange(max(h - SWOT_HALF_H, 0), min(h + SWOT_HALF_H + 1, len(th)))
            ax.plot(th[hh], samplers[p["name"]](HX[hh, j], HY[hh, j]), color=col, lw=2.4, solid_capstyle="round")
            ax.plot(tp, samplers[p["name"]](hx[j], hy[j])[0], "o", mfc=col, mec="k", mew=0.6, ms=5, zorder=8)
        for tp in tps:
            ax.axvline(tp, color="0.5", lw=0.6, ls=":")
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_title(ids[j], fontsize=9, pad=2, color=col, fontweight="bold",
                     path_effects=[pe.withStroke(linewidth=1, foreground="0.6")] if col == "#F0E442" else None)
        ax.set_xlim(0, VORT_DAYS)
        ax.set_ylim(-1, 1)
    for ax in axs.flat[len(js_c):]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("days since t0")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\zeta / f$")
    hl = [mlines.Line2D([], [], color=EDDY_STYLE[n]["color"], lw=1.8, label=f"TOEddies {TOE_LABEL}"),
          mlines.Line2D([], [], color=C_LAVD, lw=1.5, label=f"LAVD boundary, {cd_label(cd)}"),
          mlines.Line2D([], [], color="0.5", lw=0.5, marker="o", mfc="w", ms=3, label="other drifters"),
          mlines.Line2D([], [], color="0.3", lw=0.9, label=r"AVISO $\zeta/f$ at the drifter"),
          mlines.Line2D([], [], color="0.3", lw=2.4, marker="o", mec="k", ms=5,
                        label=rf"SWOT $\zeta/f$ along the track ($\pm${SWOT_HALF_H} h"),
          mlines.Line2D([], [], color="0.5", lw=0.6, ls=":", label=f"SWOT passes of {pd.Timestamp(date):%d %b}")]
    hl += toe_lavd_handles()
    bot.legend(handles=hl, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.02))
    bot.subplots_adjust(top=0.93, bottom=0.12, hspace=0.3, wspace=0.08)
    fig.suptitle(f"Drifters inside the {n} seen by SWOT on {pd.Timestamp(date):%d %b %Y}", fontsize=10)
    f = DIR_FIG / f"haller_swot_{EDDY_STYLE[n]['short']}_{date.replace('-', '')}_maps_vorticity_{ftag}_{cdtag(cd)}.png"
    fig.savefig(f, bbox_inches="tight")
    plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
    print("saved", f)

# %% [markdown]
# ## Strain along the drifters (AVISO and SWOT)
# Strain rate sigma = sqrt((du/dx - dv/dy)^2 + (dv/dx + du/dy)^2) (normal + shear strain), shown as
# sigma / |f| (always >= 0). AVISO: from the gridded geostrophic velocity of the LAVD field, interpolated
# at the drifters. SWOT: from `ugos_filtered`, `vgos_filtered` on the swath, with the same chain rule
# as the vorticity. Same figures as for the vorticity: all drifters, then one figure per dipole eddy
# with the SWOT maps. LAVD shading and TOEddies marks as in the vorticity figures.

# %%
STRAIN_MAX = 0.5        # upper limit of the strain / |f| axes and colour scale


def strain_lonlat(u, v, lon, lat):
    """Strain rate (s^-1) of u, v (m/s) on a regular lon / lat grid, arrays (..., lat, lon)."""
    dx = lavd.R_EARTH * np.cos(np.deg2rad(lat))[:, None] * np.deg2rad(np.gradient(lon))[None, :]
    dy = lavd.R_EARTH * np.deg2rad(np.gradient(lat))[:, None]
    ux, uy = np.gradient(u, axis=-1) / dx, np.gradient(u, axis=-2) / dy
    vx, vy = np.gradient(v, axis=-1) / dx, np.gradient(v, axis=-2) / dy
    return np.hypot(ux - vy, vx + uy)


def swath_strain(lon, lat, u, v):
    """Strain rate on the swath grid (lines x pixels), local metric coordinates (see swath_vorticity)."""
    x = np.deg2rad(lon) * lavd.R_EARTH * np.cos(np.deg2rad(lat))
    y = np.deg2rad(lat) * lavd.R_EARTH
    xi, xj = np.gradient(x)
    yi, yj = np.gradient(y)
    J = xi * yj - xj * yi
    ddx = lambda a: (yj * np.gradient(a)[0] - yi * np.gradient(a)[1]) / J
    ddy = lambda a: (-xj * np.gradient(a)[0] + xi * np.gradient(a)[1]) / J
    return np.hypot(ddx(u) - ddy(v), ddx(v) + ddy(u))


# AVISO strain on the LAVD field grid (land = 0, like zeta), then along the drifters
sig = strain_lonlat(ds.ugos.values.astype(float), ds.vgos.values.astype(float), glon, glat)
field.fields["strain"] = np.nan_to_num(sig)
S_AVISO = np.full_like(HX, np.nan)
for h in range(len(th)):
    ok = np.isfinite(HX[h])
    if ok.any():
        S_AVISO[h, ok] = field(["strain"], HX[h, ok], HY[h, ok], th[h])[0]

# SWOT strain on each pass, and samplers (x, y) -> sigma / |f| at the nearest valid pixel
for q in passes:
    q[0]["strain"] = swath_strain(q[0]["lon"], q[0]["lat"], q[0]["u"], q[0]["v"])


def swot_sampler_strain(p):
    ok = np.isfinite(p["strain"])
    cosm = np.cos(np.deg2rad(np.nanmean(p["lat"])))
    tree = cKDTree(np.column_stack([p["lon"][ok] * cosm, p["lat"][ok]]) * 111.2)
    sf = (p["strain"] / np.abs(p["f"]))[ok]

    def at(x, y):
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        out = np.full(x.shape, np.nan)
        fin = np.isfinite(x) & np.isfinite(y)
        if fin.any():
            d, i = tree.query(np.column_stack([x[fin] * cosm, y[fin]]) * 111.2)
            out[fin] = np.where(d < SWOT_MAX_KM, sf[i], np.nan)
        return out
    return at


samplers_s = {q[0]["name"]: swot_sampler_strain(q[0]) for q in passes}

# %%
# ---- strain along every drifter: AVISO (black) and SWOT (pink, +-SWOT_HALF_H h around each pass) --------
ncol = 4
nrow = int(np.ceil(len(ids) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(16, 2.2 * nrow), dpi=150, sharex=True, sharey=True)
for j, did in enumerate(ids):
    ax = axs.flat[j]
    shade_inside(ax, j)
    mark_toe(ax, j)
    ax.plot(th, S_AVISO[:, j] / np.abs(FC[:, j]), color="k", lw=1.0)
    for p, tp, hx, hy, ul, vl, on in passes:
        if not on[j] or tp > VORT_DAYS:
            continue
        h = np.searchsorted(th, tp)
        hh = np.arange(max(h - SWOT_HALF_H, 0), min(h + SWOT_HALF_H + 1, len(th)))
        ax.plot(th[hh], samplers_s[p["name"]](HX[hh, j], HY[hh, j]), color=C_SWOT, lw=1.6)
        ax.plot(tp, samplers_s[p["name"]](hx[j], hy[j])[0], "o", mfc=C_SWOT, mec="k", mew=0.4, ms=4, zorder=8)
    ax.set_title(f"{did} (launched {pd.Timestamp(ev_of[did]):%d %b})", fontsize=8, pad=2)
    ax.set_xlim(0, VORT_DAYS)
    ax.set_ylim(0, STRAIN_MAX)
for ax in axs.flat[len(ids):]:
    ax.axis("off")
for ax in axs[-1]:
    ax.set_xlabel("days since t0")
for ax in axs[:, 0]:
    ax.set_ylabel(r"$\sigma / |f|$")
handles = [mlines.Line2D([], [], color="k", label=r"AVISO strain $\sigma/|f|$ at the drifter"),
           mlines.Line2D([], [], color=C_SWOT, lw=1.6, marker="o", mec="k", ms=4,
                         label=rf"SWOT $\sigma/|f|$ along the track ($\pm${SWOT_HALF_H} h; dot = pass time)")]
handles += toe_lavd_handles()
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle(f"Strain along the {DRIFT_LABEL} touching or entering the eddies: AVISO and SWOT", y=1.0)
fig.tight_layout(rect=(0, 0.03, 1, 1))
f = DIR_FIG / f"haller_drifters_strain_{ftag}_{cdtag(cd)}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %%
# ---- SWOT strain maps and drifter strain, one figure per dipole eddy (as the vorticity figure) ----------
for n, date in CASES:
    js_c, tps = drifters_seen(n, date)
    cps = [q for q in passes if f"{q[0]['time']:%Y-%m-%d}" == date and int(round(q[1])) in toe_xy[n]]
    if not js_c:
        print(f"{n}, {date}: no drifter on the swath inside the eddy")
        continue
    sty = {j: dict(color=PAL_DR[i % len(PAL_DR)], ls=LS_DR[(i // len(PAL_DR)) % len(LS_DR)])
           for i, j in enumerate(js_c)}
    ncol = min(4, len(js_c))
    nrow = int(np.ceil(len(js_c) / ncol))
    W = 4 * max(ncol, 2)
    top_h = 5.2 if ncol > 2 else 3.8
    fig = plt.figure(figsize=(W, top_h + 2.3 * nrow + 0.8), dpi=150)
    top, bot = fig.subfigures(2, 1, height_ratios=[top_h, 2.3 * nrow + 0.8])

    # ---- top: SWOT strain maps
    xy_all = np.concatenate([toe_xy[n][int(round(q[1]))] for q in cps])
    zext = [xy_all[:, 0].min() - ZOOM, xy_all[:, 0].max() + ZOOM,
            xy_all[:, 1].min() - ZOOM, xy_all[:, 1].max() + ZOOM]
    maxs = top.subplots(1, len(cps), squeeze=False)[0]
    for c, (ax, (p, tp, hx, hy, ul, vl, on)) in enumerate(zip(maxs, cps)):
        k = int(round(tp))
        pc = ax.pcolormesh(p["lon"], p["lat"], p["strain"] / np.abs(p["f"]), cmap="Blues",
                           vmin=0, vmax=STRAIN_MAX, shading="nearest", rasterized=True)
        ax.contour(p["lon"], p["lat"], p["adt"], levels=np.arange(-1, 2, SWOT_ADT_STEP), colors="0.3",
                   linewidths=0.3)
        ax.plot(toe_xy[n][k][:, 0], toe_xy[n][k][:, 1], color=EDDY_STYLE[n]["color"], lw=1.8)
        if n in lav_daily and k in lav_daily[n]:
            ax.plot(*broken(*lav_daily[n][k]), color=C_LAVD, lw=1.5)
        h = np.searchsorted(th, tp)
        tr = slice(max(h - 12, 0), h + 13)
        for j in range(len(ids)):
            if j in sty:
                ax.plot(HX[tr, j], HY[tr, j], color=sty[j]["color"], ls=sty[j]["ls"], lw=1.4)
                ax.plot(hx[j], hy[j], "o", mfc=sty[j]["color"], mec="w", ms=6, zorder=8)
                ax.text(hx[j] + 0.04, hy[j] + 0.04, ids[j], fontsize=6, color=sty[j]["color"], zorder=9,
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="w")])
            else:
                ax.plot(HX[tr, j], HY[tr, j], color="0.5", lw=0.5)
                ax.plot(hx[j], hy[j], "o", mfc="w", mec="0.5", ms=3)
        setup(ax, zext)
        if c:
            ax.set_ylabel("")
        ax.set_title(f"({'abcdefgh'[c]}) SWOT {p['time']:%d %b %H:%M} UTC (day {tp:.1f})", fontsize=9)
    top.colorbar(pc, ax=maxs, shrink=0.85, extend="max", label=r"SWOT strain $\sigma/|f|$")

    # ---- bottom: strain along each drifter
    axs = bot.subplots(nrow, ncol, sharex=True, sharey=True, squeeze=False)
    for ax, j in zip(axs.flat, js_c):
        col, ls = sty[j]["color"], sty[j]["ls"]
        shade_inside(ax, j)
        mark_toe(ax, j)
        ax.plot(th, S_AVISO[:, j] / np.abs(FC[:, j]), color=col, ls=ls, lw=0.9, alpha=0.8)
        for p, tp, hx, hy, ul, vl, on in passes:
            if not on[j] or tp > VORT_DAYS:
                continue
            h = np.searchsorted(th, tp)
            hh = np.arange(max(h - SWOT_HALF_H, 0), min(h + SWOT_HALF_H + 1, len(th)))
            ax.plot(th[hh], samplers_s[p["name"]](HX[hh, j], HY[hh, j]), color=col, lw=2.4,
                    solid_capstyle="round")
            ax.plot(tp, samplers_s[p["name"]](hx[j], hy[j])[0], "o", mfc=col, mec="k", mew=0.6, ms=5, zorder=8)
        for tp in tps:
            ax.axvline(tp, color="0.5", lw=0.6, ls=":")
        ax.set_title(ids[j], fontsize=9, pad=2, color=col, fontweight="bold",
                     path_effects=[pe.withStroke(linewidth=1, foreground="0.6")] if col == "#F0E442" else None)
        ax.set_xlim(0, VORT_DAYS)
        ax.set_ylim(0, STRAIN_MAX)
    for ax in axs.flat[len(js_c):]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("days since t0")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\sigma / |f|$")
    hl = [mlines.Line2D([], [], color=EDDY_STYLE[n]["color"], lw=1.8, label=f"TOEddies {TOE_LABEL} (maps)"),
          mlines.Line2D([], [], color=C_LAVD, lw=1.5, label=f"LAVD boundary, {cd_label(cd)} (maps)"),
          mlines.Line2D([], [], color="0.5", lw=0.5, marker="o", mfc="w", ms=3, label="other drifters (maps)"),
          mlines.Line2D([], [], color="0.3", lw=0.9, label=r"AVISO $\sigma/|f|$ at the drifter"),
          mlines.Line2D([], [], color="0.3", lw=2.4, marker="o", mec="k", ms=5,
                        label=rf"SWOT $\sigma/|f|$ along the track ($\pm${SWOT_HALF_H} h; dot = pass time)"),
          mlines.Line2D([], [], color="0.5", lw=0.6, ls=":", label=f"SWOT passes of {pd.Timestamp(date):%d %b}")]
    hl += toe_lavd_handles()
    bot.legend(handles=hl, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.02))
    bot.subplots_adjust(top=0.93, bottom=0.12, hspace=0.3, wspace=0.08)
    fig.suptitle(f"Drifters inside the {n} seen by SWOT on {pd.Timestamp(date):%d %b %Y}: strain", fontsize=10)
    f = DIR_FIG / f"haller_swot_{EDDY_STYLE[n]['short']}_{date.replace('-', '')}_maps_strain_{ftag}_{cdtag(cd)}.png"
    fig.savefig(f, bbox_inches="tight")
    plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
    print("saved", f)

# %%
# ---- vorticity along every drifter: AVISO (black) and SWOT (pink, +-SWOT_HALF_H h around each pass) -----
ncol = 4
nrow = int(np.ceil(len(ids) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(16, 2.2 * nrow), dpi=150, sharex=True, sharey=True)
for j, did in enumerate(ids):
    ax = axs.flat[j]
    shade_inside(ax, j)
    mark_toe(ax, j)
    ax.plot(th, Z_AVISO[:, j] / FC[:, j], color="k", lw=1.0)
    for p, tp, hx, hy, ul, vl, on in passes:
        if not on[j] or tp > VORT_DAYS:
            continue
        h = np.searchsorted(th, tp)
        hh = np.arange(max(h - SWOT_HALF_H, 0), min(h + SWOT_HALF_H + 1, len(th)))
        ax.plot(th[hh], samplers[p["name"]](HX[hh, j], HY[hh, j]), color=C_SWOT, lw=1.6)
        ax.plot(tp, samplers[p["name"]](hx[j], hy[j])[0], "o", mfc=C_SWOT, mec="k", mew=0.4, ms=4, zorder=8)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_title(f"{did} (launched {pd.Timestamp(ev_of[did]):%d %b})", fontsize=8, pad=2)
    ax.set_xlim(0, VORT_DAYS)
    ax.set_ylim(-1, 1)
for ax in axs.flat[len(ids):]:
    ax.axis("off")
for ax in axs[-1]:
    ax.set_xlabel("days since t0")
for ax in axs[:, 0]:
    ax.set_ylabel(r"$\zeta / f$")
handles = [mlines.Line2D([], [], color="k", label=r"AVISO $\zeta/f$ at the drifter ($> 0$: cyclonic)"),
           mlines.Line2D([], [], color=C_SWOT, lw=1.6, marker="o", mec="k", ms=4,
                         label=rf"SWOT $\zeta/f$ along the track ($\pm${SWOT_HALF_H} h; dot = pass time)")]
handles += toe_lavd_handles()
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle(f"Vorticity along the {DRIFT_LABEL} touching or entering the eddies: AVISO and SWOT", y=1.0)
fig.tight_layout(rect=(0, 0.03, 1, 1))
f = DIR_FIG / f"haller_drifters_vorticity_swot_{ftag}_{cdtag(cd)}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %% [markdown]
# ## Okubo-Weiss parameter along the drifters (AVISO and SWOT)
# W = sigma^2 - zeta^2 (strain squared minus vorticity squared), shown as W / f^2 = (sigma/f)^2 - (zeta/f)^2.
# W < 0: rotation dominates (eddy cores, purple); W > 0: strain dominates (eddy edges, filaments, between
# eddies, orange). AVISO: W from sigma and zeta of each daily map, interpolated at the drifters.
# SWOT: from the swath sigma and zeta of each pass. Needs the strain cells above. Same figures as for the
# vorticity and the strain, with the LAVD shading and the TOEddies marks.

# %%
OW_MAX = 0.3          # limits of the W / f^2 axes and colour scale (+-)
CMAP_OW = plt.cm.PuOr_r  # purple: W < 0 (rotation), orange: W > 0 (strain); red / blue stay for the eddies

# AVISO W on the LAVD field grid, then along the drifters
field.fields["ow"] = field.fields["strain"] ** 2 - field.fields["zeta"] ** 2
W_AVISO = np.full_like(HX, np.nan)
for h in range(len(th)):
    ok = np.isfinite(HX[h])
    if ok.any():
        W_AVISO[h, ok] = field(["ow"], HX[h, ok], HY[h, ok], th[h])[0]
OW_F = W_AVISO / FC ** 2                               # W / f^2 along the drifters

# SWOT W on each pass, and samplers (x, y) -> W / f^2 at the nearest valid pixel
for q in passes:
    q[0]["ow"] = q[0]["strain"] ** 2 - q[0]["zeta"] ** 2


def swot_sampler_ow(p):
    ok = np.isfinite(p["ow"])
    cosm = np.cos(np.deg2rad(np.nanmean(p["lat"])))
    tree = cKDTree(np.column_stack([p["lon"][ok] * cosm, p["lat"][ok]]) * 111.2)
    wf = (p["ow"] / p["f"] ** 2)[ok]

    def at(x, y):
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        out = np.full(x.shape, np.nan)
        fin = np.isfinite(x) & np.isfinite(y)
        if fin.any():
            d, i = tree.query(np.column_stack([x[fin] * cosm, y[fin]]) * 111.2)
            out[fin] = np.where(d < SWOT_MAX_KM, wf[i], np.nan)
        return out
    return at


samplers_w = {q[0]["name"]: swot_sampler_ow(q[0]) for q in passes}

# %%
# ---- Okubo-Weiss along every drifter: AVISO (black) and SWOT (pink, +-SWOT_HALF_H h around each pass) ----
ncol = 4
nrow = int(np.ceil(len(ids) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(16, 2.2 * nrow), dpi=150, sharex=True, sharey=True)
for j, did in enumerate(ids):
    ax = axs.flat[j]
    shade_inside(ax, j)
    mark_toe(ax, j)
    ax.plot(th, OW_F[:, j], color="k", lw=1.0)
    for p, tp, hx, hy, ul, vl, on in passes:
        if not on[j] or tp > VORT_DAYS:
            continue
        h = np.searchsorted(th, tp)
        hh = np.arange(max(h - SWOT_HALF_H, 0), min(h + SWOT_HALF_H + 1, len(th)))
        ax.plot(th[hh], samplers_w[p["name"]](HX[hh, j], HY[hh, j]), color=C_SWOT, lw=1.6)
        ax.plot(tp, samplers_w[p["name"]](hx[j], hy[j])[0], "o", mfc=C_SWOT, mec="k", mew=0.4, ms=4, zorder=8)
    ax.set_title(f"{did} (launched {pd.Timestamp(ev_of[did]):%d %b})", fontsize=8, pad=2)
    ax.set_xlim(0, VORT_DAYS)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_ylim(-OW_MAX, OW_MAX)
for ax in axs.flat[len(ids):]:
    ax.axis("off")
for ax in axs[-1]:
    ax.set_xlabel("days since t0")
for ax in axs[:, 0]:
    ax.set_ylabel(r"$W / f^2$")
handles = [mlines.Line2D([], [], color="k", label=r"AVISO $W/f^2$ at the drifter ($< 0$: rotation, $> 0$: strain)"),
           mlines.Line2D([], [], color=C_SWOT, lw=1.6, marker="o", mec="k", ms=4,
                         label=rf"SWOT $W/f^2$ along the track ($\pm${SWOT_HALF_H} h; dot = pass time)")]
handles += toe_lavd_handles()
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle(f"Okubo-Weiss parameter along the {DRIFT_LABEL} touching or entering the eddies: AVISO and SWOT", y=1.0)
fig.tight_layout(rect=(0, 0.03, 1, 1))
f = DIR_FIG / f"haller_drifters_okuboweiss_{ftag}_{cdtag(cd)}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %%
# ---- SWOT Okubo-Weiss maps and drifter W, one figure per dipole eddy (as the vorticity figure) --------
for n, date in CASES:
    js_c, tps = drifters_seen(n, date)
    cps = [q for q in passes if f"{q[0]['time']:%Y-%m-%d}" == date and int(round(q[1])) in toe_xy[n]]
    if not js_c:
        print(f"{n}, {date}: no drifter on the swath inside the eddy")
        continue
    sty = {j: dict(color=PAL_DR[i % len(PAL_DR)], ls=LS_DR[(i // len(PAL_DR)) % len(LS_DR)])
           for i, j in enumerate(js_c)}
    ncol = min(4, len(js_c))
    nrow = int(np.ceil(len(js_c) / ncol))
    W = 4 * max(ncol, 2)
    top_h = 5.2 if ncol > 2 else 3.8
    fig = plt.figure(figsize=(W, top_h + 2.3 * nrow + 0.8), dpi=150)
    top, bot = fig.subfigures(2, 1, height_ratios=[top_h, 2.3 * nrow + 0.8])

    # ---- top: SWOT Okubo-Weiss maps
    xy_all = np.concatenate([toe_xy[n][int(round(q[1]))] for q in cps])
    zext = [xy_all[:, 0].min() - ZOOM, xy_all[:, 0].max() + ZOOM,
            xy_all[:, 1].min() - ZOOM, xy_all[:, 1].max() + ZOOM]
    maxs = top.subplots(1, len(cps), squeeze=False)[0]
    for c, (ax, (p, tp, hx, hy, ul, vl, on)) in enumerate(zip(maxs, cps)):
        k = int(round(tp))
        pc = ax.pcolormesh(p["lon"], p["lat"], p["ow"] / p["f"] ** 2, cmap=CMAP_OW,
                           vmin=-OW_MAX, vmax=OW_MAX, shading="nearest", rasterized=True)
        ax.contour(p["lon"], p["lat"], p["adt"], levels=np.arange(-1, 2, SWOT_ADT_STEP), colors="0.3",
                   linewidths=0.3)
        ax.plot(toe_xy[n][k][:, 0], toe_xy[n][k][:, 1], color=EDDY_STYLE[n]["color"], lw=1.8)
        if n in lav_daily and k in lav_daily[n]:
            ax.plot(*broken(*lav_daily[n][k]), color=C_LAVD, lw=1.5)
        h = np.searchsorted(th, tp)
        tr = slice(max(h - 12, 0), h + 13)
        for j in range(len(ids)):
            if j in sty:
                ax.plot(HX[tr, j], HY[tr, j], color=sty[j]["color"], ls=sty[j]["ls"], lw=1.4)
                ax.plot(hx[j], hy[j], "o", mfc=sty[j]["color"], mec="w", ms=6, zorder=8)
                ax.text(hx[j] + 0.04, hy[j] + 0.04, ids[j], fontsize=6, color=sty[j]["color"], zorder=9,
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="w")])
            else:
                ax.plot(HX[tr, j], HY[tr, j], color="0.5", lw=0.5)
                ax.plot(hx[j], hy[j], "o", mfc="w", mec="0.5", ms=3)
        setup(ax, zext)
        if c:
            ax.set_ylabel("")
        ax.set_title(f"({'abcdefgh'[c]}) SWOT {p['time']:%d %b %H:%M} UTC (day {tp:.1f})", fontsize=9)
    top.colorbar(pc, ax=maxs, shrink=0.85, extend="both", label=r"SWOT $W/f^2$")

    # ---- bottom: W along each drifter
    axs = bot.subplots(nrow, ncol, sharex=True, sharey=True, squeeze=False)
    for ax, j in zip(axs.flat, js_c):
        col, ls = sty[j]["color"], sty[j]["ls"]
        shade_inside(ax, j)
        mark_toe(ax, j)
        ax.plot(th, OW_F[:, j], color=col, ls=ls, lw=0.9, alpha=0.8)
        for p, tp, hx, hy, ul, vl, on in passes:
            if not on[j] or tp > VORT_DAYS:
                continue
            h = np.searchsorted(th, tp)
            hh = np.arange(max(h - SWOT_HALF_H, 0), min(h + SWOT_HALF_H + 1, len(th)))
            ax.plot(th[hh], samplers_w[p["name"]](HX[hh, j], HY[hh, j]), color=col, lw=2.4,
                    solid_capstyle="round")
            ax.plot(tp, samplers_w[p["name"]](hx[j], hy[j])[0], "o", mfc=col, mec="k", mew=0.6, ms=5, zorder=8)
        for tp in tps:
            ax.axvline(tp, color="0.5", lw=0.6, ls=":")
        ax.set_title(ids[j], fontsize=9, pad=2, color=col, fontweight="bold",
                     path_effects=[pe.withStroke(linewidth=1, foreground="0.6")] if col == "#F0E442" else None)
        ax.set_xlim(0, VORT_DAYS)
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_ylim(-OW_MAX, OW_MAX)
    for ax in axs.flat[len(js_c):]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("days since t0")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$W / f^2$")
    hl = [mlines.Line2D([], [], color=EDDY_STYLE[n]["color"], lw=1.8, label=f"TOEddies {TOE_LABEL} (maps)"),
          mlines.Line2D([], [], color=C_LAVD, lw=1.5, label=f"LAVD boundary, {cd_label(cd)} (maps)"),
          mlines.Line2D([], [], color="0.5", lw=0.5, marker="o", mfc="w", ms=3, label="other drifters (maps)"),
          mlines.Line2D([], [], color="0.3", lw=0.9, label=r"AVISO $W/f^2$ at the drifter"),
          mlines.Line2D([], [], color="0.3", lw=2.4, marker="o", mec="k", ms=5,
                        label=rf"SWOT $W/f^2$ along the track ($\pm${SWOT_HALF_H} h; dot = pass time)"),
          mlines.Line2D([], [], color="0.5", lw=0.6, ls=":", label=f"SWOT passes of {pd.Timestamp(date):%d %b}")]
    hl += toe_lavd_handles()
    bot.legend(handles=hl, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.02))
    bot.subplots_adjust(top=0.93, bottom=0.12, hspace=0.3, wspace=0.08)
    fig.suptitle(f"Drifters inside the {n} seen by SWOT on {pd.Timestamp(date):%d %b %Y}: Okubo-Weiss parameter", fontsize=10)
    f = DIR_FIG / f"haller_swot_{EDDY_STYLE[n]['short']}_{date.replace('-', '')}_maps_okuboweiss_{ftag}_{cdtag(cd)}.png"
    fig.savefig(f, bbox_inches="tight")
    plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
    print("saved", f)
