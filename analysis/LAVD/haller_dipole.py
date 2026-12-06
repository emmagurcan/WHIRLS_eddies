"""
Haller et al. (2016, JFM 795) section 10.5 applied to the WHIRLS dipole, starting on the
day the first drifters were launched (1 July 2026), with the convexity deficiency bound
d_max tested at 0.1 % (Haller), 1 %, 2.5 % and 5 %, and the 1 July drifters compared with
the LAVD material vortices and the TOEddies contours of the dipole.

This file is the script version of haller_dipole.ipynb: the notebook is built from this file
(one notebook cell per "# %%" block), so both run the same code. Run the script for the
heavy part (particles, boundary advection); the results are cached in data/LAVD/ and the
notebook (or a second script run) then only redraws the figures.

    python haller_dipole.py                      # t0 = 1 Jul, T = 90 d, 1/8 deg daily
    python haller_dipole.py --T 30               # shorter window
    python haller_dipole.py --haller-data        # 1/4 deg, 7-day maps (degraded AVISO)
    python haller_dipole.py --recompute          # ignore the caches

Haller's settings (sec. 10.5), kept as in the paper:
    t1 = t0 + 90 days, dx0 = 1/50 deg, LAVD / IVD maxima closer than 0.2 deg ignored,
    d_max = 1e-3, l_min = 2 pi 20 km, bilinear vorticity for LAVD, cubic for IVD,
    Eulerian vortices = same extraction applied to IVD(x, t0).
Not Haller: d_max = 1, 2.5, 5 % (sensitivity, LAVD only; the IVD vortices keep d_max = 0.1 %),
fixed-step RK4 instead of ode113, 100 contour levels.

Outputs (<ftag> = <t0>_<T>d, + _q7d for --haller-data; <cd> = cd0.1, cd1, cd2.5, cd5;
<run> = haller_<t0>_T<T>d, + _quarterdeg-7day for --haller-data: one figure folder per run)
    data/LAVD/haller_dipole_<t0>_+<T>d.nc                LAVD field (cache)
    data/LAVD/haller_dipole_<t0>_+<T>d_boundaries.pkl    boundaries + advected curves (cache)
    figures/LAVD/<run>/haller_dipole_fig10_<ftag>_<cd>.png     LAVD field, Lagrangian boundaries at t0 and t1
    figures/LAVD/<run>/haller_dipole_fig11_<ftag>_<cd>.png     Lagrangian / Eulerian / TOEddies at t0; IVD t0, t1
    figures/LAVD/<run>/haller_dipole_advected_<ftag>.png       dipole boundaries advected (one row per family)
    figures/LAVD/<run>/haller_dipole_dmax_sensitivity_<ftag>.png
    figures/LAVD/<run>/haller_dipole_metrics_<ftag>.csv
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
BASE = Path("/Users/emmagurcan/Documents/France/ENS/Speich/WHIRLS")
DIR_SSH = BASE / "data/SSH/april_nov"
DIR_TOE = BASE / "data/TOEDDIES/TOEDDIES_better_ADT"   # TOEddies contours at t0 (better ADT)
DIR_TOE_DAILY = BASE / "data/TOEDDIES/AVISO_BIG"       # TOEddies every day (to follow the dipole)
DIR_OUT = BASE / "data/LAVD"
FIG_ROOT = BASE / "figures/LAVD"                     # one sub-folder per run (DIR_FIG below)

# ---------------- Haller et al. (2016) sec. 10.5 ----------------
T_DAYS = 90
RES = 1 / 50                     # dx0
PEAK_SEP_DEG = 0.2               # maxima closer than this are ignored
D_MAX = 1e-3                     # Haller's convexity deficiency bound (fraction)
L_MIN_KM = 2 * np.pi * 20.0      # arclength threshold
# ---------------- this study ----------------
T0 = "2026-07-01"                # first drifter deployment (23 drifters, 1 Jul)
EVENT = "2026-07-01"             # drifter deployment event compared with the vortices
CD_LIST = (1e-3, 1e-2, 2.5e-2, 5e-2)   # d_max tested for the LAVD vortices (1e-3 = Haller)
CD_IVD = D_MAX                   # d_max for the Eulerian (IVD) vortices
BOX = [6.0, 16.0, -40.0, -34.0]  # particle seeding box = figure extent at t0
DT = 0.125                       # RK4 step (days)
N_LEVELS = 100
N_PTS = 1000                     # initial points per material curve
SEG_MAX_DEG = 0.05               # advected curves are refined daily: segments > 0.05 deg get new points
MAX_PTS = 400_000                # per curve
SNAP_DAYS = (30, 60, 90)         # columns of the advected-boundaries figure (<= T_DAYS)
MAP_DAYS = (1, 5, 10, 20, 30)    # panels of the drifter maps
N_DRIFT_DAYS = 90                # how long the drifters are followed
TOE_CONTOUR = "max_speed_contour"   # TOEddies contour for the drifter inside test ("outermost_contour")
DRIFT_EXT = [6.0, 19.0, -41.5, -31.5]   # extent of the drifter maps
DEGRADE = False                  # True: 1/4 deg, 7-day maps (= --haller-data)
RECOMPUTE = False                # True: ignore the caches (= --recompute)

C_LAG, C_EUL, C_TOE = "#D55E00", "#009E73", "#0072B2"   # Okabe-Ito
C_AC, C_CYC, C_VIRT, C_LAVD = "#D55E00", "#0072B2", "#E69F00", "#009E73"
# eddies discussed, with their centre at t0 (LAVD centres on 1 Jul). On 17 Jul they are:
# dipole cyclone (12.85, -37.0), dipole anticyclone (11.0, -37.3), 9E cyclone (8.9, -38.4)
TARGETS = {"dipole anticyclone": dict(xy=(11.44, -37.75), pol="anticyclone", color=C_AC),
           "dipole cyclone": dict(xy=(13.53, -36.38), pol="cyclone", color=C_CYC),
           "9E cyclone": dict(xy=(8.85, -38.3), pol="cyclone", color="#009E73")}
DIPOLE = ("dipole anticyclone", "dipole cyclone")   # eddies compared with the drifters

# %%
# command line (ignored in Jupyter: parse_known_args skips the kernel's arguments)
ap = argparse.ArgumentParser()
ap.add_argument("--t0", default=T0)
ap.add_argument("--T", type=int, default=T_DAYS, help="integration time (days)")
ap.add_argument("--recompute", action="store_true")
ap.add_argument("--haller-data", action="store_true",
                help="degrade AVISO to Haller's data: 1/4 deg (2x2 block mean of ADT), one map every "
                     "7 days, geostrophic velocity from ADT (Haller eq. 10.8-10.9)")
args, _ = ap.parse_known_args()
T_DAYS = args.T
DEGRADE = DEGRADE or args.haller_data
RECOMPUTE = RECOMPUTE or args.recompute
SNAP_DAYS = tuple(d for d in SNAP_DAYS if d <= T_DAYS) or (T_DAYS,)
MAP_DAYS = tuple(d for d in MAP_DAYS if d <= N_DRIFT_DAYS)

t0 = pd.Timestamp(args.t0)
t1 = t0 + pd.Timedelta(days=T_DAYS)
T_LOAD = max(T_DAYS, N_DRIFT_DAYS)           # velocity needed for the drifters too
tag = f"{t0:%Y%m%d}_+{T_DAYS}d" + ("_q7d" if DEGRADE else "")
ftag = f"{t0:%Y%m%d}_{T_DAYS}d" + ("_q7d" if DEGRADE else "")
DATA_LABEL = "AVISO 1/4 deg, 7-day (degraded)" if DEGRADE else "AVISO 1/8 deg, daily"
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
            ax.text(xp + 0.08, yp + 0.08, str(b["id"]), fontsize=7, color=color, zorder=8)


ext0 = BOX
allx = np.concatenate([b["x1"] for b in families] + [np.array(BOX[:2])])
ally = np.concatenate([b["y1"] for b in families] + [np.array(BOX[2:])])
ok = np.isfinite(allx) & np.isfinite(ally)
ext1 = [max(np.floor(np.percentile(allx[ok], 0.5)) - 0.5, vel_box[0]),
        min(np.ceil(np.percentile(allx[ok], 99.5)) + 0.5, vel_box[1]),
        max(np.floor(np.percentile(ally[ok], 0.5)) - 0.5, vel_box[2]),
        min(np.ceil(np.percentile(ally[ok], 99.5)) + 0.5, vel_box[3])]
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
extd = {0: [BOX[0] + 2, BOX[1] - 1, BOX[2] + 0.5, BOX[3] - 1.5]}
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
    ax.set_title(f"{cd_label(cd)}: {len(bLAVD[cd])} Lagrangian vortices", fontsize=9)
fig.colorbar(pc, ax=axs, shrink=0.8, label=r"LAVD$_{t_0}^{t_0+T}$")
fig.suptitle(f"{DATA_LABEL}. LAVD, t0 = {t0:%d %b %Y}, T = {T_DAYS} d, l_min = {L_MIN_KM:.0f} km; "
             "sky blue: LAVD boundaries, dark blue: TOEddies max-speed contours", fontsize=10)
f = DIR_FIG / f"haller_dipole_dmax_sensitivity_{ftag}.png"
fig.savefig(f, bbox_inches="tight")
plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
print("saved", f)

# %% [markdown]
# ## Drifters launched on EVENT vs the dipole's LAVD material vortices and TOEddies
# * Real drifters: cleaned in-water fixes (drifters_clean.py), interpolated to t0 + k days.
# * Inside a LAVD material vortex on day k: the drifter position, advected back to t0 with
#   AVISO, falls inside the t0 LAVD boundary (exact for a material curve, however much it
#   has filamented).
# * Inside TOEddies: the dipole eddies are followed day by day in TOEddies (AVISO_BIG): the
#   centre of the same polarity closest to the previous day's (< 0.5 deg); a drifter is
#   inside if it lies in that eddy's TOE_CONTOUR of the day.
# * Virtual drifters: AVISO particles released at each real drifter's first in-water fix.

# %%
ND = N_DRIFT_DAYS
days = np.arange(ND + 1, dtype=float)
dtimes = t0 + pd.to_timedelta(days, unit="D")
grp, dep_ev = drifters_io.load_event(EVENT)
ids = sorted(grp["id"].unique())
print(f"{len(ids)} drifters launched {EVENT}; followed {ND} days from t0 = {t0:%d %b}")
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

# virtual drifters released at the real first fix
first = grp.sort_values("time").groupby("id").first()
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

for cd in CD_LIST:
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

    # table: % of active drifters inside each eddy, per day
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
            for b in bLAVD[cd]:
                if "snap" in b and k in b["snap"]:
                    x, y = b["snap"][k][:2]
                    ax.plot(*broken(x, y), color=C_LAVD, lw=2.0 if b.get("target") in DIPOLE else 1.0)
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

    fig, axs = plt.subplots(2, 3, figsize=(15, 10), dpi=150)
    for ax, k in zip(axs.flat, MAP_DAYS[:5]):
        draw_day(ax, k)
    ax = axs.flat[min(len(MAP_DAYS), 5)]
    ax.plot(VX, VY, color=C_VIRT, lw=0.6)
    ax.plot(RX, RY, color="k", lw=0.6)
    for b in bLAVD[cd]:
        ax.plot(b["x"], b["y"], color=C_LAVD, lw=1.5)
    ax.set_aspect(1 / np.cos(np.deg2rad(np.nanmean(RY))))
    ax.set_title(f"full tracks, {ND} days (LAVD boundaries at t0)", fontsize=9)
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
    fig.suptitle(f"LAVD (t0 {t0:%d %b}, {T_DAYS} d, {cd_label(cd)}) vs drifters launched {EVENT} "
                 f"and TOEddies ({DATA_LABEL})", y=0.98)
    f = DIR_FIG / f"haller_drifters_maps_{ftag}_{cdtag(cd)}.png"
    fig.savefig(f, bbox_inches="tight")
    plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
    print("saved", f)

    # -- time series ---------------------------------------------------------------------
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
    a1.set_title(f"LAVD {cd_label(cd)}, T = {T_DAYS} d (vertical line)", fontsize=9)
    med = np.nanmedian(SEP, 1)
    q1, q3 = np.nanpercentile(SEP, 25, 1), np.nanpercentile(SEP, 75, 1)
    a2.fill_between(days, q1, q3, color=C_VIRT, alpha=0.3, lw=0, label="interquartile range")
    a2.plot(days, med, color=C_VIRT, lw=2, label="median")
    a2.set(xlabel="days since t0 (top) / since launch (bottom)", ylabel="real - virtual separation (km)")
    if T_DAYS <= ND:
        a2.axvline(T_DAYS, color="k", lw=0.6)
    a2.legend(fontsize=7)
    fig.suptitle(f"Drifters launched {EVENT} ({len(ids)}) vs AVISO LAVD / TOEddies ({DATA_LABEL})", fontsize=10)
    f = DIR_FIG / f"haller_drifters_timeseries_{ftag}_{cdtag(cd)}.png"
    fig.savefig(f, bbox_inches="tight")
    plt.show() if "ipykernel" in __import__("sys").modules else plt.close(fig)
    print("saved", f)
