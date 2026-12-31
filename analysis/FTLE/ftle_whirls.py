"""FTLE and LCS ridges for the WHIRLS eddies, built on Philomene Schmode's lamta code
(analysis/philomene/Codes: lamta/Diagnostics.py, CREATE_FILE/create_ftle_file.py,
PLOT/LCS_variational_theory.py). The lamta copy in analysis/FTLE/lamta carries the fixes
marked "WHIRLS FIX"; lcs_variational.py is a corrected rewrite of her LCS script.

Same set-up as her create_ftle_file.py (CMEMS 1/8 deg daily ugos/vgos, particles every 0.04 deg,
lamta RK4 with 15 steps per day, spherical coordinates), applied to the LAVD start dates:
    t0 = 1 Jul 2026  dipole anticyclone, dipole cyclone      (haller_dipole, T = 30 d)
    t0 = 10 Jul 2026 MVP transect 14 cyclone                 (haller_t14,    T = 30 d)
For each t0, forward (repelling LCS at t0) and backward (attracting LCS at t0) FTLE over
T = 10 d (Philomene's choice) and 30 d (the LAVD window), all from one 30-day run each way.

    python ftle_whirls.py                 # both t0, compute (cached in data/FTLE) + figures
    python ftle_whirls.py --t0 2026-07-10 # one date
    python ftle_whirls.py --recompute
    python ftle_whirls.py --ridge-frac 0.5        # other threshold (default 0.6)
    python ftle_whirls.py --ridges variational    # variational LCS instead of the threshold

LCS ridges (--ridges)
    threshold (default)  FTLE > RIDGE_FRAC * max(FTLE), as in Philomene's create_ftle_file.py
                         (she uses 0.5; 0.6 here, as 0.5 marks almost half the box at T = 30 d); the
                         max is over the whole box, separately for each t0, direction and T. Gives
                         areas of high FTLE, not lines.
    variational          Haller 2011 / Farazmand & Haller 2012 curves (lcs_variational.py).

Outputs
    data/FTLE/ftle_<t0>_<fwd|bwd>_T<d>d.nc     FTLE (fixed), FTLE (lamta original), lambda1/2,
                                               xi1/xi2, final positions
    data/FTLE/ridges<frac>_<t0>_<fwd|bwd>_T<d>d.nc   FTLE where above the threshold, NaN elsewhere
    data/FTLE/lcs_<t0>_<fwd|bwd>_T<d>d.pkl     variational LCS curves (--ridges variational)
    figures/FTLE/ftle_<t0>/...                 maps (domain and per eddy) + comparison with LAVD;
                                               threshold maps end in _ridges<frac>.png
"""
from pathlib import Path
import argparse
import datetime as dt
import os
import pickle
import sys

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.path import Path as MplPath
import cmocean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lamta.Diagnostics import ParticleSet, Lagrangian      # noqa: E402  (WHIRLS copy, fixed)
from lamta.Load_nc import loadCMEMSuv_whirls              # noqa: E402
import lcs_variational                                    # noqa: E402

BASE = Path(os.environ.get("WHIRLS_BASE", "/Users/emmagurcan/Documents/France/ENS/Speich/WHIRLS"))
DIR_SSH = BASE / "data/SSH/april_nov"
DIR_TOE = BASE / "data/TOEDDIES/TOEDDIES_better_ADT"
DIR_LAVD = BASE / "data/LAVD"
DIR_OUT = BASE / "data/FTLE"
FIG_ROOT = BASE / "figures/FTLE"

# ---------------- Philomene's settings (create_ftle_file.py) ----------------
DELTA0 = 0.04                 # particle spacing (deg)
NSTEP = 15                    # RK4 steps per day
# ---------------- this study ----------------
T_RUN = 30                    # days integrated each way (the LAVD window)
T_SAVE = (10, 30)             # FTLE horizons saved: 10 d (Philomene), 30 d (LAVD)
BOX = [6.0, 18.0, -43.5, -34.0]          # particle box: both LAVD boxes (dipole + T14)
VEL_BOX = [-5.0, 40.0, -49.9, -25.0]     # velocity loaded (particles must not leave it)
CASES = {   # t0: eddies, with the LAVD daily-boundary cache (haller_dipole / haller_t14) and d_max
    "2026-07-01": dict(lavd="haller_dipole_20260701_+30d_dipole_daily_cd2.5.pkl", cd="2.5 %",
                       eddies={"dipole anticyclone": dict(pol="anticyclone", xy=(11.44, -37.75)),
                               "dipole cyclone": dict(pol="cyclone", xy=(13.53, -36.38))}),
    "2026-07-10": dict(lavd="haller_dipole_20260710_+30d_dipole_daily_cd1.pkl", cd="1 %",
                       eddies={"T14 cyclone": dict(pol="cyclone", xy=(14.45, -39.95))}),
}
ZOOM = 2.2                    # half-width (deg lat) of the per-eddy maps
RIDGE_FRAC = 0.6              # threshold ridges: FTLE > RIDGE_FRAC * max(FTLE) (Philomene: 0.5)
LCS_KW = dict(step_km=2.0, l_min_km=100.0, lf_km=5.0, seed_radius=2, sep_km=10.0, overlap=0.5)

ap = argparse.ArgumentParser()
ap.add_argument("--t0", nargs="*", default=list(CASES))
ap.add_argument("--recompute", action="store_true")
ap.add_argument("--ridges", choices=("threshold", "variational"), default="threshold")
ap.add_argument("--ridge-frac", type=float, default=RIDGE_FRAC)
args, _ = ap.parse_known_args()
THRESH = args.ridges == "threshold"
SUFFIX = f"_ridges{args.ridge_frac:g}" if THRESH else ""     # added to the map file names
DIR_OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------------------------
def run_flowmap(t0, mode):
    """lamta particle run over T_RUN days from t0 (mode 'forward' or 'backward'); returns the
    particle grid and the positions at each day of T_SAVE."""
    sgn = 1 if mode == "forward" else -1
    days = sorted(t0 + dt.timedelta(days=sgn * k) for k in range(T_RUN + 1))
    print(f"  loading {days[0]} -> {days[-1]} ({mode})")
    field = loadCMEMSuv_whirls(days, DIR_SSH, box=VEL_BOX, unit="deg/d")
    pset = ParticleSet.from_grid(T_RUN, BOX[:2], BOX[2:], DELTA0, f"{t0:%Y-%m-%d}",
                                 fieldset=field, mode=mode, PeriodicBC=False)
    trj = pset.rk4flat(Lagrangian.interpf, NSTEP, coordinates="spherical")
    X, Y = np.asarray(trj["trjx"]), np.asarray(trj["trjy"])
    # particles starting on land (NaN velocity at t0): no FTLE
    from scipy.interpolate import RegularGridInterpolator
    k0 = int(np.argmin(np.abs(field["dates"] - t0.toordinal())))
    land = np.isnan(RegularGridInterpolator((field["lon"], field["lat"]), field["u"][k0],
                                            bounds_error=False)(np.column_stack([X[0], Y[0]])))
    out = {}
    for d in T_SAVE:
        k = d * NSTEP
        left = np.isnan(X[:k + 1]).any(0) | np.isnan(Y[:k + 1]).any(0)
        out[d] = dict(lonf=X[k], latf=Y[k], left=left, land=land)
    return pset, trj["lons"], trj["lats"], out


def compute(t0, mode, d, pset, lons, lats, fm):
    sub = {"lons": lons, "lats": lats, "lonf": fm["lonf"], "latf": fm["latf"]}
    dom = ParticleSet(loni=BOX[:2], lati=BOX[2:])
    dom.PeriodicBC = False
    cg = dom.FTLE(sub, numdays=d)                                           # fixed
    old = dom.FTLE_lamta_original(dict(sub, lonf=[fm["lonf"]], latf=[fm["latf"]]),
                                  numdays=d, dayv=f"{t0:%Y-%m-%d}")["ftle"]  # Philomene / lamta
    mask = (fm["left"] | fm["land"]).reshape(len(lats), len(lons))
    for k in ("ftle", "lambda1", "lambda2"):
        cg[k] = np.where(mask, np.nan, cg[k])
    old = np.where(mask, np.nan, old)
    ds = xr.Dataset(
        {"ftle": (("lat", "lon"), cg["ftle"], {"units": "1/day", "long_name":
                  "FTLE = ln(lambda2)/(2T), Cauchy-Green on the sphere (fixed)"}),
         "ftle_lamta_original": (("lat", "lon"), old, {"units": "1/day", "long_name":
                                 "FTLE from the original lamta formula"}),
         "lambda1": (("lat", "lon"), cg["lambda1"]), "lambda2": (("lat", "lon"), cg["lambda2"]),
         "xi1_e": (("lat", "lon"), cg["xi1"][..., 0]), "xi1_n": (("lat", "lon"), cg["xi1"][..., 1]),
         "xi2_e": (("lat", "lon"), cg["xi2"][..., 0]), "xi2_n": (("lat", "lon"), cg["xi2"][..., 1]),
         "lonf": (("lat", "lon"), fm["lonf"].reshape(mask.shape)),
         "latf": (("lat", "lon"), fm["latf"].reshape(mask.shape)),
         "masked": (("lat", "lon"), mask.astype("i1"))},
        coords={"lat": lats, "lon": lons},
        attrs=dict(t0=f"{t0:%Y-%m-%d}", mode=mode, T_days=d, delta0_deg=DELTA0, rk4_steps_per_day=NSTEP,
                   data="CMEMS NRT 1/8 deg daily ugos/vgos", code="analysis/FTLE/ftle_whirls.py"))
    return ds


def threshold_ridges(ds, frac):
    """Philomene's ridges: FTLE where FTLE > frac * max(FTLE) over the box, NaN elsewhere."""
    cut = frac * float(ds.ftle.max())
    r = ds.ftle.where(ds.ftle > cut).rename("ftle_ridges")
    r.attrs = dict(units="1/day", long_name=f"FTLE > {frac:g} max(FTLE)", threshold=cut,
                   area_fraction=float(r.notnull().sum() / ds.ftle.notnull().sum()))
    return r


def lavd_boundaries(case):
    f = DIR_LAVD / case["lavd"]
    if not f.exists():
        print(f"  (no LAVD cache {f.name}: run haller_dipole / haller_t14 first)")
        return {}
    with open(f, "rb") as fh:
        c = pickle.load(fh)["curves"]
    return {n: c[n][0] for n in case["eddies"] if n in c and 0 in c[n]}


def toe_contours(t0, case):
    """TOEddies (better ADT) max-speed contour of each target eddy at t0 (closest centroid)."""
    out = {}
    for n, e in case["eddies"].items():
        kind = "cyclones" if e["pol"] == "cyclone" else "anticyclones"
        f = DIR_TOE / f"{t0:%Y%m%d}_{kind}_maxspeed.geojson"
        if not f.exists():
            continue
        best, dmin = None, 0.8
        for geom in gpd.read_file(f).geometry:
            if geom is None or geom.is_empty:
                continue
            for p in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
                xy = np.asarray(p.exterior.coords)
                d = np.hypot((xy[:, 0].mean() - e["xy"][0]) * np.cos(np.deg2rad(e["xy"][1])),
                             xy[:, 1].mean() - e["xy"][1])
                if d < dmin:
                    best, dmin = xy, d
        if best is not None:
            out[n] = best
    return out


def ring_stats(ds, xy):
    """Mean FTLE inside the boundary, on it (+-1 grid cell) and in a 0.3-deg ring outside."""
    LON, LAT = np.meshgrid(ds.lon.values, ds.lat.values)
    pts = np.column_stack([LON.ravel(), LAT.ravel()])
    path = MplPath(np.column_stack(xy))
    inside = path.contains_points(pts).reshape(LON.shape)
    from scipy.ndimage import binary_dilation, binary_erosion
    edge = binary_dilation(inside, iterations=1) & ~binary_erosion(inside, iterations=1)
    ring = binary_dilation(inside, iterations=int(0.3 / DELTA0)) & ~binary_dilation(inside, iterations=1)
    F = ds.ftle.values
    return dict(inside=np.nanmean(F[inside]), boundary=np.nanmean(F[edge]), ring_out=np.nanmean(F[ring]),
                p90_domain=np.nanpercentile(F, 90))


# ---------------------------------------------------------------------------------------------
results = {}
for t0s in args.t0:
    t0 = dt.date.fromisoformat(t0s)
    case = CASES[t0s]
    print(f"t0 = {t0}")
    for mode, tag in (("forward", "fwd"), ("backward", "bwd")):
        files = {d: DIR_OUT / f"ftle_{t0:%Y%m%d}_{tag}_T{d}d.nc" for d in T_SAVE}
        if args.recompute or not all(f.exists() for f in files.values()):
            pset, lons, lats, fms = run_flowmap(t0, mode)
            for d in T_SAVE:
                compute(t0, mode, d, pset, lons, lats, fms[d]).to_netcdf(files[d])
                print("  saved", files[d])
        for d in T_SAVE:
            ds = xr.open_dataset(files[d]).load()
            if THRESH:
                rid = threshold_ridges(ds, args.ridge_frac)
                rid.to_netcdf(DIR_OUT / f"ridges{args.ridge_frac:g}_{t0:%Y%m%d}_{tag}_T{d}d.nc")
                print(f"  {tag} T = {d:2d} d: FTLE > {rid.threshold:.3f} 1/day "
                      f"({args.ridge_frac:g} max) on {100 * rid.area_fraction:.0f} % of the box")
                results[(t0s, tag, d)] = (ds, rid)
                continue
            f_lcs = DIR_OUT / f"lcs_{t0:%Y%m%d}_{tag}_T{d}d.pkl"
            if f_lcs.exists() and not args.recompute:
                with open(f_lcs, "rb") as fh:
                    lcs, info = pickle.load(fh)
            else:
                cg = dict(lons=ds.lon.values, lats=ds.lat.values, ftle=ds.ftle.values,
                          lambda1=ds.lambda1.values, lambda2=ds.lambda2.values,
                          xi1=np.stack([ds.xi1_e.values, ds.xi1_n.values], -1),
                          xi2=np.stack([ds.xi2_e.values, ds.xi2_n.values], -1))
                lcs, info = lcs_variational.shrinklines(cg, box=BOX, **LCS_KW)
                with open(f_lcs, "wb") as fh:
                    pickle.dump((lcs, info), fh)
            print(f"  {tag} T = {d:2d} d: {len(lcs)} LCS kept of {info['n_candidates']} candidates "
                  f"({info['n_seeds']} seeds); A holds on {100 * info['frac_A']:.0f} %, A and B on "
                  f"{100 * info['frac_AB']:.0f} % of the grid")
            results[(t0s, tag, d)] = (ds, lcs)

# ---------------------------------------------------------------------------------------------
# Figures
C_LAVD, C_TOE = "#39FF14", "k"
C_REP, C_ATT = "#FFFFFF", "#00B4FF"   # LCS: white (repelling), sky blue (attracting)
rows = []


def draw_ftle(ax, ds, lcs, ext, col, lw):
    """FTLE map with the ridges. Threshold: FTLE in grey, in colour above the threshold.
    Variational: FTLE in colour with the LCS curves."""
    box = dict(lon=slice(ext[0], ext[1]), lat=slice(ext[2], ext[3]))
    sub = ds.ftle.sel(**box)
    kw = dict(vmin=0, vmax=np.nanpercentile(sub, 99.5), shading="auto", rasterized=True)
    if THRESH:
        ax.pcolormesh(sub.lon, sub.lat, sub, cmap="Greys", **dict(kw, vmax=2.5 * kw["vmax"]))
        return ax.pcolormesh(sub.lon, sub.lat, lcs.sel(**box), cmap=cmocean.cm.thermal, **kw)
    pc = ax.pcolormesh(sub.lon, sub.lat, sub, cmap=cmocean.cm.thermal, **kw)
    for c in lcs:
        ax.plot(c["lon"], c["lat"], color=col, lw=lw, zorder=5)
    return pc


def ridge_label(lcs):
    if THRESH:
        return f"ridges: FTLE > {args.ridge_frac:g} * max"
    return f"{len(lcs)} variational LCS"


for t0s in args.t0:
    t0 = dt.date.fromisoformat(t0s)
    case = CASES[t0s]
    dir_fig = FIG_ROOT / f"ftle_{t0:%Y%m%d}"
    dir_fig.mkdir(parents=True, exist_ok=True)
    lav = lavd_boundaries(case)
    toe = toe_contours(t0, case)

    def overlay(ax, lw=1.6):
        for n, xy in lav.items():
            if THRESH:      # black edge: green is hard to see on the light background
                ax.plot(*xy, color="k", lw=lw + 1.4, zorder=6)
            ax.plot(*xy, color=C_LAVD, lw=lw, zorder=6)
        for n, xy in toe.items():
            ax.plot(xy[:, 0], xy[:, 1], "--", color=C_TOE, lw=lw * 0.7, zorder=6)

    def setup(ax, ext):
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
        ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(ext[2:]))))
        ax.set_facecolor("0.8")

    legend = [mlines.Line2D([], [], color=C_LAVD, lw=1.8, label=f"LAVD boundary at t0 (d_max {case['cd']})"),
              mlines.Line2D([], [], color=C_TOE, ls="--", lw=1.2, label="TOEddies max-speed contour at t0")]
    if not THRESH:
        legend += [
            mlines.Line2D([], [], color=C_REP, lw=1.0, label="repelling LCS (forward)"),
            mlines.Line2D([], [], color=C_ATT, lw=1.0, label="attracting LCS (backward)")]

    # (1) domain: forward / backward FTLE, T = 10 and 30 d, with the LCS
    fig, axs = plt.subplots(2, 2, figsize=(13, 10.5), dpi=130)
    for i, d in enumerate(T_SAVE):
        for j, (tag, col, lab) in enumerate((("fwd", C_REP, "forward"),
                                             ("bwd", C_ATT, "backward"))):
            ds, lcs = results[(t0s, tag, d)]
            ax = axs[i, j]
            pc = draw_ftle(ax, ds, lcs, BOX, col, 0.6)
            overlay(ax, 1.2)
            setup(ax, BOX)
            fig.colorbar(pc, ax=ax, shrink=0.8, label="FTLE (1/day)")
            ax.set_title(f"{lab} FTLE, T = {d} d, t0 = {t0:%d %b %Y}\n{ridge_label(lcs)}", fontsize=9)
    axs[0, 0].legend(handles=legend, loc="lower left", fontsize=7, framealpha=0.85)
    fig.tight_layout()
    f = dir_fig / f"ftle_domain_{t0:%Y%m%d}{SUFFIX}.png"
    fig.savefig(f, bbox_inches="tight"); plt.close(fig); print("saved", f)

    # (2) one figure per eddy: zoom, same 4 panels
    for n, e in case["eddies"].items():
        cx, cy = e["xy"]
        ext = [cx - ZOOM / np.cos(np.deg2rad(cy)), cx + ZOOM / np.cos(np.deg2rad(cy)), cy - ZOOM, cy + ZOOM]
        fig, axs = plt.subplots(2, 2, figsize=(11, 10.5), dpi=130)
        for i, d in enumerate(T_SAVE):
            for j, (tag, col, lab) in enumerate((("fwd", C_REP, "forward"),
                                                 ("bwd", C_ATT, "backward"))):
                ds, lcs = results[(t0s, tag, d)]
                ax = axs[i, j]
                pc = draw_ftle(ax, ds, lcs, ext, col, 0.9)
                overlay(ax, 2.0)
                setup(ax, ext)
                fig.colorbar(pc, ax=ax, shrink=0.8, label="FTLE (1/day)")
                ax.set_title(f"{lab} FTLE, T = {d} d, t0 = {t0:%d %b %Y}\n{ridge_label(lcs)}", fontsize=9)
                if n in lav:
                    st = ring_stats(ds, lav[n])
                    rows.append(dict(eddy=n, t0=t0s, mode=tag, T_days=d, **{k: round(v, 4) for k, v in st.items()}))
        axs[0, 0].legend(handles=legend, loc="lower left", fontsize=7, framealpha=0.85)
        fig.suptitle(n, fontsize=11)
        fig.tight_layout()
        f = dir_fig / f"ftle_{n.replace(' ', '_')}_{t0:%Y%m%d}{SUFFIX}.png"
        fig.savefig(f, bbox_inches="tight"); plt.close(fig); print("saved", f)

    # (3) original lamta FTLE vs fixed FTLE (backward, T = 10 d: Philomene's set-up)
    ds, _ = results[(t0s, "bwd", 10)]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5), dpi=130)
    vmax = np.nanpercentile(ds.ftle, 99.5)
    for ax, var, ttl in ((axs[0], "ftle_lamta_original", "original lamta formula"),
                         (axs[1], "ftle", "fixed (Cauchy-Green on the sphere)")):
        pc = ax.pcolormesh(ds.lon, ds.lat, ds[var], cmap=cmocean.cm.thermal, vmin=0, vmax=vmax,
                           shading="auto", rasterized=True)
        overlay(ax, 1.0); setup(ax, BOX)
        fig.colorbar(pc, ax=ax, shrink=0.8, label="FTLE (1/day)")
        ax.set_title(f"backward FTLE, T = 10 d, {ttl}", fontsize=9)
    diff = ds.ftle_lamta_original - ds.ftle
    lim = np.nanpercentile(np.abs(diff), 99)
    pc = axs[2].pcolormesh(ds.lon, ds.lat, diff, cmap=cmocean.cm.balance, vmin=-lim, vmax=lim,
                           shading="auto", rasterized=True)
    setup(axs[2], BOX)
    fig.colorbar(pc, ax=axs[2], shrink=0.8, label="original - fixed (1/day)")
    axs[2].set_title(f"difference (median {np.nanmedian(diff):+.3f} 1/day)", fontsize=9)
    fig.tight_layout()
    f = dir_fig / f"ftle_original_vs_fixed_{t0:%Y%m%d}.png"
    fig.savefig(f, bbox_inches="tight"); plt.close(fig); print("saved", f)

if rows:
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    f = FIG_ROOT / "ftle_vs_lavd_boundaries.csv"
    tab.to_csv(f, index=False)
    print("saved", f)
