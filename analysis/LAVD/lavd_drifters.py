"""
Compare LAVD coherent vortices (AVISO) with the WHIRLS drifters and TOEddies.

1. Material boundaries: the LAVD vortex boundaries found at t0 are advected forward.
2. Inside test: a real drifter at day k is inside the material vortex if its
   position, advected BACK to t0, falls inside the t0 boundary (this needs no
   resolution of the filamenting boundary).
3. Virtual drifters: AVISO particles released at each real drifter's launch
   position and time; separation from the real drifter vs time.
4. TOEddies (AVISO_BIG, same AVISO grid): is each drifter inside a cyclone /
   anticyclone contour of that day? The TOEddies eddy "matching" a LAVD vortex
   is the one whose contour contains the advected LAVD centre.

Usage: python lavd_drifters.py [--lavd FILE] [--event 2026-07-01] [--ndays 90]
"""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import matplotlib.lines as mlines

import lavd
import drifters_io

BASE = Path("/Users/emmagurcan/Documents/France/ENS/Speich/WHIRLS")
DIR_SSH = BASE / "data/SSH/april_nov"
DIR_TOE = BASE / "data/TOEDDIES/AVISO_BIG"
DIR_OUT = BASE / "data/LAVD"
DIR_FIG = BASE / "figures/LAVD"

ap = argparse.ArgumentParser()
ap.add_argument("--lavd", default=str(DIR_OUT / "lavd_20260701_+30d_cd2.5.nc"))
ap.add_argument("--event", default="2026-07-01",
                help="deployment event from data/DRIFTERS/clean/events.csv")
ap.add_argument("--ndays", type=int, default=90, help="how long to follow drifters")
ap.add_argument("--vortex", type=int, default=0, help="LAVD vortex id to test drifters against")
args = ap.parse_args()

# Okabe-Ito (colour-blind safe)
C_CYC, C_AC, C_LAVD, C_REAL, C_VIRT = "#0072B2", "#D55E00", "#009E73", "k", "#E69F00"
KM_PER_DEG = 111.195


def haversine_km(lo1, la1, lo2, la2):
    lo1, la1, lo2, la2 = map(np.deg2rad, (lo1, la1, lo2, la2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def resample_closed(x, y, n=1500):
    """n points equally spaced in arc length along a closed curve."""
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    si = np.linspace(0, s[-1], n, endpoint=False)
    return np.interp(si, s, x), np.interp(si, s, y)


# ---------------------------------------------------------------------------
# LAVD result and velocity field
# ---------------------------------------------------------------------------
ds = xr.open_dataset(args.lavd)
bnd = json.loads(ds.attrs["vortices_json"])
t0 = pd.Timestamp(ds.attrs["t0"])
T_LAVD = int(ds.attrs["ndays"])
ND = args.ndays
days = np.arange(ND + 1, dtype=float)
times = t0 + pd.to_timedelta(days, unit="D")
vel_box = list(ds.attrs["vel_box"])
print(f"LAVD {Path(args.lavd).name}: {len(bnd)} vortices, t0 = {t0:%Y-%m-%d}; following {ND} d")

avi = lavd.load_aviso(DIR_SSH, t0, t0 + pd.Timedelta(days=ND + 1), vel_box)
field, _ = lavd.aviso_field(avi, t_ref=t0)

# 1. advected boundaries and centres
for b in bnd:
    xb, yb = resample_closed(np.array(b["x"]), np.array(b["y"]))
    _, b["BX"], b["BY"], _ = lavd.advect(field, np.r_[xb, b["xp"]], np.r_[yb, b["yp"]],
                                         0.0, float(ND), t_out=days, verbose=False)
    b["poly0"] = MplPath(np.column_stack([b["x"], b["y"]]))

# ---------------------------------------------------------------------------
# Drifters
# ---------------------------------------------------------------------------
grp, dep_ev = drifters_io.load_event(args.event)   # cleaned in-water fixes (drifters_clean.py)
ids = sorted(grp["id"].unique())
print(f"{len(ids)} drifters launched {args.event}: {ids[0]} .. {ids[-1]}")
pos = drifters_io.positions_at(grp, times)
RX = np.array([pos[i][0] for i in ids]).T          # (Nt, Nd)
RY = np.array([pos[i][1] for i in ids]).T

# 2. inside the material LAVD vortices: back-advect real positions to t0
inside_lavd = np.zeros((len(bnd),) + RX.shape, bool)   # (Nv, Nt, Nd)
for k, d in enumerate(days):
    ok = np.isfinite(RX[k])
    if not ok.any():
        continue
    if d == 0:
        bx, by = RX[k, ok], RY[k, ok]
    else:
        _, BXk, BYk, _ = lavd.advect(field, RX[k, ok], RY[k, ok], d, 0.0, t_out=[0.0], verbose=False)
        bx, by = BXk[0], BYk[0]
    for iv, b in enumerate(bnd):
        inside_lavd[iv, k, ok] = b["poly0"].contains_points(np.column_stack([bx, by]))

# 3. virtual drifters released at the real launch position/time
first = grp.sort_values("time").groupby("id").first()
VX = np.full((len(days), len(ids)), np.nan)
VY = np.full_like(VX, np.nan)
SEP = np.full_like(VX, np.nan)
virt_inside0 = np.zeros((len(bnd), len(ids)), bool)
for j, did in enumerate(ids):
    r = first.loc[did]
    toff = (r["time"] - t0) / pd.Timedelta(days=1)
    tl = toff + days                                        # every day after launch
    _, X, Y, _ = lavd.advect(field, [r["lon"]], [r["lat"]], toff, toff + ND, t_out=tl, verbose=False)
    VX[:, j], VY[:, j] = X[:, 0], Y[:, 0]
    real = drifters_io.positions_at(grp[grp["id"] == did], r["time"] + pd.to_timedelta(days, unit="D"))[did]
    SEP[:, j] = haversine_km(X[:, 0], Y[:, 0], real[0], real[1])
    _, X0, Y0, _ = lavd.advect(field, [r["lon"]], [r["lat"]], toff, 0.0, t_out=[0.0], verbose=False)
    for iv, b in enumerate(bnd):
        virt_inside0[iv, j] = b["poly0"].contains_point((X0[0, 0], Y0[0, 0]))

# ---------------------------------------------------------------------------
# TOEddies (AVISO_BIG shapefiles; date = days since 1950-01-01)
# ---------------------------------------------------------------------------
EPOCH = pd.Timestamp("1950-01-01")
box = [vel_box[0], vel_box[1], vel_box[2], vel_box[3]]
dmin, dmax = (times[0] - EPOCH).days, (times[-1] - EPOCH).days


def read_toe(kind, contour):
    parts = []
    for s in sorted(DIR_TOE.glob("Slice_*")):
        g = gpd.read_file(s / kind / f"{contour}.shp")
        g = g[(g["date"] >= dmin) & (g["date"] <= dmax) & g.geometry.notna()]
        parts.append(g.cx[box[0]:box[1], box[2]:box[3]])
    g = pd.concat(parts, ignore_index=True)
    if contour == "max_speed_contour":
        g = g[g["r_eq_area"] > 0]                      # -100 = no max-speed contour
    return g.drop_duplicates(["date", "eddy_index"])


toe = {(k, c): read_toe(k, c) for k in ("Cyclones", "Anticyclones")
       for c in ("outermost_contour", "max_speed_contour")}


def toe_paths(kind, contour, k):
    g = toe[(kind, contour)]
    g = g[g["date"] == dmin + k]
    out = []
    for _, r in g.iterrows():
        geom = r.geometry
        xy = np.asarray(geom.exterior.coords if geom.geom_type == "Polygon" else geom.coords)[:, :2]
        out.append((int(r["eddy_index"]), MplPath(xy), xy))
    return out


# per day: is each drifter inside any cyclone contour / the TOEddies eddy matching the LAVD vortex?
inside_toe = {c: np.zeros(RX.shape, bool) for c in ("outermost_contour", "max_speed_contour")}
inside_match = {c: np.zeros(RX.shape, bool) for c in inside_toe}
match_idx = {c: np.full(len(days), -1) for c in inside_toe}
bv = bnd[args.vortex]
# LAVD is sign-blind: take the polarity from the vorticity at the centre
zc = field(("zeta",), np.array([bv["xp"]]), np.array([bv["yp"]]), 0.0)[0][0]
kind_v = "Cyclones" if zc * bv["yp"] > 0 else "Anticyclones"   # cyclones: zeta has the sign of f (< 0 in the south)
for k in range(len(days)):
    ok = np.isfinite(RX[k])
    pts = np.column_stack([RX[k], RY[k]])
    cx, cy = bv["BX"][k, -1], bv["BY"][k, -1]
    for c in inside_toe:
        for idx, p, _ in toe_paths(kind_v, c, k):
            inside_toe[c][k, ok] |= p.contains_points(pts[ok])
            if match_idx[c][k] < 0 and p.contains_point((cx, cy)):
                match_idx[c][k] = idx
                inside_match[c][k, ok] = p.contains_points(pts[ok])

# ---------------------------------------------------------------------------
# Summary and save
# ---------------------------------------------------------------------------
nvalid = np.isfinite(RX).sum(1)
frac = lambda m: np.where(nvalid > 0, m.sum(1) / np.maximum(nvalid, 1), np.nan)
print(f"\nLAVD vortex {args.vortex} ({kind_v[:-1].lower()}, centre {bv['xp']:.2f}E {bv['yp']:.2f}N):")
print(f"  virtual drifters launched inside: {virt_inside0[args.vortex].sum()}/{len(ids)}")
for k in [0, 5, 10, 20, 30, 45, 60, 90]:
    if k <= ND:
        print(f"  day {k:2d}: {nvalid[k]:2d} drifters | inside LAVD material vortex {inside_lavd[args.vortex, k].sum():2d}"
              f" | inside matched TOEddies outer {inside_match['outermost_contour'][k].sum():2d}"
              f", max-speed {inside_match['max_speed_contour'][k].sum():2d}"
              f" | median real-virtual separation {np.nanmedian(SEP[k]):6.1f} km")

out = xr.Dataset(
    {"real_lon": (("time", "id"), RX), "real_lat": (("time", "id"), RY),
     "virt_lon": (("time", "id"), VX), "virt_lat": (("time", "id"), VY),
     "separation_km": (("time", "id"), SEP,
                       {"long_name": "real - virtual separation, at launch time + N days"}),
     "inside_lavd": (("vortex", "time", "id"), inside_lavd),
     "virt_inside_lavd": (("vortex", "id"), virt_inside0),
     "inside_toe_outer": (("time", "id"), inside_toe["outermost_contour"]),
     "inside_toe_maxspeed": (("time", "id"), inside_toe["max_speed_contour"]),
     "inside_match_outer": (("time", "id"), inside_match["outermost_contour"]),
     "inside_match_maxspeed": (("time", "id"), inside_match["max_speed_contour"]),
     "match_eddy_index_outer": (("time",), match_idx["outermost_contour"])},
    coords={"time": times, "id": ids, "vortex": np.arange(len(bnd)), "day": ("time", days)},
    attrs={"lavd_file": str(args.lavd), "event": args.event, "test_vortex": args.vortex,
           "toeddies": str(DIR_TOE)})
tag = f"{args.event.replace('-', '')}_{Path(args.lavd).stem.replace('lavd_', '')}"
out.to_netcdf(DIR_OUT / f"drifters_vs_lavd_{tag}.nc")
print("saved", DIR_OUT / f"drifters_vs_lavd_{tag}.nc")

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
DIR_FIG.mkdir(parents=True, exist_ok=True)
sb = ds.attrs["seed_box"]
xlim = [sb[0] - 2, sb[1] + 2]                     # zoom on the LAVD seeding box
ylim = [sb[2] - 2, sb[3] + 2]
aspect = 1 / np.cos(np.deg2rad(np.mean(ylim)))


def draw_day(ax, k, tail=5):
    for kind, col in (("Cyclones", C_CYC), ("Anticyclones", C_AC)):
        for c, ls in (("outermost_contour", "--"), ("max_speed_contour", "-")):
            for _, _, xy in toe_paths(kind, c, k):
                ax.plot(xy[:, 0], xy[:, 1], ls, color=col, lw=0.8)
    for iv, b in enumerate(bnd):
        if k > T_LAVD:            # past the LAVD window the boundary is no longer coherent
            break
        lw = 2.2 if iv == args.vortex else 1.4
        ax.plot(np.r_[b["BX"][k, :-1], b["BX"][k, 0]], np.r_[b["BY"][k, :-1], b["BY"][k, 0]],
                color=C_LAVD, lw=lw)
    k0 = max(0, k - tail)
    ax.plot(VX[k0:k + 1], VY[k0:k + 1], color=C_VIRT, lw=0.6)
    ax.plot(VX[k], VY[k], "o", mfc="none", mec=C_VIRT, ms=3.5)
    ax.plot(RX[k0:k + 1], RY[k0:k + 1], color=C_REAL, lw=0.6)
    ins = inside_lavd[args.vortex, k]
    ax.plot(RX[k][~ins], RY[k][~ins], "o", mfc=C_REAL, mec="w", mew=0.3, ms=3.5)
    ax.plot(RX[k][ins], RY[k][ins], "o", mfc=C_LAVD, mec="k", mew=0.4, ms=4.5)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect(aspect)
    ax.set_title(f"{times[k]:%d %b %Y} (day {k})" + ("" if k <= T_LAVD else ", past LAVD window"),
                 fontsize=9)


snap = [k for k in (1, 5, 10, 20, T_LAVD) if k <= ND]
fig, axs = plt.subplots(2, 3, figsize=(15, 10), dpi=150)
for ax, k in zip(axs.flat, snap):
    draw_day(ax, k)
# last panel: whole tracks
ax = axs.flat[len(snap)]
ax.plot(VX, VY, color=C_VIRT, lw=0.6)
ax.plot(RX, RY, color=C_REAL, lw=0.6)
ax.plot(VX[0], VY[0], "o", mfc="none", mec=C_VIRT, ms=3)
for b in bnd:
    ax.plot(b["x"], b["y"], color=C_LAVD, lw=1.5)
ax.set_aspect(1 / np.cos(np.deg2rad(np.nanmean(RY))))
ax.set_title(f"full tracks, {ND} days (LAVD boundaries at t0)", fontsize=9)
for ax in axs.flat[len(snap) + 1:]:
    ax.axis("off")
handles = [mlines.Line2D([], [], color=C_LAVD, lw=2, label=f"LAVD material boundary (t0 + advected)"),
           mlines.Line2D([], [], color=C_CYC, label="TOEddies cyclone, max-speed (solid) / outer (dashed)"),
           mlines.Line2D([], [], color=C_AC, label="TOEddies anticyclone"),
           mlines.Line2D([], [], color=C_REAL, marker="o", lw=0.6, ms=4, label="real drifter (5-day tail)"),
           mlines.Line2D([], [], color=C_LAVD, marker="o", mec="k", lw=0, ms=5,
                         label=f"real drifter inside LAVD vortex {args.vortex}"),
           mlines.Line2D([], [], color=C_VIRT, marker="o", mfc="none", lw=0.6, ms=4, label="virtual AVISO drifter")]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.suptitle(f"LAVD (t0 {t0:%d %b}, {T_LAVD} d) vs drifters launched {args.event} and TOEddies", y=0.98)
fig.savefig(DIR_FIG / f"drifters_vs_lavd_maps_{tag}.png", bbox_inches="tight")

fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7), dpi=150, sharex=True)
a1.plot(days, 100 * frac(inside_lavd[args.vortex]), color=C_LAVD, lw=2, label=f"inside LAVD material vortex {args.vortex}")
a1.plot(days, 100 * frac(inside_match["max_speed_contour"]), color=C_CYC, lw=1.5,
        label="inside matched TOEddies max-speed contour")
a1.plot(days, 100 * frac(inside_match["outermost_contour"]), "--", color=C_CYC, lw=1.5,
        label="inside matched TOEddies outer contour")
a1.plot(days, 100 * frac(inside_toe["outermost_contour"]), ":", color="grey", lw=1.2,
        label=f"inside any TOEddies {kind_v[:-1].lower()} (outer)")
a1.axvline(T_LAVD, color="k", lw=0.6)
a1.set(ylabel="% of active drifters", ylim=(-3, 103))
a1.legend(fontsize=7)
med = np.nanmedian(SEP, 1)
q1, q3 = np.nanpercentile(SEP, 25, 1), np.nanpercentile(SEP, 75, 1)
a2.fill_between(days, q1, q3, color=C_VIRT, alpha=0.3, lw=0, label="interquartile range")
a2.plot(days, med, color=C_VIRT, lw=2, label="median")
a2.set(xlabel="days since launch", ylabel="real - virtual separation (km)")
a2.axvline(T_LAVD, color="k", lw=0.6)
a2.legend(fontsize=7)
fig.suptitle(f"Drifters launched {args.event} ({len(ids)}) vs AVISO LAVD / TOEddies", fontsize=10)
fig.savefig(DIR_FIG / f"drifters_vs_lavd_timeseries_{tag}.png", bbox_inches="tight")
print("saved figures in", DIR_FIG)
