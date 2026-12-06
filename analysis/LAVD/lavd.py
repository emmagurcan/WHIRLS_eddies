"""
Lagrangian-Averaged Vorticity Deviation (LAVD), Python translation.

Translated from the 2D MATLAB code of A. Hadjighasem (ETH Zurich):
    analysis/LAVD/Lagrangian-Averaged-Vorticity-Deviation-LAVD/2D/src/
Reference: Haller, Hadjighasem, Farazmand & Huhn (2016), "Defining coherent
vortices objectively from the vorticity", J. Fluid Mech. 795, 136-173.

    LAVD_t0^t1(x0) = int_t0^t1 | w(x(s; x0), s) - <w>(s) | ds

w is the relative vorticity along the trajectory and <w>(s) is its spatial mean
over the advected particle set. Coherent Lagrangian vortex boundaries are the
outermost closed, (nearly) convex LAVD contours around a single LAVD maximum.

MATLAB -> Python correspondence
    Integrator.m + ODEfun.m       -> advect()         (fixed-step RK4 instead of ode45)
    VorticityAlongTrajectory.m    -> vorticity_along() (+ 'matlab' finite-difference mode)
    trapz(...)  in Demo*.m        -> lavd_from_vorticity()
    ContourExtraction.m           -> extract_vortices()
    IsContourConvex.m             -> is_convex()
    Find2DPeak.m                  -> find_maxima()     (simpler maximum filter)
    getcontourlines.m             -> handled by contourpy

Differences from the MATLAB code (all deliberate, for AVISO on the sphere):
  * Positions are in degrees. AVISO velocities (m/s) are converted to deg/day
    with the cos(lat) metric. Vorticity is computed once on the AVISO grid with
    spherical metrics (in s^-1) and interpolated to the particles. MATLAB instead
    finite-differences the interpolated velocity in degree space.
    mode='matlab' reproduces the original for validation.
  * <w>(s) is area-weighted (cos(lat0) of each particle's initial cell). The
    flow is (nearly) non-divergent, so the weights are conserved.
  * Particles that leave the velocity domain are frozen and flagged
    (MATLAB returns NaN). Land (NaN velocity) is set to zero velocity.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.path import Path as MplPath
from scipy.ndimage import maximum_filter
from scipy.spatial import ConvexHull

R_EARTH = 6371e3
DEG = np.pi / 180.0
DAY = 86400.0


# ---------------------------------------------------------------------------
# Velocity field
# ---------------------------------------------------------------------------
def _date_from_name(f):
    m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", Path(f).name)
    return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}") if m else None


def load_aviso(dir_ssh, t0, t1, bbox, pad_days=1):
    """Load daily CMEMS/AVISO files (one file per day, named YYYY-MM-DD_*.nc)
    between t0 and t1 (+/- pad_days), cropped to bbox=[lon0, lon1, lat0, lat1].
    Returns an xarray Dataset (time, latitude, longitude) with adt, ugos, vgos."""
    dir_ssh = Path(dir_ssh)
    days = pd.date_range(pd.Timestamp(t0) - pd.Timedelta(days=pad_days),
                         pd.Timestamp(t1) + pd.Timedelta(days=pad_days), freq="D")
    files = {}
    for f in sorted(os.listdir(dir_ssh)):
        d = _date_from_name(f)
        if d is not None and f.endswith(".nc") and d.normalize() in days:
            files[d.normalize()] = dir_ssh / f
    missing = [d for d in days if d not in files]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing days, e.g. {missing[:3]}")
    x0, x1, y0, y1 = bbox
    dsets = []
    for d in days:
        with xr.open_dataset(files[d]) as ds:
            ds = ds[["adt", "ugos", "vgos"]]
            if "time" in ds.dims:
                ds = ds.isel(time=0, drop=True)
            ds = ds.drop_vars("time", errors="ignore")
            ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby(["latitude", "longitude"])
            ds = ds.sel(longitude=slice(x0, x1), latitude=slice(y0, y1)).load()
        dsets.append(ds.expand_dims(time=[d]))
    return xr.concat(dsets, "time")


def relative_vorticity(u, v, lon, lat):
    """zeta = dv/dx - du/dy on the sphere (s^-1), for u, v (m/s) of shape (..., lat, lon).
    zeta = 1/(R cos phi) [dv/dlambda - d(u cos phi)/dphi]"""
    phi = lat * DEG
    cosp = np.cos(phi)[:, None]
    dvdl = np.gradient(v, lon * DEG, axis=-1)
    ducd = np.gradient(u * cosp, phi, axis=-2)
    return (dvdl - ducd) / (R_EARTH * cosp)


class GriddedField:
    """Fast trilinear interpolation of fields on a regular (t, lat, lon) grid.
    Equivalent to MATLAB griddedInterpolant(..., 'linear')."""

    def __init__(self, t, lat, lon, **fields):
        self.t = np.asarray(t, float)
        self.lat = np.asarray(lat, float)
        self.lon = np.asarray(lon, float)
        self.dt = np.diff(self.t).mean()
        self.dlat = np.diff(self.lat).mean()
        self.dlon = np.diff(self.lon).mean()
        for a, d in [(self.t, self.dt), (self.lat, self.dlat), (self.lon, self.dlon)]:
            if np.ptp(np.diff(a)) > 1e-6 * abs(d):
                raise ValueError("grid must be regular")
        self.fields = {k: np.nan_to_num(np.asarray(v, np.float64)) for k, v in fields.items()}

    def inside(self, x, y):
        return ((x >= self.lon[0]) & (x <= self.lon[-1]) &
                (y >= self.lat[0]) & (y <= self.lat[-1]))

    def __call__(self, names, x, y, t):
        """Interpolate fields `names` at positions (x=lon, y=lat) and scalar time t."""
        ft = np.clip((t - self.t[0]) / self.dt, 0, len(self.t) - 1 - 1e-9)
        fy = np.clip((y - self.lat[0]) / self.dlat, 0, len(self.lat) - 1 - 1e-9)
        fx = np.clip((x - self.lon[0]) / self.dlon, 0, len(self.lon) - 1 - 1e-9)
        it, iy, ix = int(ft), fy.astype(int), fx.astype(int)
        wt, wy, wx = ft - it, fy - iy, fx - ix
        out = []
        for n in names:
            F = self.fields[n]
            vals = 0.0
            for dt_, wt_ in ((0, 1 - wt), (1, wt)):
                if wt_ == 0:
                    continue
                Ft = F[min(it + dt_, F.shape[0] - 1)]
                vals = vals + wt_ * ((1 - wy) * ((1 - wx) * Ft[iy, ix] + wx * Ft[iy, ix + 1]) +
                                     wy * ((1 - wx) * Ft[iy + 1, ix] + wx * Ft[iy + 1, ix + 1]))
            out.append(vals)
        return out


def aviso_field(ds, t_ref=None):
    """Build a GriddedField from an AVISO Dataset: velocities in deg/day,
    vorticity in s^-1, time in days since t_ref (default: first time)."""
    lon = ds.longitude.values.astype(float)
    lat = ds.latitude.values.astype(float)
    t_ref = pd.Timestamp(t_ref if t_ref is not None else ds.time.values[0])
    t = (pd.to_datetime(ds.time.values) - t_ref) / pd.Timedelta(days=1)
    u = ds.ugos.values.astype(float)
    v = ds.vgos.values.astype(float)
    zeta = relative_vorticity(np.nan_to_num(u), np.nan_to_num(v), lon, lat)
    zeta[np.isnan(u) | np.isnan(v)] = 0.0
    cosp = np.cos(lat * DEG)[None, :, None]
    u_deg = u * DAY / (R_EARTH * DEG * cosp)
    v_deg = v * DAY / (R_EARTH * DEG)
    return GriddedField(np.asarray(t), lat, lon, u=u_deg, v=v_deg, zeta=zeta), t_ref


# ---------------------------------------------------------------------------
# Advection and vorticity along trajectories
# ---------------------------------------------------------------------------
def advect(field, x0, y0, t0, t1, dt=0.125, t_out=None, verbose=True):
    """RK4 advection of particles (lon, lat in deg; velocity in deg/day; t in days).
    dt<0 or t1<t0 integrates backward. Returns times (Nt,), X, Y (Nt, Np) at t_out
    and a boolean `left` (Np,) for particles that left the domain."""
    x = np.asarray(x0, float).ravel().copy()
    y = np.asarray(y0, float).ravel().copy()
    sign = np.sign(t1 - t0)
    dt = sign * abs(dt)
    n = int(round(abs(t1 - t0) / abs(dt)))
    if t_out is None:
        t_out = t0 + sign * np.arange(0, abs(t1 - t0) + 1e-9, 1.0)   # daily
    t_out = np.asarray(t_out, float)
    X = np.full((len(t_out), x.size), np.nan)
    Y = np.full_like(X, np.nan)
    left = np.zeros(x.size, bool)

    def vel(xx, yy, tt):
        u, v = field(("u", "v"), xx, yy, tt)
        u[left] = 0.0
        v[left] = 0.0
        return u, v

    k_out = 0
    t = t0
    for i in range(n + 1):
        while k_out < len(t_out) and abs(t - t_out[k_out]) < abs(dt) / 2:
            X[k_out], Y[k_out] = x, y
            k_out += 1
        if i == n:
            break
        k1 = vel(x, y, t)
        k2 = vel(x + dt / 2 * k1[0], y + dt / 2 * k1[1], t + dt / 2)
        k3 = vel(x + dt / 2 * k2[0], y + dt / 2 * k2[1], t + dt / 2)
        k4 = vel(x + dt * k3[0], y + dt * k3[1], t + dt)
        x = x + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y = y + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        left |= ~field.inside(x, y)
        t = t0 + (i + 1) * dt
        if verbose and (i + 1) % max(1, n // 10) == 0:
            print(f"  RK4 {100 * (i + 1) / n:5.1f}%  ({left.sum()} particles left the domain)")
    return t_out, X, Y, left


def vorticity_along(field, times, X, Y, mode="grid", rho=None):
    """Vorticity along trajectories, shape (Nt, Np).
    mode='grid'  : interpolate the precomputed field 'zeta' (AVISO, s^-1).
    mode='matlab': centred differences of the interpolated u, v at distance rho,
                   exactly as VorticityAlongTrajectory.m (units of u per unit x)."""
    W = np.empty_like(X)
    for k, t in enumerate(times):
        if mode == "grid":
            W[k] = field(("zeta",), X[k], Y[k], t)[0]
        else:
            ue, = field(("u",), X[k], Y[k] + rho, t)
            uw, = field(("u",), X[k], Y[k] - rho, t)
            vn, = field(("v",), X[k] + rho, Y[k], t)
            vs, = field(("v",), X[k] - rho, Y[k], t)
            W[k] = (vn - vs) / (2 * rho) - (ue - uw) / (2 * rho)
    return W


def lavd_from_vorticity(times, W, weights=None, valid=None):
    """LAVD = int |w - <w>| dt (trapezoid). times in days -> LAVD in [w] * days.
    Also returns the IVD at t0 (instantaneous vorticity deviation)."""
    if weights is None:
        weights = np.ones(W.shape[1])
    wts = np.where(valid, weights, 0.0) if valid is not None else weights
    wmean = (W * wts).sum(1) / wts.sum()
    dev = np.abs(W - wmean[:, None])
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return trapz(dev, times, axis=0), dev[0]


# ---------------------------------------------------------------------------
# Vortex boundary extraction (ContourExtraction.m)
# ---------------------------------------------------------------------------
def is_convex(xc, yc, deficiency_thresh):
    """IsContourConvex.m: (hull area - area) / area * 100 <= threshold."""
    pts = np.column_stack([xc, yc])
    area = 0.5 * abs(np.dot(xc[:-1], yc[1:]) - np.dot(xc[1:], yc[:-1]))
    if area == 0:
        return False
    hull = ConvexHull(pts).volume
    return abs(hull - area) / area * 100 <= deficiency_thresh


def find_maxima(F, x, y, size=5, radius=None):
    """Local maxima of F (ny, nx) on vectors x, y. Replaces Find2DPeak.m with a
    maximum filter (MATLAB finds critical points of the spline and checks the
    Hessian, which is equivalent for smooth fields).
    radius (grid points): circular neighbourhood instead of the size x size square;
    a maximum is kept only if it is the largest value within `radius` points
    (Haller et al. 2016, sec. 10.5: maxima closer than 0.2 deg are ignored)."""
    Fz = np.nan_to_num(F, nan=-np.inf)
    if radius is not None:
        r = int(np.ceil(radius))
        jj, ii = np.mgrid[-r:r + 1, -r:r + 1]
        mfilt = maximum_filter(Fz, footprint=(ii ** 2 + jj ** 2) <= radius ** 2, mode="nearest")
    else:
        mfilt = maximum_filter(Fz, size=size, mode="nearest")
    mx = (Fz == mfilt) & np.isfinite(F)
    mx[[0, -1], :] = False
    mx[:, [0, -1]] = False
    iy, ix = np.nonzero(mx)
    return x[ix], y[iy], F[iy, ix]


def _arclength(xc, yc, metric):
    if metric == "km":
        ym = np.deg2rad(0.5 * (yc[1:] + yc[:-1]))
        dx = np.diff(xc) * np.cos(ym) * 111.195
        dy = np.diff(yc) * 111.195
    else:
        dx, dy = np.diff(xc), np.diff(yc)
    return np.hypot(dx, dy).sum()


def extract_vortices(F, x, y, n_levels=50, min_length=1.15, deficiency_thresh=1.0,
                     length_metric="deg", peak_size=5, peak_radius=None, verbose=True):
    """ContourExtraction.m.
    F: LAVD field (ny, nx) on vectors x (lon), y (lat).
    min_length: minimal arc length, in degrees (length_metric='deg', as in MATLAB)
                or in km (length_metric='km').
    deficiency_thresh: convexity deficiency bound in PERCENT (Haller's d_max = 1e-3 -> 0.1).
    peak_radius: if given, maxima closer than peak_radius grid points are merged.
    Returns a list of dicts {x, y, level, xp, yp, peak} (boundary and centre)."""
    import contourpy

    gen = contourpy.contour_generator(x, y, np.ma.masked_invalid(F),
                                      line_type=contourpy.LineType.Separate)
    # same levels as MATLAB contourc(..., Nct): Nct equally spaced levels strictly inside the range
    fmin, fmax = np.nanmin(F), np.nanmax(F)
    levels = np.linspace(fmin, fmax, n_levels + 2)[1:-1]

    # Step 1: closed, long enough, (nearly) convex contours
    cands, n_all = [], 0
    for lev in levels:
        for line in gen.lines(lev):
            n_all += 1
            xc, yc = line[:, 0], line[:, 1]
            if len(xc) < 4 or not (xc[0] == xc[-1] and yc[0] == yc[-1]):
                continue
            if _arclength(xc, yc, length_metric) <= min_length:
                continue
            if is_convex(xc, yc, deficiency_thresh):
                cands.append(dict(x=xc, y=yc, level=lev))
    if verbose:
        print(f"... {n_all:4d} contours extracted, {len(cands)} closed and convex")

    # Step 2: keep contours enclosing exactly one LAVD maximum
    xp, yp, vp = find_maxima(F, x, y, size=peak_size, radius=peak_radius)
    pk = np.column_stack([xp, yp])
    keep = []
    for c in cands:
        inside = MplPath(np.column_stack([c["x"], c["y"]])).contains_points(pk)
        if inside.sum() == 1:
            j = np.flatnonzero(inside)[0]
            c.update(xp=xp[j], yp=yp[j], peak=vp[j])
            keep.append(c)

    # Step 3: outermost contour of each nested family
    out = []
    for i, c in enumerate(keep):
        p = MplPath(np.column_stack([c["x"], c["y"]]))
        nested_in_other = False
        for j, o in enumerate(keep):
            if i != j and MplPath(np.column_stack([o["x"], o["y"]])).contains_point((c["x"][0], c["y"][0])):
                nested_in_other = True
                break
        if not nested_in_other:
            out.append(c)
    if verbose:
        print(f"... {len(out)} coherent vortex boundaries")
    return out


def particles_inside(boundary, X0, Y0):
    """Boolean mask of particles whose initial position lies inside a boundary."""
    p = MplPath(np.column_stack([boundary["x"], boundary["y"]]))
    return p.contains_points(np.column_stack([np.ravel(X0), np.ravel(Y0)]))


# ---------------------------------------------------------------------------
# One-call driver for AVISO
# ---------------------------------------------------------------------------
def run_lavd_aviso(dir_ssh, t0, ndays, seed_box, res=1 / 32, vel_box=None,
                   dt=0.125, verbose=True):
    """Compute LAVD on AVISO geostrophic velocities.
    t0: start date; ndays: integration length (negative = backward);
    seed_box: [lon0, lon1, lat0, lat1] of the initial particle grid;
    res: particle spacing (deg); vel_box: velocity domain (default seed_box + 8 deg).
    Returns an xarray Dataset with LAVD, IVD, daily trajectories and metadata."""
    t0 = pd.Timestamp(t0)
    t1 = t0 + pd.Timedelta(days=ndays)
    if vel_box is None:
        m = 20.0      # the Agulhas Current carries particles far in 90 days
        vel_box = [seed_box[0] - m, min(seed_box[1] + 28.0, 45.0), seed_box[2] - m, seed_box[3] + m]
    ds = load_aviso(dir_ssh, min(t0, t1), max(t0, t1), vel_box)
    field, t_ref = aviso_field(ds, t_ref=t0)

    lon0 = np.arange(seed_box[0], seed_box[1] + res / 2, res)
    lat0 = np.arange(seed_box[2], seed_box[3] + res / 2, res)
    XI, YI = np.meshgrid(lon0, lat0)
    if verbose:
        print(f"{XI.size} particles, {t0:%Y-%m-%d} -> {t1:%Y-%m-%d} ({ndays} d), RK4 dt={dt} d")
    times, X, Y, left = advect(field, XI, YI, 0.0, float(ndays), dt=dt, verbose=verbose)
    W = vorticity_along(field, times, X, Y, mode="grid")
    # start on land -> invalid
    ocean0 = ~np.isnan(ds.ugos.isel(time=0).interp(longitude=xr.DataArray(XI.ravel()),
                                                   latitude=xr.DataArray(YI.ravel())).values)
    valid = ocean0 & ~left
    weights = np.cos(np.deg2rad(YI.ravel()))
    L, IVD = lavd_from_vorticity(times, W, weights=weights, valid=valid)
    # LAVD is in s^-1 * days; divide by the window length -> time-mean |zeta-<zeta>| in s^-1,
    # comparable across windows of different lengths
    L = np.where(valid, L, np.nan) / abs(ndays)
    shape = XI.shape
    out = xr.Dataset(
        {"LAVD": (("lat0", "lon0"), L.reshape(shape),
                  {"units": "s-1", "long_name": "LAVD / |t1-t0| (time-mean |zeta - <zeta>|)"}),
         "IVD": (("lat0", "lon0"), np.where(valid, IVD, np.nan).reshape(shape),
                 {"units": "s-1", "long_name": "IVD at t0"}),
         "valid": (("lat0", "lon0"), valid.reshape(shape)),
         "lon": (("time", "lat0", "lon0"), X.reshape((-1,) + shape).astype(np.float32)),
         "lat": (("time", "lat0", "lon0"), Y.reshape((-1,) + shape).astype(np.float32)),
         "zeta": (("time", "lat0", "lon0"), W.reshape((-1,) + shape).astype(np.float32),
                  {"units": "s-1"})},
        coords={"lon0": lon0, "lat0": lat0,
                "time": t0 + pd.to_timedelta(times, unit="D")},
        attrs={"t0": str(t0.date()), "ndays": ndays, "res_deg": res, "rk4_dt_days": dt,
               "seed_box": list(seed_box), "vel_box": list(vel_box),
               "source": str(dir_ssh)})
    return out
