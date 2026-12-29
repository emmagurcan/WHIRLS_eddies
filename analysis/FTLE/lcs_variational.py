"""Variational LCS (Haller 2011; Farazmand & Haller 2012, Chaos 22, 013128) from a Cauchy-Green
field: WHIRLS rewrite of Philomene Schmode's PLOT/LCS_variational_theory.py, with her bugs fixed
(see the FTLE explanation doc and the "BUG" comments below).

LCS of a flow map over [t0, t0 + T] are shrinklines (curves tangent to xi1, the eigenvector of the
smaller Cauchy-Green eigenvalue) along which
    A  lambda1 != lambda2 > 1
    B  <xi2, Hess(lambda2) xi2> < 0          (lambda2 is a ridge across the curve)
hold. From a forward flow map they are repelling LCS at t0; from a backward flow map they are
attracting LCS at t0. Among nearby candidate curves the one with the largest *average* lambda2
is kept (Farazmand & Haller 2012, sec. 4).

Everything is vectorised over the seeds (her version looped over each grid point in Python).
"""
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

R_KM = 6371.0


def _hessian_dir(lam2, lons, lats, xi2):
    """<xi2, Hess(lambda2) xi2> on the grid, derivatives in km (local east/north).
    BUG (hers): she used the vector Laplacian of lambda2*xi2 (with d2/dlon2 added twice and the
    lat second derivative never used), which is not condition B and flips sign with the arbitrary
    orientation of xi2."""
    phi = np.deg2rad(lats)[:, None]
    dx = np.deg2rad(np.gradient(lons))[None, :] * R_KM * np.cos(phi)    # km per column step
    dy = np.deg2rad(np.gradient(lats))[:, None] * R_KM * np.ones_like(lam2)
    g_y, g_x = np.gradient(lam2)
    gx, gy = g_x / dx, g_y / dy
    gxy_y, gxx_x = np.gradient(gx)
    gyy_y, _ = np.gradient(gy)
    hxx, hxy, hyy = gxx_x / dx, gxy_y / dy, gyy_y / dy
    e, n = xi2[..., 0], xi2[..., 1]
    return e * e * hxx + 2 * e * n * hxy + n * n * hyy


class _Field:
    """Bilinear interpolation on the regular (lat, lon) grid; for the eigenvector field the four
    corners are first aligned with a reference direction (eigenvectors have no sign).
    BUG (hers): RegularGridInterpolator on xi1 averages corners of opposite sign, which gives
    near-zero or reversed directions wherever the numerical orientation of xi1 flips."""

    def __init__(self, lons, lats):
        self.lons, self.lats = lons, lats
        self.dl, self.dp = lons[1] - lons[0], lats[1] - lats[0]

    def _ij(self, lon, lat):
        fx = (lon - self.lons[0]) / self.dl
        fy = (lat - self.lats[0]) / self.dp
        ok = (fx >= 0) & (fx <= len(self.lons) - 1) & (fy >= 0) & (fy <= len(self.lats) - 1)
        fx = np.clip(np.nan_to_num(fx), 0, len(self.lons) - 1.000001)
        fy = np.clip(np.nan_to_num(fy), 0, len(self.lats) - 1.000001)
        i, j = fy.astype(int), fx.astype(int)
        return i, j, fy - i, fx - j, ok

    def scalar(self, F, lon, lat):
        i, j, wy, wx, ok = self._ij(lon, lat)
        v = ((1 - wy) * (1 - wx) * F[i, j] + (1 - wy) * wx * F[i, j + 1]
             + wy * (1 - wx) * F[i + 1, j] + wy * wx * F[i + 1, j + 1])
        return np.where(ok, v, np.nan)

    def vector(self, V, lon, lat, ref):
        i, j, wy, wx, ok = self._ij(lon, lat)
        out = np.zeros(lon.shape + (2,))
        for (di, dj, w) in ((0, 0, (1 - wy) * (1 - wx)), (0, 1, (1 - wy) * wx),
                            (1, 0, wy * (1 - wx)), (1, 1, wy * wx)):
            c = V[i + di, j + dj]
            s = np.sign(np.sum(c * ref, axis=-1))
            s[s == 0] = 1
            out += (w * s)[:, None] * c
        nrm = np.linalg.norm(out, axis=-1)
        out /= np.where(nrm > 0, nrm, 1)[:, None]
        out[~ok] = np.nan
        return out


def shrinklines(cg, step_km=2.0, l_min_km=100.0, l_max_km=1500.0, lf_km=5.0, seed_radius=2,
                sep_km=10.0, overlap=0.5, box=None):
    """Variational LCS from the dict returned by lamta FTLE() (lons, lats, lambda1, lambda2, xi1, xi2).
    step_km: RK4 step along the shrinklines. l_min_km: shortest LCS kept (Philomene: 100 km).
    lf_km: length over which A or B may fail before a curve stops (Philomene: 1 km, less than
    one grid cell: any interpolation noise stopped the curve). seed_radius: seeds are the local
    maxima of lambda2 in a (2r+1)^2 window that satisfy A and B. sep_km, overlap: a curve is
    dropped if more than `overlap` of its points are within sep_km of a curve with a larger mean
    lambda2. Returns a list of dicts (lon, lat, length_km, mean_lambda2, mean_ftle)."""
    lons, lats = np.asarray(cg["lons"]), np.asarray(cg["lats"])
    lam1, lam2 = cg["lambda1"], cg["lambda2"]
    xi1, xi2 = cg["xi1"], cg["xi2"]
    hdir = _hessian_dir(lam2, lons, lats, xi2)
    okA = (lam2 - lam1 > 1e-8) & (lam2 > 1)
    okB = hdir < 0
    ok = okA & okB & np.isfinite(lam2)
    fld = _Field(lons, lats)
    okf = ok.astype(float)
    box = box or [lons[0], lons[-1], lats[0], lats[-1]]

    # seeds: local maxima of lambda2 satisfying A and B (her 2nd version used local maxima too)
    l2 = np.where(np.isfinite(lam2), lam2, -np.inf)
    peak = (l2 == maximum_filter(l2, size=2 * seed_radius + 1, mode="nearest")) & ok
    iy, ix = np.nonzero(peak)
    seed_lon, seed_lat = lons[ix], lats[iy]
    ns = len(seed_lon)
    nmax = int(l_max_km / step_km / 2) + 1

    def integrate(direction):
        lon, lat = seed_lon.copy(), seed_lat.copy()
        ref = xi1[iy, ix] * direction
        P = np.full((nmax + 1, ns, 2), np.nan)
        P[0, :, 0], P[0, :, 1] = lon, lat
        fail = np.zeros(ns)
        alive = np.ones(ns, bool)

        def rhs(lo, la, r):
            v = fld.vector(xi1, lo, la, r)
            # BUG (hers): her rk4_step added the lon component to lat in stages 2-4, and moved
            # in degrees without the 1/cos(lat) factor for longitude.
            dlon = np.rad2deg(v[:, 0] * step_km / (R_KM * np.cos(np.deg2rad(la))))
            dlat = np.rad2deg(v[:, 1] * step_km / R_KM)
            return dlon, dlat, v

        for k in range(nmax):
            a = alive
            if not a.any():
                break
            lo, la, r = lon[a], lat[a], ref[a]
            k1x, k1y, v1 = rhs(lo, la, r)
            k2x, k2y, v2 = rhs(lo + k1x / 2, la + k1y / 2, v1)
            k3x, k3y, v3 = rhs(lo + k2x / 2, la + k2y / 2, v2)
            k4x, k4y, v4 = rhs(lo + k3x, la + k3y, v3)
            nlo = lo + (k1x + 2 * k2x + 2 * k3x + k4x) / 6
            nla = la + (k1y + 2 * k2y + 2 * k3y + k4y) / 6
            # BUG (hers): "lat_new == np.nan" is always False; np.isnan is needed
            bad = (~np.isfinite(nlo) | ~np.isfinite(nla) | (nlo < box[0]) | (nlo > box[1])
                   | (nla < box[2]) | (nla > box[3]))
            good = fld.scalar(okf, nlo, nla) > 0.5
            f = np.where(good, 0.0, fail[a] + step_km)       # A and B checked at every step
            stop = bad | (f > lf_km)
            idx = np.flatnonzero(a)
            keep = idx[~stop]
            lon[keep], lat[keep] = nlo[~stop], nla[~stop]
            ref[keep] = v1[~stop]
            fail[idx] = f
            P[k + 1, keep, 0], P[k + 1, keep, 1] = lon[keep], lat[keep]
            alive[idx[stop]] = False
        return P

    Pf, Pb = integrate(+1), integrate(-1)
    curves = []
    for s in range(ns):
        b = Pb[1:, s][::-1]
        f = Pf[:, s]
        c = np.vstack([b[np.isfinite(b[:, 0])], f[np.isfinite(f[:, 0])]])
        if len(c) < 3:
            continue
        # BUG (hers): distance_sphere used pi/90 instead of pi/180 (all lengths about 2x too long)
        L = np.sum(_haversine(c[:-1, 0], c[:-1, 1], c[1:, 0], c[1:, 1]))
        if L < l_min_km:
            continue
        # BUG (hers): "mean_l2" was sum(lambda2) / length (not an average), and the comparison was
        # with the previous/next curve in seed order, not with the neighbouring curves.
        l2c = fld.scalar(lam2, c[:, 0], c[:, 1])
        fc = fld.scalar(np.where(np.isfinite(cg["ftle"]), cg["ftle"], np.nan), c[:, 0], c[:, 1])
        curves.append(dict(lon=c[:, 0], lat=c[:, 1], length_km=L,
                           mean_lambda2=float(np.nanmean(l2c)), mean_ftle=float(np.nanmean(fc))))
    # keep the locally strongest curves (largest mean lambda2 first)
    curves.sort(key=lambda d: -d["mean_lambda2"])
    kept, pts = [], np.empty((0, 3))
    for c in curves:
        xyz = _xyz(c["lon"], c["lat"])
        if len(pts):
            d, _ = cKDTree(pts).query(xyz)
            if np.mean(d < sep_km) > overlap:
                continue
        kept.append(c)
        pts = np.vstack([pts, xyz])
    return kept, dict(n_seeds=ns, n_candidates=len(curves), frac_A=float(okA.mean()),
                      frac_AB=float(ok.mean()))


def _haversine(lon1, lat1, lon2, lat2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dp, dl = p2 - p1, np.deg2rad(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _xyz(lon, lat):
    p, l = np.deg2rad(lat), np.deg2rad(lon)
    return R_KM * np.column_stack([np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)])
