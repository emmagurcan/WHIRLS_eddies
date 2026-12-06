"""
Drifter access for the LAVD comparison.

Reads the cleaned drifter product made by analysis/drifters_clean.py
(data/DRIFTERS/clean/): only in-water fixes, one deployment per drifter,
deployments grouped into events (1 Jul, 3 Jul, 8 Jul, 9 Jul, 16 Jul, 20 Jul).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # analysis/
import drifters_clean  # noqa: E402


def load_event(event):
    """In-water fixes [id, time, lon, lat, speed, ...] of one deployment event
    (e.g. '2026-07-01'), and that event's rows of the deployment table."""
    df, dep = drifters_clean.load_clean()
    return df[df["event"] == event].copy(), dep[dep["event"] == event].copy()


def positions_at(df, times):
    """Interpolate each drifter's position to `times` (DatetimeIndex).
    Returns dict id -> (lon, lat) arrays, NaN outside the drifter's record or
    across gaps > 12 h."""
    tt = pd.DatetimeIndex(times).asi8.astype(float)
    out = {}
    for did, g in df.groupby("id"):
        t = g["time"].values.astype("datetime64[ns]").astype(np.int64).astype(float)
        lo = np.interp(tt, t, g["lon"].values, left=np.nan, right=np.nan)
        la = np.interp(tt, t, g["lat"].values, left=np.nan, right=np.nan)
        j = np.clip(np.searchsorted(t, tt), 1, len(t) - 1)
        gap = (t[j] - t[j - 1]) > 12 * 3600e9
        lo[gap] = np.nan
        la[gap] = np.nan
        out[did] = (lo, la)
    return out
