"""
WHIRLS surface drifters: build one clean, organised drifter dataset.

Replaces clean_drifters() of analysis/LAVD/drifters.ipynb. The key change is that
"on the ship" is decided with the ship navigation (data/NAV, 1 Hz), not guessed
from speed: a drifter fix within SHIP_KM of the ship's position at the same time
was taken on board (bench test, on deck, recovered).

Steps
  1. Read the GEOMAR CSV snapshots (all fixes, no time cut).
  2. Distance of every fix to the ship (ship nav interpolated to the fix time).
  3. In-water segments: runs of fixes away from the ship. Short ship contacts
     (ship passing close to a drifter at sea) do not split a segment.
     Each in-water segment lasting >= MIN_SEG_H is one deployment.
  4. Deployment time = midpoint between the last on-ship fix and the first
     in-water fix (or the logged time, if the drifter is in a deployment log).
     Deployment position = ship position at that time.
  5. Deployments are grouped into events (deployment operations) separated by
     more than EVENT_GAP_H; each event is named by its start date.
  6. In-water QC: GPS spikes (speed in AND out > SPIKE_MS) are removed; positions
     on land or in port after the ship nav ends are removed.
  7. Cross-check with the deployment logs (9-10 July and 20 July spreadsheets).

Outputs (data/DRIFTERS/clean/)
  drifters_clean.csv     one row per in-water fix: id, deployment, time, lon, lat,
                         dt_h, speed, u, v, days_since_deploy
  deployments.csv        one row per drifter deployment: id, event, times,
                         position, end, duration, number of fixes, log check
  events.csv             one row per deployment event (operation)

Run:  python analysis/drifters_clean.py        (about 1 min, caches raw reads)
"""
from __future__ import annotations

import glob
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/Users/emmagurcan/Documents/France/ENS/Speich/WHIRLS")
DIR_CSV = BASE / "data/DRIFTERS/drifters"
DIR_NAV = BASE / "data/NAV"
LOGS = {"2026-07-09": BASE / "data/DRIFTERS/high-res_drifter_deployment_20260709.xlsx",
        "2026-07-20": BASE / "data/DRIFTERS/drifter_deployment_20260720.xlsx"}
DIR_OUT = BASE / "data/DRIFTERS/clean"
CACHE_RAW = DIR_OUT / "cache_raw_fixes.pkl"
CACHE_NAV = DIR_OUT / "cache_shipnav_1min.pkl"

SHIP_KM = 1.0          # fix closer than this to the ship = on board (on-ship fixes are < 0.5 km)
SHIP_CONTACT_H = 1.0   # an on-ship run shorter than this between in-water fixes = ship passing by
MIN_SEG_H = 12.0       # shortest in-water segment counted as a deployment
EVENT_GAP_H = 6.0      # deployments further apart than this are different events
SPIKE_MS = 3.0         # GPS spike: speed in and out above this (m/s)
PORT = (18.42, -33.91)  # Cape Town; fixes within PORT_KM after the ship nav ends = in port
PORT_KM = 30.0

R_KM = 6371.0


# ---------------------------------------------------------------------------
def dist_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(a))


def _ns(t):
    return pd.DatetimeIndex(t).asi8.astype(float)


def read_raw(refresh=False):
    """All CSV fixes: id, time, lon, lat, u_speed, u_dir, battery (no cleaning)."""
    if CACHE_RAW.exists() and not refresh:
        return pd.read_pickle(CACHE_RAW)
    dfs = []
    for f in sorted(DIR_CSV.glob("*.csv")):
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        if {"D_number", "date_UTC", "Latitude", "Longitude"} <= set(d.columns):
            dfs.append(d)
    df = pd.concat(dfs, ignore_index=True).rename(columns={
        "D_number": "id", "Latitude": "lat", "Longitude": "lon",
        "U_speed_mps": "u_speed", "U_Dir_deg": "u_dir", "batteryState": "battery"})
    df["time"] = pd.to_datetime(df["date_UTC"], format="%d-%b-%Y %H:%M:%S", errors="coerce")
    df = df[(df["lon"] > -1000) & (df["lat"] > -1000) & df["time"].notna()]
    df = (df.drop(columns="date_UTC").drop_duplicates(["id", "time"])
            .sort_values(["id", "time"]).reset_index(drop=True))
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    df.to_pickle(CACHE_RAW)
    return df


def read_shipnav(refresh=False):
    """Ship position averaged to 1 min (lon, lat, gndspeed in knots)."""
    if CACHE_NAV.exists() and not refresh:
        return pd.read_pickle(CACHE_NAV)
    import xarray as xr
    parts = []
    for f in sorted(DIR_NAV.glob("*.nav")):
        with xr.open_dataset(f) as d:
            s = d[["long", "lat", "gndspeed"]].to_dataframe().rename(columns={"long": "lon"})
        parts.append(s.resample("1min").mean())
    nav = pd.concat(parts).sort_index()
    nav = nav[~nav.index.duplicated()].dropna()
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    nav.to_pickle(CACHE_NAV)
    return nav


def ship_at(nav, times):
    """Ship lon, lat at `times` (NaN outside the nav record)."""
    tn, t = _ns(nav.index), _ns(times)
    lon = np.interp(t, tn, nav["lon"].values, left=np.nan, right=np.nan)
    lat = np.interp(t, tn, nav["lat"].values, left=np.nan, right=np.nan)
    return lon, lat


def read_log(path, day):
    """Deployment spreadsheet -> DataFrame id, log_time ('not deployed' -> NaT).
    Times are fractions of a day; the 9-10 July operation started in the evening
    of 9 July, so fractions > 0.5 belong to `day` and smaller ones to the next day."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            ss.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
    rows = []
    for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter("{%s}row" % ns["m"]):
        vals = []
        for c in r.findall("m:c", ns):
            v = c.find("m:v", ns)
            vals.append((ss[int(v.text)] if c.get("t") == "s" else v.text) if v is not None else "")
        rows.append(vals)
    day = pd.Timestamp(day)
    next_day = (path.name.startswith("high-res"))        # the 9-10 July operation crossed midnight
    out = []
    for vals in rows:
        for a, b in zip(vals[:-1], vals[1:]):
            if a.isdigit() and 400 < int(a) < 700:
                if b == "not deployed":
                    out.append((f"D-{int(a)}", pd.NaT, False))
                else:
                    try:
                        frac = float(b)
                    except ValueError:
                        continue
                    d = day if (not next_day or frac > 0.5) else day + pd.Timedelta(days=1)
                    out.append((f"D-{int(a)}", d + pd.Timedelta(days=frac), True))
    log = pd.DataFrame(out, columns=["id", "log_time", "log_deployed"]).drop_duplicates("id")
    log["log_file"] = path.name
    return log


def read_logs():
    return pd.concat([read_log(p, d) for d, p in LOGS.items()], ignore_index=True)


def add_speed(df):
    """dt_h, speed (m/s), u, v (m/s) from each fix to the next fix of the same drifter."""
    g = df.groupby("id")
    lon2, lat2, t2 = g["lon"].shift(-1), g["lat"].shift(-1), g["time"].shift(-1)
    dt = (t2 - df["time"]).dt.total_seconds()
    df["dt_h"] = dt / 3600
    df["speed"] = dist_km(df["lon"], df["lat"], lon2, lat2) * 1e3 / dt
    df["u"] = np.deg2rad(lon2 - df["lon"]) * R_KM * 1e3 * np.cos(np.deg2rad(df["lat"])) / dt
    df["v"] = np.deg2rad(lat2 - df["lat"]) * R_KM * 1e3 / dt
    return df


# ---------------------------------------------------------------------------
def segment_drifter(g):
    """g: fixes of one drifter (sorted) with column on_ship.
    Returns list of (start_index, end_index) of in-water segments (iloc, inclusive)."""
    on = g["on_ship"].values
    t = g["time"].values
    # merge short ship contacts: on-ship runs shorter than SHIP_CONTACT_H flanked by water fixes
    on = on.copy()
    i, n = 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            short = (t[j] - t[i]) / np.timedelta64(1, "h") < SHIP_CONTACT_H
            if short and i > 0 and j < n - 1:
                on[i:j + 1] = False
            i = j + 1
        else:
            i += 1
    segs, i = [], 0
    while i < n:
        if not on[i]:
            j = i
            while j + 1 < n and not on[j + 1]:
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    return segs, on


def build(refresh=False, verbose=True):
    raw = read_raw(refresh)
    nav = read_shipnav(refresh)
    logs = read_logs()
    nav_end = nav.index[-1]

    slon, slat = ship_at(nav, raw["time"])
    raw["d_ship_km"] = dist_km(raw["lon"], raw["lat"], slon, slat)
    raw["on_ship"] = raw["d_ship_km"] < SHIP_KM
    # in port after the cruise (no nav): near Cape Town AND not moving (a drifter can
    # drift along the coast past Cape Town, as D-578 did on 25 Oct)
    raw = add_speed(raw)
    still = (raw.set_index("time").groupby("id")["speed"]
                .transform(lambda s: s.rolling("6h").median()).values < 0.05)
    port = (raw["time"] > nav_end) & (dist_km(raw["lon"], raw["lat"], *PORT) < PORT_KM) & still
    raw.loc[port, "on_ship"] = True

    fixes, deps = [], []
    for did, g in raw.groupby("id", sort=True):
        g = g.sort_values("time").reset_index(drop=True)
        segs, on = segment_drifter(g)
        k = 0
        for i, j in segs:
            dur_h = (g["time"].iloc[j] - g["time"].iloc[i]).total_seconds() / 3600
            if dur_h < MIN_SEG_H:
                continue
            # deployment time: between last on-ship fix and first water fix
            t_water = g["time"].iloc[i]
            t_ship = g["time"].iloc[i - 1] if i > 0 else pd.NaT
            if pd.notna(t_ship) and on[i - 1]:
                t_dep = t_ship + (t_water - t_ship) / 2
                bracket_h = (t_water - t_ship).total_seconds() / 3600
            else:
                t_dep, bracket_h = t_water, np.nan          # no on-ship fix before (switched on in water?)
            recovered = j < len(g) - 1 and on[j + 1]
            seg = g.iloc[i:j + 1].copy()
            seg["deployment"] = f"{did}_{k}"
            fixes.append(seg)
            deps.append(dict(id=did, deployment=f"{did}_{k}", t_last_ship=t_ship,
                             t_first_water=t_water, t_deploy_est=t_dep, bracket_h=bracket_h,
                             end=g["time"].iloc[j], recovered=recovered,
                             n_fixes=j - i + 1))
            k += 1

    dep = pd.DataFrame(deps)
    df = pd.concat(fixes, ignore_index=True)

    # --- log check: use logged time when available
    dep = dep.merge(logs, on="id", how="left")
    dep["log_minus_est_h"] = (dep["log_time"] - dep["t_deploy_est"]).dt.total_seconds() / 3600
    # a log time matches this deployment if it is inside [last ship fix - 1 h, first water fix + 1 h]
    lo = dep["t_last_ship"].fillna(dep["t_first_water"] - pd.Timedelta(hours=12)) - pd.Timedelta(hours=1)
    hi = dep["t_first_water"] + pd.Timedelta(hours=1)
    dep["log_match"] = dep["log_time"].between(lo, hi)
    # a drifter can be in both logs (e.g. 'not deployed' on 9 July, deployed 20 July):
    # keep the matching log row for each deployment
    dep = (dep.sort_values(["deployment", "log_match"], ascending=[True, False])
              .drop_duplicates("deployment").reset_index(drop=True))
    dep["t_deploy"] = np.where(dep["log_match"], dep["log_time"], dep["t_deploy_est"])
    dep["t_deploy"] = pd.to_datetime(dep["t_deploy"])
    dep["time_source"] = np.where(dep["log_match"], "log", "nav bracket")
    dep["lon_deploy"], dep["lat_deploy"] = ship_at(nav, dep["t_deploy"])

    # --- events (operations)
    dep = dep.sort_values("t_deploy").reset_index(drop=True)
    new = dep["t_deploy"].diff() > pd.Timedelta(hours=EVENT_GAP_H)
    dep["event_no"] = new.cumsum()
    first = dep.groupby("event_no")["t_deploy"].transform("min")
    dep["event"] = first.dt.strftime("%Y-%m-%d")
    dep = dep.drop(columns="event_no")

    # --- in-water QC: drop fixes before the deployment time, spikes
    df = df.merge(dep[["deployment", "t_deploy", "event"]], on="deployment")
    df = df[df["time"] >= df["t_deploy"]]
    df = df.sort_values(["deployment", "time"]).reset_index(drop=True)
    df = df.rename(columns={"id": "id_"}).assign(id=lambda x: x["deployment"]).pipe(add_speed)
    for _ in range(3):
        sp_in = df.groupby("id")["speed"].shift(1)
        spike = (df["speed"] > SPIKE_MS) & (sp_in > SPIKE_MS)
        if not spike.any():
            break
        df = add_speed(df[~spike].reset_index(drop=True))
    df = df.drop(columns="id").rename(columns={"id_": "id"})
    df["days_since_deploy"] = (df["time"] - df["t_deploy"]).dt.total_seconds() / 86400
    df = df[["id", "deployment", "event", "time", "lon", "lat", "dt_h", "speed", "u", "v",
             "days_since_deploy", "d_ship_km", "battery"]]

    stats = df.groupby("deployment").agg(n_clean=("time", "size"), last_fix=("time", "max"),
                                         max_gap_h=("dt_h", "max"),
                                         median_speed=("speed", "median"))
    dep = dep.merge(stats, on="deployment", how="left")
    dep["duration_days"] = (dep["last_fix"] - dep["t_deploy"]).dt.total_seconds() / 86400

    ev = (dep.groupby("event")
             .agg(n_drifters=("id", "size"), t_start=("t_deploy", "min"), t_end=("t_deploy", "max"),
                  lon=("lon_deploy", "median"), lat=("lat_deploy", "median"),
                  first_id=("id", "min"), last_id=("id", "max"),
                  n_logged=("log_match", "sum"))
             .reset_index())

    # drifters never in the water / logged but not found
    never = sorted(set(raw["id"]) - set(dep["id"]))
    log_missing = logs[logs["log_deployed"] & ~logs["id"].isin(dep.loc[dep["log_match"], "id"])]

    if verbose:
        print(f"{raw['id'].nunique()} drifters, {len(raw)} raw fixes -> "
              f"{len(dep)} deployments, {len(df)} in-water fixes")
        print(ev.to_string(index=False))
        print(f"never deployed (all fixes on the ship): {never}")
        print(f"recovered at sea: {dep['recovered'].sum()}  "
              f"redeployed: {(dep.groupby('id').size() > 1).sum()} drifters")
        print(f"log times matched: {dep['log_match'].sum()}; logged deployments not matched: "
              f"{len(log_missing)} {list(log_missing['id'])}")
        m = dep["log_match"]
        if m.any():
            print(f"log - nav-estimated deployment time: median {dep.loc[m, 'log_minus_est_h'].median():.2f} h, "
                  f"max |diff| {dep.loc[m, 'log_minus_est_h'].abs().max():.2f} h")
    return df, dep, ev, raw


def save(df, dep, ev):
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(DIR_OUT / "drifters_clean.csv", index=False)
    dep.to_csv(DIR_OUT / "deployments.csv", index=False)
    ev.to_csv(DIR_OUT / "events.csv", index=False)
    print("saved", DIR_OUT)


def drifter_status(raw, dep, logs):
    """One row per drifter id (all 200): what happened to it."""
    rows = []
    for did, g in raw.groupby("id"):
        d = dep[dep["id"] == did]
        lg = logs[logs["id"] == did]
        logged = "; ".join(f"{r.log_file[:8]}: {'not deployed' if pd.isna(r.log_time) else f'{r.log_time:%m-%d %H:%M}'}"
                           for r in lg.itertuples()) or "-"
        if len(d):
            r = d.iloc[0]
            status = "deployed"
            note = ""
            other = lg[lg["log_deployed"] & (lg["log_time"] != r["log_time"])]
            if (not bool(r["log_match"]) and lg["log_deployed"].any()) or len(other):
                note = "a logged deployment time does not match the ship nav (log error?)"
            rows.append(dict(id=did, status=status, event=r["event"], t_deploy=r["t_deploy"],
                             time_source=r["time_source"], last_fix=r["last_fix"],
                             duration_days=round(r["duration_days"], 1), logs=logged, note=note))
        else:
            far = g["d_ship_km"].max() if "d_ship_km" in g else np.nan
            note = ("stopped transmitting at deployment" if far < SHIP_KM else
                    f"in-water record shorter than {MIN_SEG_H:g} h")
            rows.append(dict(id=did, status="no usable in-water data", event="", t_deploy=pd.NaT,
                             time_source="", last_fix=g["time"].max(), duration_days=0.0,
                             logs=logged, note=note))
    return pd.DataFrame(rows)


def plot_qc(raw, df, dep, ev, out=DIR_OUT):
    """QC figures: timeline of every drifter (on ship / in water) and maps per event."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import matplotlib.lines as mlines
    nav = read_shipnav()
    pal = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
    col = {e: pal[i % len(pal)] for i, e in enumerate(ev["event"])}

    # --- 1. timeline
    order = list(dep.sort_values("t_deploy")["id"]) + sorted(set(raw["id"]) - set(dep["id"]))
    yy = {d: i for i, d in enumerate(order)}
    fig, ax = plt.subplots(figsize=(11, 22), dpi=120)
    t0, t1 = pd.Timestamp("2026-06-30"), pd.Timestamp("2026-08-01")
    r = raw[(raw["time"] >= t0) & (raw["time"] <= t1)]
    on = r[r["on_ship"]]
    ax.plot(on["time"], on["id"].map(yy), "|", color="0.6", ms=3, label="fix on the ship")
    w = df[df["time"] <= t1]
    for e, g in w.groupby("event"):
        ax.plot(g["time"], g["id"].map(yy), "|", color=col[e], ms=3)
    lg = dep[dep["log_match"]]
    ax.plot(lg["log_time"], lg["id"].map(yy), "k.", ms=3)
    ax.plot(dep["t_deploy"], dep["id"].map(yy), ">", mfc="none", mec="k", ms=3, mew=0.5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=4)
    ax.set_ylim(len(order), -1)
    ax.set_xlim(t0, t1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="x", lw=0.3)
    h = [mlines.Line2D([], [], color="0.6", marker="|", lw=0, label="fix on the ship (< 1 km from nav)")]
    h += [mlines.Line2D([], [], color=col[e], marker="|", lw=0, label=f"in water, event {e}") for e in col]
    h += [mlines.Line2D([], [], color="k", marker=".", lw=0, label="logged deployment time"),
          mlines.Line2D([], [], color="k", marker=">", mfc="none", lw=0, label="deployment time used")]
    ax.legend(handles=h, loc="upper right", fontsize=7)
    ax.set_title("WHIRLS drifters: on the ship vs in the water (July 2026)")
    fig.savefig(out / "qc_timeline.png", bbox_inches="tight")
    plt.close(fig)

    # --- 2. one map per event: ship track, deployment positions, first 3 days
    n = len(ev)
    fig, axs = plt.subplots(2, (n + 1) // 2, figsize=(5 * ((n + 1) // 2), 9), dpi=130)
    for ax, e in zip(axs.flat, ev["event"]):
        d = dep[dep["event"] == e]
        ts, te = d["t_deploy"].min() - pd.Timedelta(hours=6), d["t_deploy"].max() + pd.Timedelta(hours=6)
        s = nav[(nav.index >= ts) & (nav.index <= te)]
        ax.plot(s["lon"], s["lat"], color="0.6", lw=1, label="ship track")
        g = df[(df["event"] == e) & (df["days_since_deploy"] <= 3)]
        for _, gi in g.groupby("id"):
            ax.plot(gi["lon"], gi["lat"], color=col[e], lw=0.6)
        ax.plot(d["lon_deploy"], d["lat_deploy"], "o", mfc=col[e], mec="k", ms=4, mew=0.4,
                label="deployment (ship nav)")
        ax.set_aspect(1 / np.cos(np.deg2rad(d["lat_deploy"].mean())))
        ax.set_title(f"{e}: {len(d)} drifters, first 3 days", fontsize=9)
        ax.legend(fontsize=6)
    for ax in axs.flat[n:]:
        ax.axis("off")
    fig.savefig(out / "qc_events_maps.png", bbox_inches="tight")
    plt.close(fig)

    # --- 3. speed distribution in water
    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=130)
    ax.hist(df["speed"].clip(0, 3), bins=120, color="#0072B2")
    ax.set(xlabel="drifter speed (m/s), in water", ylabel="fixes", yscale="log")
    fig.savefig(out / "qc_speed_hist.png", bbox_inches="tight")
    plt.close(fig)
    print("QC figures in", out)


def load_clean():
    """Clean in-water fixes and the deployment table (after running this file)."""
    df = pd.read_csv(DIR_OUT / "drifters_clean.csv", parse_dates=["time"])
    dep = pd.read_csv(DIR_OUT / "deployments.csv",
                      parse_dates=["t_last_ship", "t_first_water", "t_deploy_est", "end",
                                   "log_time", "t_deploy", "last_fix"])
    return df, dep


if __name__ == "__main__":
    df, dep, ev, raw = build()
    save(df, dep, ev)
    st = drifter_status(raw, dep, read_logs())
    st.to_csv(DIR_OUT / "drifter_status.csv", index=False)
    print(st[st["status"] != "deployed"].to_string(index=False))
    print(st[st["note"] != ""][["id", "event", "logs", "note"]].to_string(index=False))
    plot_qc(raw, df, dep, ev)
