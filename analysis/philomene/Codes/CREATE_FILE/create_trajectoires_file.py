#!/usr/bin/env python3

import os
import datetime as dt
import numpy as np
from lamta.Load_nc import loadCMEMSuv_modified
from lamta.Diagnostics import ParticleSet, Lagrangian
from code_py.CREATE_FILE.util_stats import * # à avoir dans le même répertoire que le code
import xarray as xr
import time
import dask.array as da  # Importer dask.array pour la gestion des chunks

t0 = time.time()
Ny, Nx = 330, 564

# ---------------------- Paramètres spatiaux et temporels ----------------------
window = [5.69, -44.52, 28.22, -31.35]
lon_min, lat_min, lon_max, lat_max = window

start_date = dt.datetime(1993, 1, 11)
end_date   = dt.datetime(2024, 12, 31)


all_dates = [dt.datetime(int(str(get_date(i))[:4]), int(str(get_date(i))[5:7]), int(str(get_date(i))[8:10]))
             for i in range(get_index(start_date), get_index(end_date)+1)]

variable_name = {'longitude':'longitude','latitude':'latitude','u':'ugos','v':'vgos'}
data_dir = "/proju/lmd-oce/data/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411/"


# ---------------------- Préchargement FTLE et ridges ----------------------
traj_dir = "/data/pschmode/TRAJECTOIRES/"


def calculate_traj(i):
    date = all_dates[i]
    # -------- Trajectoires calculé sur 10 jours backward --------
    end_idx = get_index(date)
    start_idx = end_idx - 10
    all_days_window = [dt.datetime(int(str(get_date(j))[:4]), int(str(get_date(j))[5:7]), int(str(get_date(j))[8:10]))
                       for j in range(start_idx, end_idx+1)]
    all_days_fmt = [(str(d.year), f"{d.month:02d}", f"{d.day:02d}") for d in all_days_window]
    data_bw = loadCMEMSuv_modified(all_days_fmt, data_dir, variable_name, unit='deg/d')
    nb_days_bw = len(all_days_fmt)-1
    lon_initial = [lon_min, lon_max]; lat_initial = [lat_min, lat_max]; delta_0 = 0.04
    day_end_bw = str(get_date(end_idx))
    pset_bw = ParticleSet.from_grid(nb_days_bw, lon_initial, lat_initial, delta_0, day_end_bw,
                                    fieldset=data_bw, mode='backward')
    trj_bw = pset_bw.rk4flat(Lagrangian.interpf, 15, coordinates='spherical')
    return trj_bw


def compute_traj(date_idx):
    date = all_dates[date_idx]
    day_str = date.strftime("%Y%m%d")
    annee, mois = str(date)[:4], str(date)[5:7]

    traj_dir_2 = traj_dir + annee + "/" + mois + "/"

    traj_file = os.path.join(traj_dir_2, f"traj_{day_str}.nc")


    if not os.path.exists(traj_file):
        traj_bw = calculate_traj(date_idx)
        
        ds_traj = xr.Dataset({"lon_finale": (("lat","lon"), np.reshape(traj_bw["lonf"], (Ny, Nx))), "lat_finale": (("lat","lon"), np.reshape(traj_bw["latf"], (Ny, Nx)))},
                                coords={"lat": traj_bw["lats"], "lon": traj_bw["lons"]})
        os.makedirs(traj_dir_2, exist_ok=True)
        ds_traj.to_netcdf(traj_file)

    return True


n = len(all_dates)
for i in range(n):
    k = n - i - 1

    compute_traj(k)

t1 = time.time()
