#!/usr/bin/env python3

import os
import datetime as dt
import numpy as np
from lamta.Load_nc import loadCMEMSuv_modified_2, loadCMEMSuv_modified_3
from lamta.Diagnostics import ParticleSet, Lagrangian
from code_py.CREATE_FILE.util_stats import * # à avoir dans le même répertoire que le code
import xarray as xr
from code_py.CREATE_FILE.util_stats import *



# ---------------------- Paramètres spatiaux et temporels ----------------------
window = [5.69, -44.52, 28.22, -31.35]
lon_min, lat_min, lon_max, lat_max = window

start_date = dt.datetime(2025, 1, 11)
end_date   = dt.datetime(2025, 10, 18)


all_dates = [dt.datetime(int(str(get_date(i))[:4]), int(str(get_date(i))[5:7]), int(str(get_date(i))[8:10]))
             for i in range(get_index(start_date), get_index(end_date)+1)]

variable_name = {'longitude':'longitude','latitude':'latitude','u':'ugos','v':'vgos', "time" : "time"}
data_dir_1 = "/data/mwemaere/data_sat/glider_study/"
data_dir_2 = "/data/pschmode/ADT/"


# ---------------------- Préchargement FTLE et ridges ----------------------
ftle_dir = "/data/pschmode/FTLE/"
ridges_dir = "/data/pschmode/FTLE/Ridges_0.5/"

def calculate_FTLE(i):
    date = all_dates[i]
    annee, mois, jour = date.strftime("%Y"), date.strftime("%m"), date.strftime("%d")
    # -------- FTLE calculé sur 10 jours backward --------
    end_idx = get_index(date)
    start_idx = end_idx - 10
    all_days_window = [dt.datetime(int(str(get_date(j))[:4]), int(str(get_date(j))[5:7]), int(str(get_date(j))[8:10]))
                       for j in range(start_idx, end_idx+1)]
    all_days_fmt = [(str(d.year), f"{d.month:02d}", f"{d.day:02d}") for d in all_days_window]
    if date < dt.datetime(2025, 10, 19):
        data_bw = loadCMEMSuv_modified_3(all_days_fmt, data_dir_2, variable_name, unit='deg/d')
    else:
        data_bw = loadCMEMSuv_modified_2(all_days_fmt, data_dir_1, variable_name, unit='deg/d')
    nb_days_bw = len(all_days_fmt)-1
    lon_initial = [lon_min, lon_max]; lat_initial = [lat_min, lat_max]; delta_0 = 0.04
    day_end_bw = str(get_date(end_idx))
    pset_bw = ParticleSet.from_grid(nb_days_bw, lon_initial, lat_initial, delta_0, day_end_bw, fieldset=data_bw, mode='backward')
    trj_bw = pset_bw.rk4flat(Lagrangian.interpf, 15, coordinates='spherical')
    domain = ParticleSet(loni=[lon_min, lon_max], lati=[lat_min, lat_max])
    ftle_bw = domain.FTLE(trj_bw, numdays=nb_days_bw, dayv=day_end_bw)
    return ftle_bw



def FTLE_ridges(ftle_bw):
    ftle_array = np.asarray(ftle_bw["ftle"])
    max_ftle = np.max(ftle_array)
    # Crée un masque booléen des ridges
    mask_ridges = ftle_array > (0.5 * max_ftle)
    # Applique le masque : garde les valeurs FTLE > 0.5*max, le reste devient np.nan
    ftle_ridges = np.where(mask_ridges, ftle_array, np.nan)
    ridges = {"lons": ftle_bw["lons"], "lats": ftle_bw["lats"], "ftle_ridges": ftle_ridges}
    return ridges

def compute_ftle(date_idx):
    date = all_dates[date_idx]
    day_str = date.strftime("%Y%m%d")
    annee, mois = str(date)[:4], str(date)[5:7]

    ftle_dir_2 = ftle_dir + annee + "/" + mois + "/"
    ridges_dir_2 = ridges_dir + annee + "/" + mois + "/"

    ftle_file = os.path.join(ftle_dir_2, f"ftle_{day_str}.nc")
    ridges_file = os.path.join(ridges_dir_2, f"ridges_{day_str}.nc")

    if not os.path.exists(ftle_file):
        ftle_bw = calculate_FTLE(date_idx)
        ds_ftle = xr.Dataset({"ftle": (("lat","lon"), np.asarray(ftle_bw["ftle"]))},
                                coords={"lat": ftle_bw["lats"], "lon": ftle_bw["lons"]})
        os.makedirs(ftle_dir_2, exist_ok=True)
        ds_ftle.to_netcdf(ftle_file)

    if not os.path.exists(ridges_file):
        ftle_ridges = FTLE_ridges(ftle_bw)
        ds_ridges = xr.Dataset({"ftle_ridges": (("lat","lon"), ftle_ridges["ftle_ridges"])},
                                coords={"lat": ftle_ridges["lats"], "lon": ftle_ridges["lons"]})
        os.makedirs(ridges_dir_2, exist_ok=True)
        ds_ridges.to_netcdf(ridges_file)

    return True


for i in range(len(all_dates)):
    print(all_dates[i])
    compute_ftle(i)