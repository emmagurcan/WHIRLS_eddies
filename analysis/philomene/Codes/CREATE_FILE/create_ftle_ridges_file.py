#!/usr/bin/env python3

import os
import datetime as dt
import numpy as np
from lamta.Load_nc import loadCMEMSuv_modified
from lamta.Diagnostics import ParticleSet, Lagrangian
from code_py.CREATE_FILE.util_stats import * # à avoir dans le même répertoire que le code
import xarray as xr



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
ftle_dir = "/data/pschmode/FTLE/"
ridges_dir = "/data/pschmode/FTLE/Ridges_0.4/"

def FTLE_ridges(ftle_data):
    ftle_array = ftle_data["ftle"][...]
    lon = ftle_data["lon"][...]
    lat = ftle_data["lat"][...]
    max_ftle = np.max(ftle_array)
    # Crée un masque booléen des ridges
    mask_ridges = ftle_array > (0.4 * max_ftle)
    # Applique le masque : garde les valeurs FTLE > 0.2*max, le reste devient np.nan
    ftle_ridges = np.where(mask_ridges, ftle_array, np.nan)
    ridges = {"lons": lon, "lats": lat, "ftle_ridges": ftle_ridges}
    return ridges

def compute_ftle(date_idx):
    date = all_dates[date_idx]
    day_str = date.strftime("%Y%m%d")
    annee, mois = str(date)[:4], str(date)[5:7]

    ridges_dir_2 = ridges_dir + annee + "/" + mois + "/"

    ridges_file = os.path.join(ridges_dir_2, f"ridges_{day_str}.nc")

    ftle_file = ftle_dir + annee + "/" + mois + "/" + "ftle_" + day_str + ".nc"
    ftle_data = xr.open_dataset(ftle_file)

    if not os.path.exists(ridges_file):
        ftle_ridges = FTLE_ridges(ftle_data)
        ds_ridges = xr.Dataset({"ftle_ridges": (("lat","lon"), ftle_ridges["ftle_ridges"])},
                                coords={"lat": ftle_ridges["lats"], "lon": ftle_ridges["lons"]})
        os.makedirs(ridges_dir_2, exist_ok=True)
        ds_ridges.to_netcdf(ridges_file)

    return True


for i in range(len(all_dates)):
    print(all_dates[i])
    compute_ftle(i)