#!/usr/bin/env python3

import glob
import xarray as xr
import datetime as dt
import os


hf_dir_ERA = "/data/pschmode/ERA5/"
hf_dir_SF = "/data/pschmode/SEAFLUX/"


start_date = dt.datetime(2010, 1, 1)
end_date = dt.datetime(2018, 12, 31)
current_day = start_date - dt.timedelta(days=1)
annee = current_day.strftime("%Y")

files_SF = []
files_ERA = []
years = list(range(int(start_date.strftime("%Y")), int(end_date.strftime("%Y")) + 1))

for y in years:
    hf_dir_ERA_2 = hf_dir_ERA + "slhf_" + str(y) + "_ERA5.nc"
    files_ERA.append(hf_dir_ERA_2)
    hf_dir_SF_2 = hf_dir_SF + "lhf_" + str(y) + "_SEAFLUX.nc"
    files_SF.append(hf_dir_SF_2)


def preprocess_SF(ds):
    return ds[['lhf']].sel(lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max))

def preprocess_ERA(ds):
    return ds[['slhf']].sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))


window = [5.69, -44.52, 28.22, -31.35]
lon_min, lat_min, lon_max, lat_max = window

for y in years:
    # 1. Liste de tous les fichiers journaliers pour l'année y
    hf_dir_SF_2 = "/bdd/SeaFlux-CDR/NASA/" + str(y) +"/"
    files = sorted(glob.glob(os.path.join(hf_dir_SF_2, "*.nc4")))

    # 2. Ouvrir et concaténer tous les fichiers le long de la dimension 'time'
    ds = xr.open_mfdataset(files, combine='by_coords', parallel=True, chunks={"time":24}, preprocess=preprocess_SF)

    # 3. Sauvegarder le fichier annuel
    ds.to_netcdf("/data/pschmode/SEAFLUX/lhf_" + str(y) + "_SEAFLUX.nc4")

    print("Fusion terminée ! Fichier annuel créé : " + str(y))