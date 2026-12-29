#!/usr/bin/env python3

import datetime as dt
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import math
from util_stats import *
from util_eddies import *

delta_grille_hf = 0.25 # degree
resolution = 0.25 # degree


#date = None or date = get_index(dt.datetime(annee, mois, jour), d_ref=dt.datetime(1950, 1, 1))
var_name = "outermost_contour"
#var_name = "max_speed_contour"


month_range = []
hf_dir_ERA = "/data/pschmode/ERA5/"
hf_dir_SF = "/data/pschmode/SEAFLUX/"
mask_dir = f"/data/pschmode/MASK_EDDIES/resolution_{resolution}/"

#### Zone spatiale d'intéret
window_list = [[5.69, -44.52, 28.22, -31.35], [5.69, -41, 20, -37], [5.69, -37, 20, -32]] # 
window_name = ["all_Agulhas_region", "south_Agulhas_region", "north_Agulhas_region"] # ["all_Agulhas_region"]




start_date = dt.datetime(1993, 1, 1)
end_date = dt.datetime(2018, 12, 31)
current_day = start_date - dt.timedelta(days=1)
annee = current_day.strftime("%Y")

years = list(range(int(start_date.strftime("%Y")), int(end_date.strftime("%Y")) + 1))


files_SF = []
files_ERA = []
files_mask_eddies = [[] for i in range(len(years))]

for i in range(len(years)):
    y = years[i]
    hf_dir_ERA_2 = hf_dir_ERA + "slhf_" + str(y) + "_ERA5.nc"
    files_ERA.append(hf_dir_ERA_2)
    hf_dir_SF_2 = hf_dir_SF + "lhf_" + str(y) + "_SEAFLUX.nc4"
    files_SF.append(hf_dir_SF_2)
    for k in range(len(window_name)):
        mask_eddies_dir = f"{mask_dir}/{var_name}_{window_name[k]}_{str(y)}.nc"
        files_mask_eddies[i].append(mask_eddies_dir)


window_all =  [5.69, -44.52, 28.22, -31.35]
lon_min_all, lat_min_all, lon_max_all, lat_max_all = window_all
lon_min_all = math.floor(lon_min_all / resolution) * resolution
lon_max_all = math.ceil(lon_max_all / resolution) * resolution
lat_min_all = math.floor(lat_min_all / resolution) * resolution
lat_max_all = math.ceil(lat_max_all / resolution) * resolution
lon_all = np.arange(lon_min_all, lon_max_all, resolution)
lat_all = np.arange(lat_min_all, lat_max_all, resolution)

window_south = [5.69, -41, 20, -37]
lon_min_south, lat_min_south, lon_max_south, lat_max_south = window_south
lon_min_south = math.floor(lon_min_south / resolution) * resolution
lon_max_south = math.ceil(lon_max_south / resolution) * resolution
lat_min_south = math.floor(lat_min_south / resolution) * resolution
lat_max_south = math.ceil(lat_max_south / resolution) * resolution
lon_south = np.arange(lon_min_south, lon_max_south, resolution)
lat_south = np.arange(lat_min_south, lat_max_south, resolution)

window_north = [5.69, -37, 20, -32]
lon_min_north, lat_min_north, lon_max_north, lat_max_north = window_north
lon_min_north = math.floor(lon_min_north / resolution) * resolution
lon_max_north = math.ceil(lon_max_north / resolution) * resolution
lat_min_north = math.floor(lat_min_north / resolution) * resolution
lat_max_north = math.ceil(lat_max_north / resolution) * resolution
lon_north = np.arange(lon_min_north, lon_max_north, resolution)
lat_north = np.arange(lat_min_north, lat_max_north, resolution)


hf_AC_ERA_all = 0
hf_C_ERA_all = 0
hf_Out_ERA_all = 0

hf_AC_SF_all = 0
hf_C_SF_all = 0
hf_Out_SF_all = 0

hf_AC_ERA_south = 0
hf_C_ERA_south = 0
hf_Out_ERA_south = 0

hf_AC_SF_south = 0
hf_C_SF_south = 0
hf_Out_SF_south = 0

hf_AC_ERA_north = 0
hf_C_ERA_north = 0
hf_Out_ERA_north = 0

hf_AC_SF_north = 0
hf_C_SF_north = 0
hf_Out_SF_north = 0

for i in range(len(years)):
    print(i)
    file_ERA = files_ERA[i]
    file_SF = files_SF[i]
    file_mask_all = files_mask_eddies[i][0]
    file_mask_south = files_mask_eddies[i][1]
    file_mask_north = files_mask_eddies[i][2]

    hf_data_ERA = xr.open_dataset(file_ERA)
    hf_data_SF = xr.open_dataset(file_SF)
    
    mask_all_data = xr.open_dataset(file_mask_all)
    mask_south_data = xr.open_dataset(file_mask_south)
    mask_north_data = xr.open_dataset(file_mask_north)

    LHF_ERA_all = hf_data_ERA[['slhf']].sel(latitude=slice(lat_max_all, lat_min_all), longitude=slice(lon_min_all, lon_max_all)).resample(time="1D").sum() / (3600 * 24) # Conversion de J/m2 à W/m2
    LHF_ERA_all = LHF_ERA_all.rename({"latitude": "lat", "longitude": "lon"})
    LHF_SF_all = hf_data_SF[['lhf']].sel(lat=slice(lat_min_all, lat_max_all), lon=slice(lon_min_all, lon_max_all)).resample(time="1D").mean()
    LHF_SF_all = LHF_SF_all.sortby('lat')

    LHF_ERA_south = hf_data_ERA[['slhf']].sel(latitude=slice(lat_max_south, lat_min_south), longitude=slice(lon_min_south, lon_max_south)).resample(time="1D").sum() / (3600 * 24) # Conversion de J/m2 à W/m2
    LHF_ERA_south = LHF_ERA_south.rename({"latitude": "lat", "longitude": "lon"})
    LHF_SF_south = hf_data_SF[['lhf']].sel(lat=slice(lat_min_south, lat_max_south), lon=slice(lon_min_south, lon_max_south)).resample(time="1D").mean()
    LHF_SF_south = LHF_SF_south.sortby('lat')

    LHF_ERA_north = hf_data_ERA[['slhf']].sel(latitude=slice(lat_max_north, lat_min_north), longitude=slice(lon_min_north, lon_max_north)).resample(time="1D").sum() / (3600 * 24) # Conversion de J/m2 à W/m2
    LHF_ERA_north = LHF_ERA_north.rename({"latitude": "lat", "longitude": "lon"})
    LHF_SF_north = hf_data_SF[['lhf']].sel(lat=slice(lat_min_north, lat_max_north), lon=slice(lon_min_north, lon_max_north)).resample(time="1D").mean()
    LHF_SF_north = LHF_SF_north.sortby('lat')

    LHF_ERA_interp_all = LHF_ERA_all.interp(lat=lat_all, lon=lon_all).to_dataarray()[0, ...]
    LHF_SF_interp_all = LHF_SF_all.interp(lat=lat_all, lon=lon_all).to_dataarray()[0, ...]

    LHF_ERA_interp_south = LHF_ERA_south.interp(lat=lat_south, lon=lon_south).to_dataarray()[0, ...]
    LHF_SF_interp_south = LHF_SF_south.interp(lat=lat_south, lon=lon_south).to_dataarray()[0, ...]

    LHF_ERA_interp_north = LHF_ERA_north.interp(lat=lat_north, lon=lon_north).to_dataarray()[0, ...]
    LHF_SF_interp_north = LHF_SF_north.interp(lat=lat_north, lon=lon_north).to_dataarray()[0, ...]
    

    mask_AC_all = mask_all_data["mask_anticyclone"]
    mask_C_all = mask_all_data["mask_cyclone"]
    mask_Out_all = mask_all_data["mask_out"]

    mask_AC_south = mask_south_data["mask_anticyclone"]
    mask_C_south = mask_south_data["mask_cyclone"]
    mask_Out_south = mask_south_data["mask_out"]

    mask_AC_north = mask_north_data["mask_anticyclone"]
    mask_C_north = mask_north_data["mask_cyclone"]
    mask_Out_north = mask_north_data["mask_out"]



    hf_AC_ERA_all += (mask_AC_all * LHF_ERA_interp_all).mean(dim=("time", "lat", "lon"))
    hf_C_ERA_all += (mask_C_all * LHF_ERA_interp_all).mean(dim=("time", "lat", "lon"))
    hf_Out_ERA_all += (mask_Out_all * LHF_ERA_interp_all).mean(dim=("time", "lat", "lon"))

    hf_AC_SF_all += (mask_AC_all * LHF_SF_interp_all).mean(dim=("time", "lat", "lon"))
    hf_C_SF_all += (mask_C_all * LHF_SF_interp_all).mean(dim=("time", "lat", "lon"))
    hf_Out_SF_all += (mask_Out_all * LHF_SF_interp_all).mean(dim=("time", "lat", "lon"))

    hf_AC_ERA_south += (mask_AC_south * LHF_ERA_interp_south).mean(dim=("time", "lat", "lon"))
    hf_C_ERA_south += (mask_C_south * LHF_ERA_interp_south).mean(dim=("time", "lat", "lon"))
    hf_Out_ERA_south += (mask_Out_south * LHF_ERA_interp_south).mean(dim=("time", "lat", "lon"))

    hf_AC_SF_south += (mask_AC_south * LHF_SF_interp_south).mean(dim=("time", "lat", "lon"))
    hf_C_SF_south += (mask_C_south * LHF_SF_interp_south).mean(dim=("time", "lat", "lon"))
    hf_Out_SF_south = (mask_Out_south * LHF_SF_interp_south).mean(dim=("time", "lat", "lon"))

    hf_AC_ERA_north += (mask_AC_north * LHF_ERA_interp_north).mean(dim=("time", "lat", "lon"))
    hf_C_ERA_north += (mask_C_north * LHF_ERA_interp_north).mean(dim=("time", "lat", "lon"))
    hf_Out_ERA_north += (mask_Out_north * LHF_ERA_interp_north).mean(dim=("time", "lat", "lon"))

    hf_AC_SF_north += (mask_AC_north * LHF_SF_interp_north).mean(dim=("time", "lat", "lon"))
    hf_C_SF_north += (mask_C_north * LHF_SF_interp_north).mean(dim=("time", "lat", "lon"))
    hf_Out_SF_north += (mask_Out_north * LHF_SF_interp_north).mean(dim=("time", "lat", "lon"))

        
    hf_data_ERA.close()
    hf_data_SF.close()
    mask_all_data.close()
    mask_south_data.close()
    mask_north_data.close()

hf_AC_ERA_all /= len(years) 
hf_C_ERA_all /= len(years) 
hf_Out_ERA_all /= len(years) 

hf_AC_SF_all /= len(years) 
hf_C_SF_all /= len(years) 
hf_Out_SF_all /= len(years) 

hf_AC_ERA_south /= len(years) 
hf_C_ERA_south /= len(years) 
hf_Out_ERA_south /= len(years) 

hf_AC_SF_south /= len(years) 
hf_C_SF_south /= len(years) 
hf_Out_SF_south /= len(years) 

hf_AC_ERA_north /= len(years) 
hf_C_ERA_north /= len(years) 
hf_Out_ERA_north /= len(years) 

hf_AC_SF_north /= len(years) 
hf_C_SF_north /= len(years) 
hf_Out_SF_north /= len(years)



Categories = ["Anticyclone - All", "Anticyclone Sud", "Anticyclone Nord", "Cyclone - All", "Cyclone Sud", "Cyclone Nord", "En-dehors - All", "En-dehors Sud", "En-dehors Nord"]

Values_SF = [hf_AC_SF_all, hf_AC_SF_south, hf_AC_SF_north, hf_C_SF_all, hf_C_SF_south, hf_C_SF_north, hf_Out_SF_all, hf_Out_SF_south, hf_Out_SF_north]
Colors = ["red", "magenta", "gold", "red", "magenta", "gold", "red", "magenta", "gold"]
fig = plt.figure(figsize=(18, 10))
ax = plt.axes()

ax.bar(Categories, Values_SF, color=Colors, alpha=0.7, width=0.7)

ax.set_ylabel(r"SLHF (W·m$^{-2}$)")
ax.set_title("SeaFlux - Valeurs moyennes du flux de chaleur latente calculé entre le " + start_date.strftime("%d-%m-%Y") + " et le " + end_date.strftime("%d-%m-%Y"))


for i, v in enumerate(Values_SF):
    ax.text(i, abs(v)*1.01, f"{v:.1f}", ha='center', va='bottom', fontsize=12) # *1.01 place le texte 1% au dessus du sommet de la barre

plt.savefig("/home/pschmode/Figures/STATISTIQUES_figures/Seaflux_stat_slhf_"+ start_date.strftime("%d-%m-%Y") + "_"+ end_date.strftime("%d-%m-%Y") +  "_" + var_name + ".png", bbox_inches="tight", pad_inches=0.3)


Categories = ["Anticyclone - All", "Anticyclone Sud", "Anticyclone Nord", "Cyclone - All", "Cyclone Sud", "Cyclone Nord", "En-dehors - All", "En-dehors Sud", "En-dehors Nord"]

Values_ERA = [-hf_AC_ERA_all, -hf_AC_ERA_south, -hf_AC_ERA_north, -hf_C_ERA_all, -hf_C_ERA_south, -hf_C_ERA_north, -hf_Out_ERA_all, -hf_Out_ERA_south, -hf_Out_ERA_north]
Colors = ["red", "magenta", "gold", "red", "magenta", "gold", "red", "magenta", "gold"]

fig = plt.figure(figsize=(18, 10))
ax = plt.axes()

ax.bar(Categories, Values_ERA, color=Colors, alpha=0.7, width=0.7)


ax.set_ylabel(r"- SLHF (W·m$^{-2}$)")
ax.set_title(
    "Les SLHF ont été changées de signe. Ici SLHF > 0 pour un flux de l'océan vers l'atmosphère.",
    fontsize=10,
    pad=5   # espace entre l'axe et ce titre
)

fig.suptitle(
    "ERA5 - Valeurs moyennes du flux de chaleur latente calculé entre le "
    + start_date.strftime("%d-%m-%Y")
    + " et le "
    + end_date.strftime("%d-%m-%Y"),
    fontsize=14,
    y=0.95  # descend le suptitle
)
for i, v in enumerate(Values_ERA):
    ax.text(i, abs(v)*1.01, f"{v:.1f}", ha='center', va='bottom', fontsize=12) # *1.01 place le texte 1% au dessus du sommet de la barre

plt.savefig("/home/pschmode/Figures/STATISTIQUES_figures/ERA5_stat_slhf_"+ start_date.strftime("%d-%m-%Y") + "_"+ end_date.strftime("%d-%m-%Y") +  "_" + var_name + ".png", bbox_inches="tight", pad_inches=0.3)



    

