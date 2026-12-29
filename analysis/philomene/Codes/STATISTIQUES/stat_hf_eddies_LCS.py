#!/usr/bin/env python3

import numpy as np
from code_py.STATISTIQUES.util_stats import *
from code_py.STATISTIQUES.util_eddies import *
from rasterio import features
import rasterio
from tqdm import tqdm
import datetime as dt
import xarray as xr
import sys


import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER



#date = None or date = get_index(dt.datetime(annee, mois, jour), d_ref=dt.datetime(1950, 1, 1))
var_name = "outermost_contour"
#var_name = "max_speed_contour"
month_range = []
hf_dir = "/data/pschmode/ERA5/"

#### Zone spatiale d'intéret
window_list = [[5.69, -41, 20, -37], [5.69, -37, 20, -32]]
window_name = ["south_Agulhas_region", "north_Agulhas_region"]

delta_grille_hf = 0.25 # degree
resolution = 0.125 # degree

hf_mean_anticyclone = 0
hf_mean_cyclone = 0
hf_mean_out = 0
hf_power_anticyclone = 0
hf_power_cyclone = 0
hf_power_out = 0

hf_anticyclone_list = []
hf_cyclone_list = []
hf_out_list = []

hf_file = hf_dir + "slhf_day_mean_all_time_ERA5_Agulhas.nc"
hf_wp_file = hf_dir + "slhf_week_power_all_time_ERA5_Agulhas.nc"

hf_data = xr.open_dataset(hf_file, decode_times=True)
hf_wp_data = xr.open_dataset(hf_wp_file, decode_times=True)

time = hf_data["time"].values

start_date = dt.datetime(1993, 1, 1)

end_date = dt.datetime(2024, 12, 31)
delta_days = len(time)



for k in range(len(window_list)):
    window = window_list[k]
    lon_min, lat_min, lon_max, lat_max = window
    lon_min = math.floor(lon_min / resolution) * resolution
    lon_max = math.ceil(lon_max / resolution) * resolution
    lat_min = math.floor(lat_min / resolution) * resolution
    lat_max = math.ceil(lat_max / resolution) * resolution

    hf_sel = hf_data.sel(longitude=slice(lon_min - delta_grille_hf, lon_max + delta_grille_hf), latitude=slice(lat_max + delta_grille_hf, lat_min - delta_grille_hf))
    hf_wp_sel = hf_wp_data.sel(longitude=slice(lon_min - delta_grille_hf, lon_max + delta_grille_hf), latitude=slice(lat_max + delta_grille_hf, lat_min - delta_grille_hf))

    for i in range(delta_days):
        print(i)
        current_day = start_date + dt.timedelta(days=i)
        current_day_index = [get_index(current_day, d_ref=dt.datetime(1950, 1, 1))]

        orientation_1 = ["Anticyclones"]
        mask_anticyclone = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_anticyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")

        orientation_2 = ["Cyclones"]
        mask_cyclone = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_cyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")

        mask_out = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_out_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")

        if i > 5:
            hf_power = hf_wp_sel["slhf"][i - 6]  
            hf_power_interpole = hf_power.interp(longitude=np.arange(lon_min, lon_max, resolution),latitude=np.arange(lat_min, lat_max, resolution),method="linear")
            hf_power_anticyclone += np.mean(hf_power_interpole * mask_anticyclone)
            hf_power_cyclone += np.mean(hf_power_interpole * mask_cyclone)
            hf_power_out += np.mean(hf_power_interpole * mask_out)

        hf = hf_sel["slhf"][i]
        hf_interpole = hf.interp(longitude=np.arange(lon_min, lon_max, resolution),latitude=np.arange(lat_min, lat_max, resolution),method="linear")
        hf_mean_anticyclone += np.mean(hf_interpole * mask_anticyclone)
        hf_mean_cyclone += np.mean(hf_interpole * mask_cyclone)
        hf_mean_out += np.mean(hf_interpole * mask_out)


    hf_mean_anticyclone = hf_mean_anticyclone / delta_days
    hf_mean_cyclone = hf_mean_cyclone / delta_days
    hf_mean_out = hf_mean_out / delta_days
    hf_power_anticyclone = hf_power_anticyclone / (delta_days - 6)
    hf_power_cyclone = hf_power_cyclone / (delta_days - 6)
    hf_power_out = hf_power_out / (delta_days - 6)
    
    hf_anticyclone_list.append((hf_mean_anticyclone, hf_power_anticyclone))
    hf_cyclone_list.append((hf_mean_cyclone, hf_power_cyclone))
    hf_out_list.append((hf_mean_out, hf_power_out))


Categories = ["Anticyclone Sud", "Anticyclone Nord", "Cyclone Sud", "Cyclone Nord", "En-dehors Sud", "En-dehors Nord"]

Values_daily_mean = [hf_anticyclone_list[0][0], hf_anticyclone_list[1][0], hf_cyclone_list[0][0], hf_cyclone_list[1][0], hf_out_list[0][0], hf_out_list[1][0]]

Values_power = [hf_anticyclone_list[0][1], hf_anticyclone_list[1][1], hf_cyclone_list[0][1], hf_cyclone_list[1][1], hf_out_list[0][1], hf_out_list[1][1]]

Values_abs_daily_mean = [abs(v) if v != 0 else 1e-3 for v in Values_daily_mean]  # éviter log(0)
Values_abs_power = [abs(v) if v != 0 else 1e-3 for v in Values_power]  # éviter log(0)


fig = plt.figure(figsize=(15, 10))
ax = plt.axes()

ax.bar(Categories, Values_abs_daily_mean, color="blue", alpha=0.8, width=0.9)

ax.set_yscale('log')
ax.set_ylabel(r"SLHF (kJ·m$^{-2}$)")
ax.set_title(var_name + " - Valeurs moyennes du flux de chaleur latente calculé entre le " + start_date.strftime("%d-%m-%Y") + " et le " + end_date.strftime("%d-%m-%Y"))


for i, v in enumerate(Values_daily_mean):
    ax.text(i, abs(v)*1.1, f"{v:.0f}", ha='center', va='bottom', fontsize=12) # *1.1 place le texte 10% au dessus du sommet de la barre

plt.savefig("/home/pschmode/FTLE/Figures/stat_slhf_"+ start_date.strftime("%d-%m-%Y") + "_"+ end_date.strftime("%d-%m-%Y") +  "_" + var_name + ".png")


fig2 = plt.figure(figsize=(15, 10))
ax2 = plt.axes()

ax2.bar(Categories, Values_abs_power, color="red", alpha=0.8, width=0.9)

ax2.set_yscale('log')
ax2.set_ylabel(r"SLHF (W·m$^{-2}$)")
ax2.set_title(var_name + " - Valeurs moyennes du flux de chaleur latente intégré sur une semaine, calculé entre le " + start_date.strftime("%d-%m-%Y") + " et le " + end_date.strftime("%d-%m-%Y"))


for i, v in enumerate(Values_power):
    ax2.text(i, abs(v)*1.1, f"{v:.0f}", ha='center', va='bottom', fontsize=12) # *1.1 place le texte 10% au dessus du sommet de la barre

plt.savefig("/home/pschmode/FTLE/Figures/stat_slhf_integrate_1week_"+ start_date.strftime("%d-%m-%Y") + "_"+ end_date.strftime("%d-%m-%Y") + "_" + var_name + ".png")
plt.show()


"""
#!/usr/bin/env python3

import datetime as dt
import numpy as np
from util_stats import *
from util_eddies import *
import xarray as xr
import matplotlib.pyplot as plt

#date = None or date = get_index(dt.datetime(annee, mois, jour), d_ref=dt.datetime(1950, 1, 1))
var_name = "outermost_contour"
#var_name = "max_speed_contour"


month_range = []
hf_dir_ERA = "/data/pschmode/ERA5/"
hf_dir_SF = "/bdd/SeaFlux-CDR/NASA/"

#### Zone spatiale d'intéret
window_list = [[5.69, -41, 20, -37], [5.69, -37, 20, -32]] # [5.69, -44.52, 28.22, -31.35]
window_name = ["south_Agulhas_region", "north_Agulhas_region"] # ["all_Agulhas_region"]


delta_grille_hf = 0.25 # degree
resolution = 0.125 # degree

start_date = dt.datetime(1993, 1, 1)
end_date = dt.datetime(2024, 12, 31)
current_day = start_date - dt.timedelta(days=1)
annee = current_day.strftime("%Y")

files_SF = []
files_ERA = []
years = list(range(int(start_date.strftime("%Y")), int(end_date.strftime("%Y")) + 1))

for y in years:
    hf_dir_ERA_2 = hf_dir_ERA + "slhf_" + str(y) + "_ERA5.nc"
    files_ERA.append(hf_dir_ERA_2)
    hf_dir_SF_2 = hf_dir_SF + str(y) +"/"
    files_SF.extend(sorted(glob.glob(os.path.join(hf_dir_SF_2, "*.nc4"))))

    

hf_AC_ERA_list = []
hf_C_ERA_list = []
hf_Out_ERA_list = []

hf_AC_SF_list = []
hf_C_SF_list = []
hf_Out_SF_list = []

for k in range(len(window_list)):
    hf_AC_ERA = 0
    hf_C_ERA = 0
    hf_Out_ERA = 0

    hf_AC_SF = 0
    hf_C_SF = 0
    hf_Out_SF = 0

    window =  window_list[k]
    lon_min, lat_min, lon_max, lat_max = window
    lon_min = math.floor(lon_min / resolution) * resolution
    lon_max = math.ceil(lon_max / resolution) * resolution
    lat_min = math.floor(lat_min / resolution) * resolution
    lat_max = math.ceil(lat_max / resolution) * resolution
    
    hf_data_SF = xr.open_mfdataset(files_SF, combine="by_coords", parallel=True, chunks={"time": 24})
    hf_data_SF = hf_data_SF.sel(lat=slice(lat_min, lat_max),lon=slice(lon_min, lon_max))
    print("1")
    hf_data_SF_daily = hf_data_SF.resample(time="1D").sum() 
    hf_data_SF_daily = hf_data_SF_daily.sortby('lat')
    LHF_SF = hf_data_SF_daily["lhf"] / (3600 * 24) # Conversion de J à W

    hf_data_ERA = xr.open_mfdataset(files_ERA, combine="by_coords", parallel=True, chunks={"time": 24})
    hf_data_ERA = hf_data_ERA.sel(lat=slice(lat_min, lat_max),lon=slice(lon_min, lon_max))
    print("2")
    hf_data_ERA_daily = hf_data_ERA.resample(time="1D").sum()
    hf_data_ERA_daily = hf_data_ERA_daily.sortby('lat')
    LHF_ERA = hf_data_ERA_daily["lhf"] / (3600 * 24) # Conversion de J à W

    while current_day < end_date :
        print(current_day)
        current_day += dt.timedelta(days=1)

        mask_AC = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_anticyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
        mask_C = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_cyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
        mask_Out = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_out_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
        
        hf_AC_ERA += mask_AC * LHF_ERA
        hf_C_ERA += mask_C * LHF_ERA
        hf_Out_ERA += mask_Out * LHF_ERA

        hf_AC_SF += mask_AC * LHF_SF
        hf_C_SF += mask_C * LHF_SF
        hf_Out_SF += mask_Out * LHF_SF
    
    hf_AC_ERA_list.append(hf_AC_ERA)
    hf_C_ERA_list.append(hf_C_ERA)
    hf_Out_ERA_list.append(hf_Out_ERA)

    hf_AC_SF_list.append(hf_AC_SF)
    hf_C_SF_list.append(hf_C_SF)
    hf_Out_SF_list.append(hf_Out_SF)




"""