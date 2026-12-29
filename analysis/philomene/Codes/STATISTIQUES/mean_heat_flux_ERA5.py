#!/usr/bin/env python3

import time
import xarray as xr
import datetime as dt
from calendar import monthrange
import numpy as np
import glob

import matplotlib.pyplot as plt
from cmcrameri import cm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

t0 = time.time()
# Variable
var = "slhf" # Chaleur latente
long_name = {'slhf' : "surface latent hf"}

# Chemins
hf_dir = "/data/pschmode/ERA5/"
adt_dir = "/proju/lmd-oce/data/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411/"


# Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window
delta_grille_hf = 0.25 # en °
delta_grille_adt = 0.125 # en °


# Dates
start_year = 1993
end_year = 2024
month, month_str, month_long_name = 6, "06", "June"
#month, month_str, month_long_name = 7, "07", "July"


# Calcul de la moyenne du flux de chaleur latente




for y in range(start_year, end_year + 1):
    print(y)
    max_day = monthrange(y, month)[1]
    all_month = [(dt.datetime(y, month, 1) + dt.timedelta(hours=i)).strftime('%Y-%m-%dT%H:%M:%S') for i in range(24 * max_day)]

    # Chaleur latente
    hf_file = hf_dir + var + "_" + str(y) + "_ERA5.nc"
    hf_data = xr.open_dataset(hf_file)

    hf_sel = hf_data.sel(time=all_month, longitude=slice(lon_min, lon_max + delta_grille_hf), latitude=slice(lat_max, lat_min - delta_grille_hf))

    if y == start_year:
        X_hf, Y_hf = np.meshgrid(hf_sel["longitude"], hf_sel["latitude"])
        m, n = np.shape(X_hf)
        hf_sum = np.zeros((m, n))


    hf_sum += hf_sel[var].mean(dim="time")

    hf_data.close()

    # ADT
    for d in range(1, max_day):
        if d <10:
            day_str = "0"+ str(d) 
        else:
            day_str = str(d)
        pattern = f"{adt_dir}{y}/{month_str}/dt_global_allsat_phy_l4_{y}{month_str}{day_str}*.nc"
        adt_file = glob.glob(pattern)[0]
 
        adt_data = xr.open_dataset(adt_file)

        # Selectionner la zone spatiale d'interet
        adt_sel = adt_data.sel(longitude=slice(lon_min, lon_max + delta_grille_adt), latitude=slice(lat_min, lat_max + delta_grille_adt))

        if y == start_year and d == 1:
            X_adt, Y_adt = np.meshgrid(adt_sel["longitude"], adt_sel["latitude"])
            k, l = np.shape(X_adt)
            adt_sum = np.zeros((k,l))
            adt_mean_temp = np.zeros((k,l))

        adt_sum += adt_sel["adt"][0, :, :] # dimension de time == 1
        adt_data.close()
    
    adt_mean_temp += adt_sum / max_day

        


hf_mean = (hf_sum / (end_year - start_year + 1)) * 1e-3 # Conversion de J/m2 vers kJ/m2
adt_mean = adt_mean_temp / (end_year - start_year + 1)


### Figure
fig = plt.figure(figsize = (10, 6))
ax = plt.axes(projection=ccrs.Mercator())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

# On ajoute une grille de lecture des longitudes et latitudes
gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.ylabel_style = {'size': 8}
gl.xlabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(2)
gl.ylocator = plt.MultipleLocator(2)

# Chaleur latente
pcm = ax.pcolormesh(X_hf, Y_hf, hf_mean, cmap = cm.batlow_r, zorder = 0, transform=ccrs.PlateCarree())
plt.colorbar(pcm, ax = ax, orientation = "vertical", label = "Surface Latent Heat Flux " + r' (kJ m$^{-2}$)')

# Ajouter des contours d'ADT
step = 0.5
min_adt, max_adt = np.min(adt_mean), np.max(adt_mean)

# Arrondir aux multiples de step
min_level = np.floor(min_adt / step) * step
max_level = np.ceil(max_adt / step) * step

levels = np.arange(min_level, max_level + step, step)

contour = ax.contour(X_adt, Y_adt, adt_mean, levels = levels, colors = 'black', linewidths = 0.5, zorder = 1, transform=ccrs.PlateCarree())
ax.clabel(contour, contour.levels, fontsize=5, fmt = "%.2f")

ax.set_title(month_long_name + " : Mean ADT and mean " + long_name[var] + " calculated between " + str(start_year) + " and " + str(end_year))
plt.savefig("/home/pschmode/code_py/ERA5_figures/" + month_long_name + "_Mean_between_" + str(start_year) + "_" + str(end_year) + ".png", dpi=200, bbox_inches="tight")

t1 = time.time()

print(str((t1 - t0) / 60) + " minutes")