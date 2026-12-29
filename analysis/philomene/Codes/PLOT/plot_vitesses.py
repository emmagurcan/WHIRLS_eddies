#!/usr/bin/env python3

import datetime as dt
import numpy as np
import xarray as xr
import glob

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from cmcrameri import cm

# Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window
delta_grille = 0.125 # degré de lon ou lat

# Définition des dates de début et de fin en fonction des fichiers disponibles (ici de 1993-01-01 à 2024-12-31)
date = dt.datetime(1996, 3, 19)
annee, mois, jour = date.strftime("%Y"), date.strftime("%m"), date.strftime("%d")

# Selectionner le fichier de la date correspondante
data_dir = "/proju/lmd-oce/data/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411/"
pattern = f"{data_dir}{annee}/{mois}/dt_global_allsat_phy_l4_{annee}{mois}{jour}*.nc"
file = glob.glob(pattern)[0]

uv_data = xr.open_dataset(file)

uv = uv_data.sel(longitude=slice(lon_min - delta_grille, lon_max + delta_grille), latitude=slice(lat_min - delta_grille, lat_max + delta_grille))
lon = uv["longitude"][...]
lat = uv["latitude"][...]
U = uv["ugos"][0, ...]
V = uv["vgos"][0, ...]

RT = 6371e3 # m
# Conversion de m/s à deg/jour
u_dd = (U / (RT * np.cos(lat / 180 * np.pi)) * 180 / np.pi) * 24 * 60 * 60
v_dd = (V * 180 / np.pi / RT) * 24 * 60 * 60
norm_uv = np.sqrt(u_dd ** 2 + v_dd ** 2)

m = np.mean(norm_uv)
print(m)

# ---------------------- Bathymétrie ----------------------
bathy_file = "/proju/lmd-oce/data/Topo/ETOPO2v2c_f4.nc"
bathy_ds = xr.open_dataset(bathy_file)
bathy_ds_sel = bathy_ds.sel(y=slice(lat_min, lat_max), x=slice(lon_min, lon_max))
levels_bathy = np.array([i*500 for i in range(-10,0)])



#### Plot des norme des vitesses sur une carte ####

# Initialisation de la figure
fig = plt.figure()
ax = plt.axes(projection=ccrs.Mercator())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

# On trace la norme de la vitesse sur la carte
X, Y = np.meshgrid(lon, lat)
pcm = ax.pcolormesh(X, Y, norm_uv, transform=ccrs.PlateCarree(), cmap=cm.batlow, zorder=1, shading="auto")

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

# On ajoute la colorbar des FTLE
plt.colorbar(pcm, ax=ax, label=r'Norme de la vitesse (deg⋅jour$^{-1}$)')

# Ajouter des contours
step = 0.2
min_adt, max_adt = np.min(norm_uv), np.max(norm_uv)

# Arrondir aux multiples de step
min_level = np.floor(min_adt / step) * step
max_level = np.ceil(max_adt / step) * step

levels = np.arange(min_level, max_level + step, step)

contour = ax.contour(X, Y, norm_uv, levels = levels, colors = 'lightgray', linewidths = 0.5, zorder = 2, transform=ccrs.PlateCarree())
ax.clabel(contour, contour.levels, fontsize=5, fmt = "%.2f")

contour_bathy = ax.contour(bathy_ds_sel["x"], bathy_ds_sel["y"], bathy_ds_sel["z"],
               levels=levels_bathy, colors='black', linewidths=0.3, zorder=1, transform=ccrs.PlateCarree())

ax.set_title("Vitesse géostrophique au " + date.strftime("%Y-%m-%d"))
plt.savefig("/home/pschmode/FTLE/Figures/Vitesse_on_"+ date.strftime("%Y-%m-%d") + ".png", dpi=200, bbox_inches="tight")
plt.show()