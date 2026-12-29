#!/usr/bin/env python3

import datetime as dt
import xarray as xr
import numpy as np
from scipy.interpolate import RegularGridInterpolator

import matplotlib.pyplot as plt
import cartopy.feature as cfeature
from cmcrameri import cm
import cartopy.crs as ccrs
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from matplotlib.colors import ListedColormap

#### Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window
delta_grille_sst = 0.1 # ° de lon ou lat

#### Date
date = dt.datetime(2024, 7, 18)
annee, mois, jour = date.strftime("%Y"), date.strftime("%m"), date.strftime("%d")
date_str = date.strftime("%Y-%m-%d")

#### Ouverture des fichiers
sst_dir = "/data/pschmode/SST/"
sst_file = sst_dir + annee +"/"+mois+"/sst_"+ annee + "_" + mois + "_" + jour+".nc"
sst_data = xr.open_dataset(sst_file)
sst_data_sel = sst_data.sel(longitude=slice(lon_min - delta_grille_sst, lon_max + delta_grille_sst), latitude=slice(lat_min-delta_grille_sst, lat_max + delta_grille_sst))

sst = np.asarray(sst_data_sel["analysed_sst"][0, ...] - 273.15) # Conversion de K vers °
lon_sst = sst_data_sel["longitude"][...]
lat_sst = sst_data_sel["latitude"][...]
Ny_sst, Nx_sst = len(lat_sst), len(lon_sst)

X_sst, Y_sst = np.meshgrid(lon_sst, lat_sst)
lat_2D_sst, lon_2D_sst = np.deg2rad(Y_sst), np.deg2rad(X_sst)

LCS_dir = "/data/pschmode/FTLE/Ridges_0.2/"
LCS_file = LCS_dir + annee +"/"+mois+"/ridges_"+ annee + mois + jour+ ".nc"
LCS_data = xr.open_dataset(LCS_file)

LCS = LCS_data["ftle_ridges"][...]
lon_LCS = LCS_data["lon"][...]
lat_LCS = LCS_data["lat"][...]
X_LCS, Y_LCS = np.meshgrid(lon_LCS, lat_LCS)

bathy_file = "/proju/lmd-oce/data/Topo/ETOPO2v2c_f4.nc"
bathy_data = xr.open_dataset(bathy_file)
bathy_data_sel = bathy_data.sel(y=slice(lat_min, lat_max), x=slice(lon_min, lon_max))
levels_bathy = np.array([i*500 for i in range(-8,0)])

FTLE_dir = "/data/pschmode/FTLE/"
FTLE_file = FTLE_dir + annee +"/"+mois+"/ftle_"+ annee + mois + jour+ ".nc"
FTLE_data = xr.open_dataset(FTLE_file)

FTLE = FTLE_data["ftle"][...]
lon_FTLE = FTLE_data["lon"][...]
lat_FTLE = FTLE_data["lat"][...]
X_FTLE, Y_FTLE = np.meshgrid(lon_LCS, lat_LCS)

#### Gradient de température
R_earth = 6371 # Rayon de la Terre en kilomètres

dsst_dlat = np.full((Ny_sst, Nx_sst), np.nan)
dsst_dlat[1:-1, :] = (sst[2:, :] - sst[:-2, :]) / (2*np.deg2rad(delta_grille_sst) * R_earth)
dsst_dlat[0, :] = (sst[1, :] - sst[0, :]) / (np.deg2rad(delta_grille_sst) * R_earth)
dsst_dlat[-1, :] = (sst[-1, :] - sst[-2, :]) / (np.deg2rad(delta_grille_sst) * R_earth)

dsst_dlon = np.full((Ny_sst, Nx_sst), np.nan)
dsst_dlon[:, 1:-1] = (sst[:, 2:] - sst[:, :-2]) / (2 * np.deg2rad(delta_grille_sst) * np.sin(lat_2D_sst[:, 1:-1]) * R_earth)
dsst_dlon[:, 0] = (sst[:, 1] - sst[:, 0]) / (np.deg2rad(delta_grille_sst) * np.sin(lat_2D_sst[:, 0]) * R_earth)
dsst_dlon[:, -1] = (sst[:, -1] - sst[:, -2]) / (np.deg2rad(delta_grille_sst) * np.sin(lat_2D_sst[:, -1]) * R_earth)

norm_grad_sst = np.sqrt(dsst_dlat**2 + dsst_dlon**2) #en °C / km

grad_sst_interpole = RegularGridInterpolator((lat_sst, lon_sst), norm_grad_sst, method="linear", bounds_error=False, fill_value=np.nan)


points = np.column_stack([Y_FTLE.ravel(), X_FTLE.ravel()])
grad_values = grad_sst_interpole(points)
grad_array = grad_values.reshape(Y_FTLE.shape)

grad_list = grad_array.ravel().tolist()
ftle_list = FTLE.values.ravel().tolist()


"""
#### Plot
fig = plt.figure(figsize = (10, 6))
ax = plt.axes(projection=ccrs.Mercator())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.ylabel_style = {'size': 8}
gl.xlabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(2)
gl.ylocator = plt.MultipleLocator(2)

# Grad SST
pcm = ax.pcolormesh(X_sst, Y_sst, norm_grad_sst, cmap = cm.batlow, zorder=0, transform=ccrs.PlateCarree(), shading = "auto")
plt.colorbar(pcm, ax=ax, label=r'Gradient de SST (°C·km$^{-1}$)')


# Ajouter des contours
step = 0.02
min_grad, max_grad = np.nanmin(norm_grad_sst), np.nanmax(norm_grad_sst)
min_level = np.floor(min_grad / step) * step
max_level = np.ceil(max_grad / step) * step
levels_grad_sst = np.arange(min_level, max_level + step, step)
ct = ax.contour(X_sst, Y_sst, norm_grad_sst, levels = levels_grad_sst, colors= "lightgray", linewidths = 0.5, zorder = 3, transform = ccrs.PlateCarree())
ax.clabel(ct, ct.levels, fontsize=5, fmt = "%.2f")


# LCS
black_cmap = ListedColormap(["black"])
ftle_ridges = ax.pcolormesh(X_LCS, Y_LCS, LCS, cmap=black_cmap, transform=ccrs.PlateCarree(), zorder=2)


contour_bathy = ax.contour(bathy_data_sel["x"], bathy_data_sel["y"], bathy_data_sel["z"], levels=levels_bathy, colors='black', linewidths=0.3, zorder=1, transform=ccrs.PlateCarree())

# Titre et enregistrement
ax.set_title("Grad(SST) and attractive LCS (0.2) on " + date_str)
plt.savefig("/home/pschmode/FTLE/Figures/grad(sst)_LCS_on_"+ date_str +".png", dpi=200, bbox_inches="tight")

"""

#### 2ème figure
f2 = plt.figure(figsize = (10, 6))
ax2 = plt.axes()

ax2.scatter(grad_list, ftle_list, s=0.5, alpha = 0.3, color = "r")
ax2.set_xlabel(r'Gradient de SST (°C·km$^{-1}$)')
ax2.set_ylabel(r"FTLE backward (10 days) (days$^{-1}$)")

ax2.set_title("FTLE in function of Grad(SST) on " + date_str)
plt.savefig("/home/pschmode/FTLE/Figures/grad(sst)_FTLE_scatter_plot_on_"+ date_str +".png", dpi=200, bbox_inches="tight")


plt.show()
