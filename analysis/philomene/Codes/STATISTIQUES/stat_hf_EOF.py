#!/usr/bin/env python3

import xarray as xr
import numpy as np
import datetime as dt

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from cmcrameri import cm

# Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window

hf_file = "/data/pschmode/ERA5/slhf_week_power_all_time_ERA5_Agulhas.nc"
hf_data = xr.open_dataset(hf_file)

hf = hf_data["slhf"]

hf_lon = hf_data["longitude"]
hf_lat = hf_data["latitude"]
hf_Nt, hf_Ny, hf_Nx = np.shape(hf)

hf_X, hf_Y = np.meshgrid(hf_lon, hf_lat)

hf_lat_2D =  np.tile(hf_lat, (hf_Nx, 1)).T
hf_lat_3D = np.tile(hf_lat_2D, (hf_Nt, 1, 1))

hf_mean = np.mean(hf, axis = 0)
hf_anomalie = hf - hf_mean # ou -hf_mean_3D

hf_weight_3D = np.sqrt(np.cos(np.deg2rad(hf_lat_3D)))
hf_weight_2D = np.sqrt(np.cos(np.deg2rad(hf_lat_2D)))

hf_reshape = np.asarray((hf_anomalie * hf_weight_3D)).reshape(hf_Nt, hf_Ny * hf_Nx)
hf_cov = np.dot(hf_reshape.T, hf_reshape) / (hf_Nt - 1)

hf_eigenvalues, hf_eigenvectors = np.linalg.eigh(hf_cov)
hf_idx = np.argsort(hf_eigenvalues, axis = 0)[::-1]
hf_eigenvalues = hf_eigenvalues[hf_idx] # Valeurs propres triées par ordre décroissant

hf_eigenvectors = hf_eigenvectors[:, hf_idx] # vecteurs propres associés aux valeurs propres triées par ordre décroissant

hf_EOF1 = hf_eigenvectors[:, 0].reshape(hf_Ny, hf_Nx) / hf_weight_2D # Correspond au vecteur propre de la plus grande valeur propre
hf_EOF2 = hf_eigenvectors[:, 1].reshape(hf_Ny, hf_Nx)/ hf_weight_2D

end_egv = 50

f0 = plt.figure(figsize = (15, 11))
ax0 = plt.axes(projection=ccrs.PlateCarree())
ax0.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=5)
ax0.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=5)
ax0.add_feature(cfeature.LAND, facecolor="lightgray", zorder=4)

# On ajoute une grille de lecture des longitudes et latitudes
gl = ax0.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.ylabel_style = {'size': 8}
gl.xlabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(2)
gl.ylocator = plt.MultipleLocator(2)

pcm0 = ax0.pcolormesh(hf_X, hf_Y, hf_mean, shading="auto", cmap=cm.batlow_r, zorder=1)


# On ajoute la colorbar et le titre
plt.colorbar(pcm0, ax=ax0, label=r'slhf moyenne (en W·m$^{-2}$)')
plt.title("SLHF week power - Moyenne entre 1993 et 2024")
plt.savefig("/home/pschmode/code_py/ERA5_figures/SLHF_week_power_Mean_1993_2024.png")



f1 = plt.figure(figsize = (15, 11))
ax1 = plt.axes()
ax1.scatter([i for i in range(1, len(hf_eigenvalues[:end_egv ]) + 1)], (100 * hf_eigenvalues[:end_egv ]) / np.sum(hf_eigenvalues), s=5, color = "r")
ax1.set_xlabel(r'Indice de la valeur propre')
ax1.set_ylabel(r"Valeur propre normalisée par la somme des valeurs propres (%)")
plt.title("SLHF week power - Eigenvalue spectrum pour les " + str(end_egv) + " premières valeurs propres")
plt.savefig("/home/pschmode/code_py/ERA5_figures/SLHF_week_power_EOF_spectrum.png")

f3 = plt.figure(figsize = (15, 11))
ax3 = plt.axes(projection=ccrs.PlateCarree())
ax3.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=3)
ax3.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=5)
ax3.add_feature(cfeature.LAND, facecolor="lightgray", zorder=4)

# On ajoute une grille de lecture des longitudes et latitudes
gl = ax3.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.ylabel_style = {'size': 8}
gl.xlabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(2)
gl.ylocator = plt.MultipleLocator(2)

pcm3 = ax3.pcolormesh(hf_X, hf_Y, hf_EOF1, shading="auto", cmap=cm.batlow_r, zorder=1)


# On ajoute la colorbar et le titre
plt.colorbar(pcm3, ax=ax3, label=r'Anomalie de slhf (en W·m$^{-2}$)')
plt.title("SLHF week power - EOF1")
plt.savefig("/home/pschmode/code_py/ERA5_figures/SLHF_week_power_EOF1.png")

f5 = plt.figure(figsize = (15, 11))
ax5 = plt.axes(projection=ccrs.PlateCarree())
ax5.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=5)
ax5.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=5)
ax5.add_feature(cfeature.LAND, facecolor="lightgray", zorder=4)

# On ajoute une grille de lecture des longitudes et latitudes
gl = ax5.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.ylabel_style = {'size': 8}
gl.xlabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(2)
gl.ylocator = plt.MultipleLocator(2)

pcm5 = ax5.pcolormesh(hf_X, hf_Y, hf_EOF2, shading="auto", cmap=cm.batlow_r, zorder=1)


# On ajoute la colorbar et le titre
plt.colorbar(pcm5, ax=ax5, label=r'Anomalie de slhf (en W·m$^{-2}$)')
plt.title("SLHF week power - EOF2")
plt.savefig("/home/pschmode/code_py/ERA5_figures/SLHF_week_power_EOF2.png")

plt.show()