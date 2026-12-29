#!/usr/bin/env python3
"""
import xarray as xr
import numpy as np
import datetime as dt

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

# Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window

ftle_file = "/data/pschmode/FTLE/ftle_all_time.nc"
ftle_data = xr.open_dataset(ftle_file)

ftle = ftle_data["ftle"]

ftle_lon = ftle_data["lon"]
ftle_lat = ftle_data["lat"]
ftle_Nt, ftle_Ny, ftle_Nx = np.shape(ftle)

ftle_X, ftle_Y = np.meshgrid(ftle_lon, ftle_lat)

ftle_lat_2D =  np.tile(ftle_lat, (ftle_Nx, 1)).T
ftle_lat_3D = np.tile(ftle_lat_2D, (ftle_Nt, 1, 1))

ftle_mean = np.mean(ftle, axis = 0)
ftle_mean_3D = np.tile(ftle_mean, (ftle_Nt, 1, 1))
ftle_anomalie = ftle - ftle_mean # ou - ftle_mean_3D

ftle_weight_3D = np.sqrt(np.cos(np.deg2rad(ftle_lat_3D)))
ftle_weight_2D = np.sqrt(np.cos(np.deg2rad(ftle_lat_2D)))

ftle_reshape = np.asarray((ftle_anomalie * ftle_weight_3D)).reshape(ftle_Nt, ftle_Ny * ftle_Nx)

ftle_cov = np.dot(ftle_reshape.T, ftle_reshape) / (ftle_Nt - 1)

ftle_eigenvalues, ftle_eigenvectors = np.linalg.eigh(ftle_cov)

ftle_idx = np.argsort(ftle_eigenvalues, axis = 0)[::-1]
ftle_eigenvalues = ftle_eigenvalues[ftle_idx] # Valeurs propres triées par ordre décroissant

ftle_eigenvectors = ftle_eigenvectors[:, ftle_idx] # vecteurs propres associés aux valeurs propres triées par ordre décroissant

ftle_EOF1 = ftle_eigenvectors[:, 0].reshape(ftle_Ny, ftle_Nx) / ftle_weight_2D # Correspond au vecteur propre de la plus grande valeur propre
ftle_EOF2 = ftle_eigenvectors[:, 1].reshape(ftle_Ny, ftle_Nx)/ ftle_weight_2D

end_egv = 50
f2 = plt.figure(figsize = (15, 11))
ax2 = plt.axes()
ax2.scatter([i for i in range(1, len(ftle_eigenvalues[:end_egv ]) + 1)], (100 * ftle_eigenvalues[:end_egv ]) / np.sum(ftle_eigenvalues), s=5, color = "r")
ax2.set_xlabel(r'Indice de la valeur propre')
ax2.set_ylabel(r"Valeur propre normalisée par la somme des valeurs propres (%)")
plt.title("FTLE - Eigenvalue spectrum pour les " + str(end_egv) + " premières valeurs propres")
plt.savefig("/home/pschmode/FTLE/Figures/FTLE_EOF_spectrum.png")

f4 = plt.figure(figsize = (15, 11))
ax4 = plt.axes(projection=ccrs.PlateCarree())
ax4.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax4.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=5)

# On ajoute une grille de lecture des longitudes et latitudes
gl = ax4.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.ylabel_style = {'size': 8}
gl.xlabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(10)
gl.ylocator = plt.MultipleLocator(10)

pcm4 = ax4.pcolormesh(ftle_X, ftle_Y, ftle_EOF1, shading="auto", cmap="Spectral_r", zorder=1)


# On ajoute la colorbar et le titre
plt.colorbar(pcm4, ax=ax4, label=r'Anomalie de FTLE (en days$^{-1}$)')
plt.title("FTLE - EOF1")
plt.savefig("/home/pschmode/FTLE/Figures/FTLE_EOF1.png")

"""

import xarray as xr
import numpy as np
import dask.array as da
import dask
dask.config.set(scheduler="threads")  # multi-thread safe pour le calcul

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

window = [5.69, -44.52, 28.22, -31.35]
lon_min, lat_min, lon_max, lat_max = window

ftle_file = "/data/pschmode/FTLE/ftle_all_time.nc"

# 1. Ouvrir le fichier avec des chunks sûrs
ftle_data = xr.open_dataset(ftle_file, chunks={'time': 10, 'lat': 50, 'lon': 50})
ftle = ftle_data["ftle"]

ftle_lon = ftle_data["lon"]
ftle_lat = ftle_data["lat"]
ftle_Nt, ftle_Ny, ftle_Nx = ftle.shape
print(ftle_Nt, ftle_Ny, ftle_Nx)

# 2. Coordonnées et poids
ftle_X, ftle_Y = np.meshgrid(ftle_lon, ftle_lat)
ftle_weight_2D = np.sqrt(np.cos(np.deg2rad(ftle_lat)))

# 3. Moyenne temporelle et anomalies
ftle_mean = ftle.mean(dim='time')
ftle_anomalie = ftle - ftle_mean

# 4. Appliquer le poids
ftle_anomalie_weighted = ftle_anomalie * ftle_weight_2D

# 5. Reshape pour SVD (time x space)
ftle_reshape = ftle_anomalie_weighted.stack(space=('lat','lon'))

# 6. Calcul des EOF via SVD sur Dask
ftle_reshape_dask = ftle_reshape.data  # Dask array
U, S, VT = da.linalg.svd_compressed(ftle_reshape_dask, k=50)  # k premières EOF

# 7. Eigenvalues et eigenvectors
ftle_eigenvalues = (S**2) / (ftle_Nt - 1)
ftle_eigenvectors = VT.T  # chaque colonne = EOF

# 8. Tri décroissant (SVD est déjà trié)
end_egv = 50
ftle_eigenvalues = ftle_eigenvalues.compute()
ftle_eigenvectors = ftle_eigenvectors[:, :end_egv].compute()

# 9. Reconstruction EOFs
ftle_EOF1 = ftle_eigenvectors[:, 0].reshape(ftle_Ny, ftle_Nx) / ftle_weight_2D
ftle_EOF2 = ftle_eigenvectors[:, 1].reshape(ftle_Ny, ftle_Nx) / ftle_weight_2D

# 10. Graphiques
f2 = plt.figure(figsize=(15, 11))
ax2 = plt.axes()
ax2.scatter(np.arange(1, end_egv+1), 100 * ftle_eigenvalues[:end_egv] / np.sum(ftle_eigenvalues), s=5, color="r")
ax2.set_xlabel('Indice de la valeur propre')
ax2.set_ylabel('Valeur propre normalisée (%)')
plt.title(f"FTLE - Eigenvalue spectrum pour les {end_egv} premières valeurs propres")
plt.savefig("/home/pschmode/FTLE/Figures/FTLE_EOF_spectrum.png")

f4 = plt.figure(figsize=(15, 11))
ax4 = plt.axes(projection=ccrs.PlateCarree())
ax4.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax4.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=5)
gl = ax4.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.ylabel_style = {'size': 8}
gl.xlabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(10)
gl.ylocator = plt.MultipleLocator(10)
pcm4 = ax4.pcolormesh(ftle_X, ftle_Y, ftle_EOF1, shading="auto", cmap="Spectral_r", zorder=1)
plt.colorbar(pcm4, ax=ax4, label='Anomalie de FTLE (en days$^{-1}$)')
plt.title("FTLE - EOF1")
plt.savefig("/home/pschmode/FTLE/Figures/FTLE_EOF1.png")

plt.show()