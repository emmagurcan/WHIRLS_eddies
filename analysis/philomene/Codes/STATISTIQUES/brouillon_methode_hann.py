#!/usr/bin/env python3

import numpy as np
import xarray as xr
from glob import glob
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from cmcrameri import cm
import os
from tqdm import tqdm

################################
##### Étape 0 : Chargement fichiers
################################

print("Étape 0 : recherche des fichiers LHF")

years = list(range(1993, 2019))


files_LHF = []
for y in tqdm(years, desc="Années"):
    base_dir = f"/bdd/SeaFlux-CDR/NASA/{y}/"
    files_LHF.extend(sorted(glob(os.path.join(base_dir, "*.nc4"))))

print(f"{len(files_LHF)} fichiers LHF trouvés")

################################
##### Ouverture dataset
################################

print("Ouverture du dataset LHF (xarray)...")
data_LHF = xr.open_mfdataset(files_LHF, combine="by_coords")
print("Dataset LHF chargé")

LHF = data_LHF["lhf"].values
Nt, Ny, Nx = np.shape(LHF)

dt, dy, dx = 1/24, 1/25, 1/25


################################
#### Étape 1 : Filtrage temporel
################################

print("Étape 1 : filtrage temporel (FFT 1D)")

low_period = 90
high_period = 7

low_freq = 1 / low_period
high_freq = 1 / high_period

LHF_fft_coef = np.fft.rfft(LHF, axis=0)
LHF_fft_freq = np.fft.rfftfreq(Nt, d=dt)

mask_temporel = (LHF_fft_freq >= low_freq) & (LHF_fft_freq <= high_freq)

LHF_fft_coef_filtered = LHF_fft_coef.copy()
LHF_fft_coef_filtered[~mask_temporel, :, :] = 0

print("Filtrage temporel OK")

hann_time_window = np.hanning(LHF_fft_coef_filtered.shape[0])
LHF_time_filtered = np.fft.irfft(
    LHF_fft_coef_filtered * hann_time_window[:, None, None],
    n=Nt,
    axis=0
)

print("Reconstruction temporelle OK")


################################
#### Étape 2 : Suppression des tourbillons
################################

print("Étape 2 : masquage des eddies")

files_eddies = sorted(glob(
    "/data/pschmode/MASK_EDDIES/resolution_0.25/outermost_contour_all_Agulhas_region_*.nc"
))

data_eddies = xr.open_mfdataset(files_eddies, combine="by_coords")

mask_out = data_eddies["mask_out"]

lat_mask = mask_out.lat
lon_mask = mask_out.lon
time_mask = mask_out.time

print("interpolation sur grille eddies...")
LHF_time_filtered_interp = LHF_time_filtered.interp(
    time=time_mask,
    lat=lat_mask,
    lon=lon_mask
)

print("interpolation OK")

LHF_out_eddies = LHF_time_filtered_interp * mask_out
print("masquage eddies OK")


################################
#### Étape 3 : Filtrage spatial
################################

print("Étape 3 : filtrage spatial (FFT 2D)")

longueur_onde = 600  # km
nb_onde = 1 / longueur_onde

LHF_fft_coef_spatial = np.fft.fft2(LHF_out_eddies)

LHF_fft_freq_Y = np.fft.fftfreq(Ny, d=dy)
LHF_fft_freq_X = np.fft.fftfreq(Nx, d=dx)

KY, KX = np.meshgrid(LHF_fft_freq_Y, LHF_fft_freq_X, indexing="xy")
K = np.sqrt(KX**2 + KY**2)

mask_spatial = (K >= nb_onde)

LHF_fft_coef_spatial_filtered = LHF_fft_coef_spatial * mask_spatial

print("masque spatial appliqué")

hann_spatial_window_Y = np.hanning(LHF_fft_coef_spatial_filtered.shape[1])
hann_spatial_window_X = np.hanning(LHF_fft_coef_spatial_filtered.shape[2])
hann_spatial_window = np.outer(hann_spatial_window_Y, hann_spatial_window_X)

LHF_spatial_filtered = np.fft.ifft2(
    LHF_fft_coef_spatial_filtered * hann_spatial_window
).real

print("reconstruction spatiale OK")


################################
#### Étape 4 : Champ final
################################

print("Étape 4 : construction champ final")

LHF_final_filtered = LHF_time_filtered_interp - LHF_spatial_filtered

print("champ final prêt")


################################
#### Figure
################################

print("Génération figure")

fig = plt.figure()
ax = plt.axes(projection=ccrs.PlateCarree())

ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

X, Y = np.meshgrid(lon_mask, lat_mask)

pcm = ax.pcolormesh(
    X, Y,
    LHF_final_filtered[0, ...],
    cmap=cm.batlow,
    zorder=1,
    shading="auto"
)

gl = ax.gridlines(draw_labels=True, linewidth=0.5, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': 8}
gl.ylabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(2)
gl.ylocator = plt.MultipleLocator(2)

plt.colorbar(pcm, ax=ax, label=r'LHF (W.m$^{-2}$)')
plt.title("LHF avec filtrage temporel + spatial")

output_path = "/home/pschmode/Figures/STATISTIQUES_figures/LHF_filtre_Hann.png"
plt.savefig(output_path, dpi=200, bbox_inches="tight")

print(f"figure sauvegardée : {output_path}")
