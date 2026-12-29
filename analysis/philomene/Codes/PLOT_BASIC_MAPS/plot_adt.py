#!/usr/bin/env python3

from util_stats import *  # fichier à avoir dans le même répertoire
import cartopy.feature as cfeature
import cartopy.crs as ccrs
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
from cmcrameri import cm # Pour cmap de Fabio Crameri (avoir préalablement fait pip install cmcrameri)
import math

# Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window


# Définition des dates de début et de fin en fonction des fichiers disponibles (ici de 1993-01-01 à 2024-12-31)
start_date = get_index(datetime(1993, 1, 1))
end_date = get_index(datetime(1993, 1, 10))


for d_index in range(start_date, end_date + 1): # On boucle sur le temps

    # Initialiser la figure
    figure, ax = plt.subplots(1,1, figsize=(14,6), subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())


    # Selectionner le fichier de la date correspondante
    adt_dir = "/proju/lmd-oce/data/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411"
    adt_file = get_sat_file_path(adt_dir, d_index) # fonction dans util.stats.py
    adt_ds = xr.open_dataset(adt_file)

    # Selectionner la zone spatiale d'interet
    adt_ds_sel = adt_ds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_min, lat_max))

    # Tracer les données
    clm = ax.pcolormesh(adt_ds_sel["longitude"], adt_ds_sel["latitude"],adt_ds_sel["adt"][0].values, cmap=cm.nuuk, shading='auto')
    colorbar = plt.colorbar(clm, ax=ax, orientation='vertical', label='ADT (m)')

    # Ajouter des contours
    min, max = math.floor(np.min(adt_ds_sel["adt"][0]) * 10) * 10, math.floor(np.max(adt_ds_sel["adt"][0]) * 10) *10 # min et max de l'adt en cm (à 10 cm près)
    levels = np.array([i/10 for i in range(min, max)]) # On ajoute 1 contour tous les 10 cm
    contour = ax.contour(adt_ds_sel["longitude"], adt_ds_sel["latitude"],adt_ds_sel["adt"][0].values, levels = levels, colors = 'black', linewidths = 0.5)
    ax.clabel(contour, contour.levels, fontsize=5, fmt = "%.1f")

    # Ajouter des côtes ou un fond si souhaité
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.LAND, facecolor="lightgray")

    # Ajouter une  grille et un titre
    ax.gridlines(draw_labels=True)
    ax.set_title("ADT at day " + str(get_date(d_index)), pad = 20)


    # Sauvegarder la figure
    plt.savefig("/home/pschmode/code_py/ADT_figures/ADT at day " + str(get_date(d_index)))
