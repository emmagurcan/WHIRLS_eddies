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


# Définition des dates de début et de fin en fonction des fichiers disponibles (ici de 1993-01-01 à 2025-04-30)
start_date = get_index(datetime(2021, 1, 1))
end_date = get_index(datetime(2021, 1, 12))


for d_index in range(start_date, end_date + 1): # On boucle sur le temps 
    # Initialiser la figure
    figure, ax = plt.subplots(1,1, figsize=(14,6), subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())


    # Selectionner le fichier de la date correspondante
    date = str(get_date(d_index))
    annee, mois, jour = date[:4], date[5:7], date[8:10]
    sst_dir = "/data/pschmode/SST/"
    sst_file = sst_dir + annee+"/"+mois+"/sst_"+ annee + "_" + mois + "_" + jour+".nc"
    sst_ds = xr.open_dataset(sst_file)

    # Selectionner le nom de la variable à tracer (le nom dépnd de si fichier avant 2021 ou pas)
    if int(annee) < 2021:
        var = "sea_surface_temperature"
    else:
        var = "analysed_sst"

    # Selectionner les données sur la zone spatiale d'interet
    sst_ds_sel = sst_ds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_min, lat_max))

    # Convertir de K à °C
    sst_ds_sel = sst_ds_sel - 273.15

    # Tracer les données
    clm = ax.pcolormesh(sst_ds_sel["longitude"], sst_ds_sel["latitude"],sst_ds_sel[var][0].values, cmap=cm.nuuk, shading='auto')
    colorbar = plt.colorbar(clm, ax=ax, orientation='vertical', label='SST (°C)')

    # Ajouter des contours
    min, max = math.floor(np.min(sst_ds_sel[var][0])), math.floor(np.max(sst_ds_sel[var][0])) # min et max de la sst en partie entière
    levels = np.array([i for i in range(min, max)]) # On ajoute 1 contour tous les 1°C
    contour = ax.contour(sst_ds_sel["longitude"], sst_ds_sel["latitude"],sst_ds_sel[var][0].values, levels = levels, colors = 'black', linewidths = 0.5)
    ax.clabel(contour, contour.levels, fontsize=5, fmt = "%.0f")

    # Ajouter des côtes ou un fond si souhaité
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.LAND, facecolor="lightgray")

    # Ajouter une  grille et un titre
    ax.gridlines(draw_labels=True)
    ax.set_title("SST at day " + str(get_date(d_index)), pad = 20)


    # Sauvegarder la figure
    plt.savefig("/home/pschmode/code_py/SST_figures/SST at day " + str(get_date(d_index)))