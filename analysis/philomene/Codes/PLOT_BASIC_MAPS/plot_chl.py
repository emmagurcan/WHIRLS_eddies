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
from matplotlib.colors import LogNorm

# Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window


# Définition des dates de début et de fin en fonction des fichiers disponibles (ici de 2021-01-01 à 2025-04-30)
start_date = get_index(datetime(2021, 1, 1))
end_date = get_index(datetime(2021, 12, 31))


for d_index in range(start_date, end_date + 1): # On boucle sur le temps 
    # Initialiser la figure
    figure, ax = plt.subplots(1,1, figsize=(14,6), subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())


    # Selectionner le fichier de la date correspondante
    date = str(get_date(d_index))
    annee, mois, jour = date[:4], date[5:7], date[8:10]
    chl_dir = "/data/pschmode/CHL/"
    chl_file = chl_dir + annee+"/"+mois+"/chl_"+ annee + "_" + mois + "_" + jour+".nc"
    chl_ds = xr.open_dataset(chl_file)

    # Selectionner le nom de la variable à tracer
    var = "CHL"

    # Selectionner les données sur la zone spatiale d'interet
    chl_ds_sel = chl_ds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_min, lat_max))

    # Tracer les données
    min, max = np.min(chl_ds_sel[var][0]), np.max(chl_ds_sel[var][0]) # min et max de la chl
    clm = ax.pcolormesh(chl_ds_sel["longitude"], chl_ds_sel["latitude"],chl_ds_sel[var][0].values, cmap=cm.batlow, shading='auto', norm=LogNorm(vmin = min, vmax = max)) #ajouter norm=LogNorm(vmin = min, vmax = max) pour être en échelle log
    colorbar = plt.colorbar(clm, ax=ax, orientation='vertical', label=r'CHL (mg/m$^3$)')

    # Ajouter des contours
    min_int, max_int = math.floor(np.min(chl_ds_sel[var][0])), math.floor(np.max(chl_ds_sel[var][0])) # min et max de la chl en partie entière
    levels = np.array([i for i in range(min_int, max_int)]) # On ajoute 1 contour tous les 
    contour = ax.contour(chl_ds_sel["longitude"], chl_ds_sel["latitude"],chl_ds_sel[var][0].values, levels = levels, colors = 'black', linewidths = 0.5)
    ax.clabel(contour, contour.levels, fontsize=5, fmt = "%.0f")

    # Ajouter des côtes ou un fond si souhaité
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.LAND, facecolor="lightgray")

    # Ajouter une  grille et un titre
    ax.gridlines(draw_labels=True)
    ax.set_title("CHL at day " + str(get_date(d_index)), pad = 20)


    # Sauvegarder la figure
    plt.savefig("/home/pschmode/code_py/CHL_figures/CHL at day " + str(get_date(d_index)))