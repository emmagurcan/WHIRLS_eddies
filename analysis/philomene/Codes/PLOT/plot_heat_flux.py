#!/usr/bin/env python3

import numpy as np
import datetime as dt
import xarray as xr
import matplotlib.pyplot as plt
from cmcrameri import cm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from code_py.SST_figures.PLOT.util_eddies import *
from code_py.SST_figures.PLOT.util_stats import *
import matplotlib.lines as mlines

## Choix si Chaleur latente ou sensible

var = "slhf" # Chaleur latente
#var = "sshf" # Chaleur sensible
long_name = {'slhf' : "surface latent hf", "sshf" : "surface sensible hf"}

# Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window
extent_hf = [lon_min, lon_max, lat_min, lat_max]
delta_grille = 0.25 # ° de lon ou de lat

## Date
annee, mois, jour = "1993", "07", "15"
date = dt.datetime(int(annee), int(mois), int(jour))
date_str = date.strftime("%Y-%m-%d")
all_day = [(date + dt.timedelta(hours=i)).strftime('%Y-%m-%dT%H:%M:%S') for i in range(24)]


## Importation des données annuelles
hf_dir = "/data/pschmode/ERA5/"
hf_file = hf_dir + var + "_" + annee + "_ERA5.nc"
hf_data = xr.open_dataset(hf_file)

hf = hf_data
hf_sel = hf.sel(time=all_day, longitude=slice(lon_min, lon_max + delta_grille), latitude=slice(lat_max + delta_grille, lat_min)) # On rajoute delta_grille parce que slice ne prend pas la dernière valeur en compte, donc si on veut étendre jusqu'à lon_max il faut aller chercher a valeur au dessus de lon_max dans la grille
hf_m = hf_sel[var].mean(dim="time") * 1e-3 # Conversion de J/m2 à kJ/m2
hf_mean = hf_sel[var].mean(dim="time") * 1e-3 # Conversion de J/m2 à kJ/m2


# Créer la figure et l'axe
## Figure
fig = plt.figure(figsize = (10, 6))
ax = plt.axes(projection=ccrs.Mercator())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

# On trace le FTLE sur la carte
X, Y = np.meshgrid(hf_sel["longitude"], hf_sel["latitude"]) 
min_hf, max_hf = float(np.min(hf_mean)), float(np.max(hf_mean))
min_level = min(min_hf, -max_hf)  # S'assurer que les niveaux sont symétriques autour de 0
max_level = max(max_hf, -min_hf)
levels_hf = np.linspace(min_level, max_level, 21)
levels_hf = np.round(levels_hf, -1)  # Arrondir les niveaux au dixième

#pcm = ax.contourf(X, Y, hf_mean, transform=ccrs.PlateCarree(), cmap=cm.vanimo, zorder=1, levels = levels_hf, extent = extent_hf)
pcm = ax.pcolormesh(X, Y, hf_mean, transform=ccrs.PlateCarree(), cmap=cm.glasgow_r, zorder=1)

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
cbar = plt.colorbar(pcm, ax=ax, label= var + r' (kJ m$^{-2}$)')


## On ajoute les eddies
eddies_dir = "/data/mwemaere/filtered_eddies/"  # Là où se trouvent les fichiers de données sur les eddies
eddies_atlas = util_eddies.SHPC_class(eddies_dir)

eddies_type = [("Anticyclones", "darkorange"), ("Cyclones", "royalblue")]

for eddies in eddies_type:
    orientation, color = eddies

    i_slice, ishape_list = select_ishapes(get_index(date), eddies_atlas, orientation=orientation, window = window) # On récupère les eddies correspondant à la dernière date de la période de calcul du FTLE


    reader_extr_atlas = eddies_atlas.get_reader(i_slice, orientation, layer="extremum")   # centres des tourbillons
    reader_outer_atlas = eddies_atlas.get_reader(i_slice, orientation, layer="outermost_contour")   # contours externes des tourbillons
    reader_m_s_atlas = eddies_atlas.get_reader(i_slice, orientation, layer="max_speed_contour")   # contours de vitesse maximale des tourbillons

    for ishape_id in ishape_list:
        p_extr_atlas = reader_extr_atlas.shape(ishape_id)
        p_outer_atlas = reader_outer_atlas.shape(ishape_id)
        p_m_s_atlas = reader_m_s_atlas.shape(ishape_id)

        if len(p_extr_atlas.points) >0:
            x_center, y_center = zip(*p_extr_atlas.points)
            ax.plot(x_center, y_center, color = color, marker = "o", zorder = 4, transform=ccrs.PlateCarree(), markersize=1.5)
        if len(p_outer_atlas.points) >0:
            x_outer, y_outer = zip(*p_outer_atlas.points)
            ax.plot(x_outer, y_outer, color=color,linestyle = '-' ,linewidth=0.8, zorder = 4, transform=ccrs.PlateCarree())
        if len(p_m_s_atlas.points) >0:
            x_m_s, y_m_s     = zip(*p_m_s_atlas.points)
            ax.plot(x_m_s, y_m_s, color=color,linestyle = '--', linewidth=0.8, zorder = 4, transform=ccrs.PlateCarree())

# On formate correctement la légende
handle_cyclone = mlines.Line2D([], [], color='royalblue', linestyle='-', label='Cyclone', linewidth=0.7)
handle_anticyclone = mlines.Line2D([], [], color='darkorange', linestyle='-', label='Anticyclone', linewidth=0.7)
handle_outermost = mlines.Line2D([], [], color='black', linestyle='-', label='outermost contour', linewidth=0.7)
handle_maxspeed = mlines.Line2D([], [], color='black', linestyle='--', label='maxspeed contour', linewidth=0.7)

# Plot la légende
ax.legend(handles=[handle_cyclone, handle_anticyclone, handle_outermost, handle_maxspeed], loc='upper right', fontsize=5, markerscale=0.8, handlelength=2, labelspacing=0.3, borderpad=0.4)


ax.set_title("Eddies and " + long_name[var] + " daily mean on " + date_str)
plt.savefig("/home/pschmode/FTLE/Figures/Eddies_and_" + var + "_map_on_" + date_str + ".png", dpi=200, bbox_inches="tight")


