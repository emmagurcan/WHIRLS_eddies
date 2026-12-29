#!/usr/bin/env python3

import xarray as xr
import datetime as dt
from matplotlib.colors import ListedColormap
import numpy as np
import matplotlib.pyplot as plt
from cmcrameri import cm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.lines as mlines
from code_py.SST_figures.PLOT.util_eddies import *
from code_py.SST_figures.PLOT.util_stats import *

# Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window
extent = [lon_min, lon_max, lat_min, lat_max]
delta_grille = 0.25 # ° de lon ou de lat

## Date
annee, mois, jour = "1993", "01", "12"
date = dt.datetime(int(annee), int(mois), int(jour))
date_str = date.strftime("%Y-%m-%d")
all_week = [(date + dt.timedelta(hours=i)).strftime('%Y-%m-%dT%H:%M:%S') for i in range(24 * 7)]


### Ajout des Ridges de FTLE
ridges_dir = "/data/pschmode/FTLE/Ridges/"
ridges_file = ridges_dir + annee + "/" + mois + "/" + f"ridges_{annee+mois+jour}.nc"
ridges_data = xr.open_dataset(ridges_file)
ridges = ridges_data["ftle_ridges"]

lon_ridges, lat_ridges = np.meshgrid(ridges_data["lon"], ridges_data["lat"]) 

# Créer la figure et l'axe
## Figure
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


black_cmap = ListedColormap(["black"])
im_ftle_ridges = ax.pcolormesh(lon_ridges, lat_ridges, ridges, cmap=black_cmap, transform=ccrs.PlateCarree(), zorder=2)

#### On ajoute les eddies en sur-couche pour chercher une corrélation eddies/FTLE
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
            ax.plot(x_outer, y_outer, color=color,linestyle = '-' ,linewidth=1, zorder = 3, transform=ccrs.PlateCarree())
        if len(p_m_s_atlas.points) >0:
            x_m_s, y_m_s     = zip(*p_m_s_atlas.points)
            ax.plot(x_m_s, y_m_s, color=color,linestyle = '--', linewidth=1, zorder = 3, transform=ccrs.PlateCarree())

# On formate correctement la légende
handle_cyclone = mlines.Line2D([], [], color='royalblue', linestyle='-', label='Cyclone', linewidth=0.7)
handle_anticyclone = mlines.Line2D([], [], color='darkorange', linestyle='-', label='Anticyclone', linewidth=0.7)
handle_outermost = mlines.Line2D([], [], color='black', linestyle='-', label='outermost contour', linewidth=0.7)
handle_maxspeed = mlines.Line2D([], [], color='black', linestyle='--', label='maxspeed contour', linewidth=0.7)

ax.legend(handles=[handle_cyclone, handle_anticyclone, handle_outermost, handle_maxspeed], loc='upper right', fontsize=5, markerscale=0.8, handlelength=2, labelspacing=0.3, borderpad=0.4)
ax.set_title("FTLE ridges (10 days backward) on " + date_str)
plt.savefig("/home/pschmode/FTLE/Figures/Ridges_on_" + date_str + ".png", dpi=200, bbox_inches="tight")
