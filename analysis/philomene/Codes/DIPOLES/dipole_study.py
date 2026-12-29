from shapely.geometry import shape, mapping
import numpy as np  
from datetime import datetime, timedelta, date
import xarray as xr
from skimage.draw import line
from geopy.distance import geodesic
from itertools import combinations
import pandas as pd

from cartopy.mpl import geoaxes
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import matplotlib
import cartopy.feature as cfeature
import matplotlib.lines as mlines
from cmcrameri import cm
from tqdm import tqdm
from matplotlib.colors import ListedColormap

def get_date(d_index, base_date=datetime(1950, 1, 1)):
    """
    Convertit un index de jour en une date.
    Args:
        d_index (int): index du jour
        base_date (datetime, optional): date correspondant à l'index 0. Par défaut 1950-01-01.
    """
    return base_date + timedelta(days=d_index)

"""
""" 

Dataframe structure : df_dipoles = pd.DataFrame({"id" : [index1,index2] of eddy pair, "day" : day of detection, "center" : max vel 
position between eddies centers, "r1" : eddy1 radius, "r2" : eddy2 radius, "dist" : distance between eddies, "max_vel" : max vel 
value at dipole center})

A dipole is defined by the unique index pair of two eddies, and can exist for multiple days. It can also have multiple lifetimes, 
as one dipole can be detected for a given period, then say it's condition of existence isn't met for some time even if the eddies 
still exist, and it can be detected  later if they start interacting again. In the following code, the max lifetime is computed 
for each dipole, and the resulting distribution is displayed.

"""

df_dipoles = pd.read_parquet("/home/pschmode/archive_philomene/dipoles_Cape_Basin_2010to2024_new.parquet")

unique_dipole_ids = df_dipoles['id'].apply(tuple).unique()

lifetimes=[]
lim=5 # a tolerance threshold when computing a dipole's lifetime, if it is not detected for more than <lim> days, the lifetime is over

for id in tqdm(unique_dipole_ids):
    df_id = df_dipoles[df_dipoles["id"].apply(tuple) == id]
    #df_id = df_dipoles_july[df_dipoles_july["id"].apply(tuple) == id]
    days = df_id['day'].tolist()
    days.sort()
    
    d=min(days)
    lifespan=max(days)-min(days)
    lifetime=1
    for day in days[1:]:
        diff=day-d # the duration between two consecutive detection days
        if diff<lim:
            lifetime+=diff # if two consecutive detection days are espaced by less than lim, the lifetime is increased 
        else:
            if lifetime>1:
                lifetimes.append(lifetime) # else, the current lifetime is considered ended, and reset to 1
            lifetime=1
        d=day
    if lifetime>1:
        lifetimes.append(lifetime) # we care for lifetimes > 1 day

fig, ax1 = plt.subplots(1, 1, figsize=(16, 8))
ax1.hist(lifetimes, bins=np.arange(2, 80, 1))
plt.xlim(xmin=1, xmax = 60)
plt.title("Average distribution of dipoles lifetimes from 2010 to 2024")
plt.xlabel('Lifetime (days)', fontsize=14)
plt.ylabel('Mean number of occurences', fontsize=14)
y_vals = ax1.get_yticks()
ax1.set_yticklabels(['{:3.0f}'.format(x /15) for x in y_vals])
plt.tight_layout()
plt.show()
"""

#!/usr/bin/env python3

import xarray as xr
import datetime as dt
from util_stats import * # à avoir dans le même répertoire que le code
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import numpy as np
import warnings
from cmcrameri import cm # Pour cmap de Fabio Crameri (avoir préalablement fait pip install cmcrameri ou conda install -c conda-forge cmcrameri)
import matplotlib.lines as mlines

warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    module="shapely"
)
# ---------------------- Paramètres spatiaux et temporels ----------------------
window = [5.69, -44.52, 28.22, -31.35]
lon_min, lat_min, lon_max, lat_max = window

annee, mois, jour = "2015", "06", "21"
day_str = annee + mois + jour
date = get_index(dt.datetime(int(annee), int(mois), int(jour)))

# ---------------------- Préchargement FTLE et ridges ----------------------
ftle_dir = "/data/pschmode/FTLE/"

ftle_file = ftle_dir + annee + "/" + mois + "/" + f"ftle_{day_str}.nc"
ftle_data = xr.open_dataset(ftle_file)

lon_list, lat_list = ftle_data["lon"], ftle_data["lat"]
ftle = ftle_data["ftle"]

ftle_data.close()



day_to_filter = get_index(dt.datetime(int(annee), int(mois), int(jour)))
centers_for_day = df_dipoles[df_dipoles['day'] == day_to_filter]['center']

#### Plot des FTLE sur une carte ####

# Initialisation de la figure
fig = plt.figure(figsize=(10, 6))
ax = plt.axes(projection=ccrs.Mercator())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=1, zorder=4)

# On met en place une grille 
X, Y = np.meshgrid(lon_list, lat_list)  # lon/lat grid
Z = np.asarray(ftle)                   # FTLE values

# On calcule le min et le max du FTLE
min_ftle, max_ftle = np.min(Z), np.max(Z)

# On trace le FTLE sur la carte
pcm = ax.pcolormesh(X, Y, Z, transform=ccrs.PlateCarree(), cmap=cm.batlow, zorder=1, shading="auto", vmin=0, vmax=max_ftle)

# On ajoute une grille de lecture des longitudes et latitudes
gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=1, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.ylabel_style = {'size': 8}
gl.xlabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(2)
gl.ylocator = plt.MultipleLocator(2)

# On ajoute la colorbar des FTLE
plt.colorbar(pcm, ax=ax, label=r'FTLE (days$^{-1}$)')


#On ajoute les dipoles
for coords in centers_for_day:
    lat, lon = coords
    ax.plot(lon, lat, marker='o', color='red', markersize=5, transform=ccrs.PlateCarree(), zorder = 5)


#### On ajoute les eddies en sur-couche pour chercher une corrélation eddies/FTLE
eddies_dir = "/data/mwemaere/filtered_eddies/"  # Là où se trouvent les fichiers de données sur les eddies
eddies_atlas = util_eddies.SHPC_class(eddies_dir)

eddies_type = [("Anticyclones", "yellow"), ("Cyclones", "white")]

for eddies in eddies_type:
    orientation, color = eddies

    i_slice, ishape_list = select_ishapes(date, eddies_atlas, orientation=orientation, window = window) # On récupère les eddies correspondant à la dernière date de la période de calcul du FTLE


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
            ax.plot(x_outer, y_outer, color=color,linestyle = '-' ,linewidth=1, zorder = 4, transform=ccrs.PlateCarree())
        if len(p_m_s_atlas.points) >0:
            x_m_s, y_m_s     = zip(*p_m_s_atlas.points)
            ax.plot(x_m_s, y_m_s, color=color,linestyle = '--', linewidth=1, zorder = 4, transform=ccrs.PlateCarree())

# On formate correctement la légende
handle_cyclone = mlines.Line2D([], [], color='white', linestyle='-', label='Cyclone', linewidth=2)
handle_anticyclone = mlines.Line2D([], [], color='yellow', linestyle='-', label='Anticyclone', linewidth=2)
handle_outermost = mlines.Line2D([], [], color='black', linestyle='-', label='outermost contour', linewidth=2)
handle_maxspeed = mlines.Line2D([], [], color='black', linestyle='--', label='maxspeed contour', linewidth=2)

# Plot la légende
ax.legend(handles=[handle_cyclone, handle_anticyclone, handle_outermost, handle_maxspeed], loc='upper right', fontsize=10, markerscale=1.5, handlelength=6, labelspacing=0.6, borderpad=0.4)

# On ajoute un titre
ax.set_title("FTLE backward (10 days) on  " + jour + "-" + mois + "-" + annee)

# ---------------------- Préchargement FTLE et ridges ----------------------
ftle_dir = "/data/pschmode/FTLE/Ridges_0.5/"

ftle_file = ftle_dir + annee + "/" + mois + "/" + f"ridges_{day_str}.nc"
ftle_data = xr.open_dataset(ftle_file)

lon_list, lat_list = ftle_data["lon"], ftle_data["lat"]
ftle = ftle_data["ftle_ridges"]

ftle_data.close()


#### Plot des FTLE sur une carte ####

# Initialisation de la figure
fig = plt.figure(figsize=(10, 6))
ax = plt.axes(projection=ccrs.Mercator())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=1, zorder=4)

# On met en place une grille 
X, Y = np.meshgrid(lon_list, lat_list)  # lon/lat grid
Z = np.asarray(ftle)                   # FTLE values

# On calcule le min et le max du FTLE

black_cmap = ListedColormap(["black"])
# On trace le FTLE sur la carte
pcm = ax.pcolormesh(X, Y, Z, transform=ccrs.PlateCarree(), cmap=black_cmap, zorder=1, shading="auto")

# On ajoute une grille de lecture des longitudes et latitudes
gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=1, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.ylabel_style = {'size': 8}
gl.xlabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(2)
gl.ylocator = plt.MultipleLocator(2)

# On ajoute un titre
ax.set_title("Ridges from FTLE backward (10 days) on " + jour + "-" + mois + "-" + annee)

#On ajoute les dipoles
for coords in centers_for_day:
    lat, lon = coords
    ax.plot(lon, lat, marker='o', color='red', markersize=5, transform=ccrs.PlateCarree(), zorder = 5)


