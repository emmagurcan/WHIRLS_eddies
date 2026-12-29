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
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable

warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    module="shapely"
)
# ---------------------- Paramètres spatiaux et temporels ----------------------
window = [5.69, -44.52, 28.22, -31.35]
lon_min, lat_min, lon_max, lat_max = window

cmap=cm.batlow
cmap.set_over('red')
cmap.set_under("black")

for mois in ["06"]:
    for jour in ["01", "02", "03", "04", "05", "06", "07", "08", "09"]+ [str(i) for i in range(10, 31)]:
        annee = "2024"
        day_str = annee + mois + jour
        date = get_index(dt.datetime(int(annee), int(mois), int(jour)))

        # ---------------------- Préchargement FTLE et ridges ----------------------
        ftle_dir = "/data/pschmode/FTLE/"

        ftle_file = ftle_dir + annee + "/" + mois + "/" + f"ftle_{day_str}.nc"
        ftle_data = xr.open_dataset(ftle_file)

        lon_list, lat_list = ftle_data["lon"], ftle_data["lat"]
        ftle = ftle_data["ftle"]

        ftle_data.close()


        #### Plot des FTLE sur une carte ####

        # Initialisation de la figure
        fig = plt.figure()
        ax = plt.axes(projection=ccrs.Mercator())
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

        # On met en place une grille 
        X, Y = np.meshgrid(lon_list, lat_list)  # lon/lat grid
        Z = np.asarray(ftle)                   # FTLE values

        # On calcule le min et le max du FTLE
        min_ftle, max_ftle = np.min(Z), np.max(Z)

        # On trace le FTLE sur la carte
        pcm = ax.pcolormesh(X, Y, Z, transform=ccrs.PlateCarree(), cmap=cmap, zorder=1, shading="auto", vmin = 0, vmax=max_ftle)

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
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.1, axes_class=plt.Axes)
        cb = fig.colorbar(pcm, cax=cax, extend='both', label = r'FTLE (days$^{-1}$)')
        cb.set_label(r'FTLE (days$^{-1}$)', fontsize= 12)
        cb.ax.tick_params(labelsize=10)

        # On ajoute un titre
        ax.set_title("FTLE backward (10 days) on " + jour + "-" + mois + "-" + annee)

        # On enregistre la figure au format png
        plt.savefig("/home/pschmode/Figures/FTLE_figures/FTLE_map_on_"+mois + "-" + jour + "-" + annee +".png", dpi=200, bbox_inches="tight")


        # ---------------------- Préchargement FTLE et ridges ----------------------
        ftle_dir = "/data/pschmode/FTLE/Ridges_0.5/"

        ftle_file = ftle_dir + annee + "/" + mois + "/" + f"ridges_{day_str}.nc"
        ftle_data = xr.open_dataset(ftle_file)

        lon_list, lat_list = ftle_data["lon"], ftle_data["lat"]
        ftle = ftle_data["ftle_ridges"]

        ftle_data.close()


        #### Plot des FTLE sur une carte ####

        # Initialisation de la figure
        fig = plt.figure()
        ax = plt.axes(projection=ccrs.Mercator())
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

        # On met en place une grille 
        X, Y = np.meshgrid(lon_list, lat_list)  # lon/lat grid
        Z = np.asarray(ftle)                   # FTLE values

        # On calcule le min et le max du FTLE

        black_cmap = ListedColormap(["black"])
        # On trace le FTLE sur la carte
        pcm = ax.pcolormesh(X, Y, Z, transform=ccrs.PlateCarree(), cmap=black_cmap, zorder=1, shading="auto")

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

        # On ajoute un titre
        ax.set_title("LCS from FTLE backward (10 days) on " + jour + "-" + mois + "-" + annee)

        # On enregistre la figure au format png
        plt.savefig("/home/pschmode/Figures/FTLE_figures/Ridges_map_on_"+mois + "-" + jour + "-" + annee +".png", dpi=200, bbox_inches="tight")

        
