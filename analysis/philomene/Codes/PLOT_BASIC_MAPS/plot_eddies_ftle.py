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
import matplotlib.lines as mlines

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
"""
for mois in ["07", "08"]:
    for jour in ["01", "02", "03", "04", "05", "06", "07", "08", "09"]+ [str(i) for i in range(10, 32)]:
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



        # On ajoute la colorbar des FTLE
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.1, axes_class=plt.Axes)
        cb = fig.colorbar(pcm, cax=cax, extend='both', label = r'FTLE (days$^{-1}$)')
        cb.set_label(r'FTLE (days$^{-1}$)', fontsize= 14)
        cb.ax.tick_params(labelsize=12)

        # On ajoute un titre
        ax.set_title("FTLE backward (10 days) on " + jour + "-" + mois + "-" + annee)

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
        handle_cyclone = mlines.Line2D([], [], color='white', linestyle='-', label='Cyclone', linewidth=1)
        handle_anticyclone = mlines.Line2D([], [], color='yellow', linestyle='-', label='Anticyclone', linewidth=1)
        handle_outermost = mlines.Line2D([], [], color='black', linestyle='-', label='outermost contour', linewidth=1)
        handle_maxspeed = mlines.Line2D([], [], color='black', linestyle='--', label='maxspeed contour', linewidth=1)

        # Plot la légende
        ax.legend(
            handles=[handle_cyclone, handle_anticyclone, handle_outermost, handle_maxspeed],
            loc='upper right',
            fontsize=8,      
            markerscale=1,
            handlelength=2,
            labelspacing=0.3,
            borderpad=0.4, facecolor='lightgray', framealpha=1 
        )

        # On ajoute une grille de lecture des longitudes et latitudes
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, linestyle="--", zorder=5)
        gl.top_labels = False
        gl.right_labels = False
        gl.left_labels = True
        gl.bottom_labels = True

        gl.rotate_labels = False
        gl.xlabels_top = False
        gl.ylabels_right = False
        gl.ylabel_style = {'size': 8}
        gl.xlabel_style = {'size': 8}
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        gl.xlocator = plt.MultipleLocator(2)
        gl.ylocator = plt.MultipleLocator(2)
        # On enregistre la figure au format png
        plt.savefig("/home/pschmode/Figures/FTLE_figures/Eddies_FTLE_map_on_"+mois + "-" + jour + "-" + annee +".png", dpi=200, bbox_inches="tight")
        plt.close(fig)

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


        # On ajoute un titre
        ax.set_title("LCS from FTLE backward (10 days) on " + jour + "-" + mois + "-" + annee)
        #### On ajoute les eddies en sur-couche pour chercher une corrélation eddies/FTLE
        eddies_dir = "/data/mwemaere/filtered_eddies/"  # Là où se trouvent les fichiers de données sur les eddies
        eddies_atlas = util_eddies.SHPC_class(eddies_dir)

        eddies_type = [("Anticyclones", "orange"), ("Cyclones", "blue")]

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
        handle_cyclone = mlines.Line2D([], [], color='blue', linestyle='-', label='Cyclone', linewidth=1)
        handle_anticyclone = mlines.Line2D([], [], color='orange', linestyle='-', label='Anticyclone', linewidth=1)
        handle_outermost = mlines.Line2D([], [], color='black', linestyle='-', label='outermost contour', linewidth=1)
        handle_maxspeed = mlines.Line2D([], [], color='black', linestyle='--', label='maxspeed contour', linewidth=1)

        # Plot la légende
        ax.legend(
            handles=[handle_cyclone, handle_anticyclone, handle_outermost, handle_maxspeed],
            loc='upper right',
            fontsize=8,      
            markerscale=1.5,
            handlelength=2,
            labelspacing=0.3,
            borderpad=0.4, facecolor='lightgray', framealpha=1 
        )

        # On ajoute une grille de lecture des longitudes et latitudes
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, linestyle="--", zorder=5)
        gl.top_labels = False
        gl.right_labels = False
        gl.left_labels = True
        gl.bottom_labels = True

        gl.rotate_labels = False
        gl.xlabels_top = False
        gl.ylabels_right = False
        gl.ylabel_style = {'size': 8}
        gl.xlabel_style = {'size': 8}
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        gl.xlocator = plt.MultipleLocator(2)
        gl.ylocator = plt.MultipleLocator(2)

        # On enregistre la figure au format png
        plt.savefig("/home/pschmode/Figures/FTLE_figures/Eddies_Ridges_map_on_"+ mois + "-" + jour + "-" + annee +".png", dpi=200, bbox_inches="tight")
        plt.close(fig)

"""






annee, mois, jour = "2024", "08", "07"
day_str = annee + mois + jour
date = get_index(dt.datetime(int(annee), int(mois), int(jour)))

# ============================================================
# Chargement FTLE
# ============================================================

ftle_dir = "/data/pschmode/FTLE/"
ftle_file = ftle_dir + annee + "/" + mois + "/" + f"ftle_{day_str}.nc"

with xr.open_dataset(ftle_file) as ds:
    lon_ftle = ds["lon"].values
    lat_ftle = ds["lat"].values
    ftle = ds["ftle"].values

X_ftle, Y_ftle = np.meshgrid(lon_ftle, lat_ftle)
max_ftle = np.max(ftle)

# ============================================================
# Chargement Ridges
# ============================================================

ridge_dir = "/data/pschmode/FTLE/Ridges_0.5/"
ridge_file = ridge_dir + annee + "/" + mois + "/" + f"ridges_{day_str}.nc"

with xr.open_dataset(ridge_file) as ds:
    lon_ridge = ds["lon"].values
    lat_ridge = ds["lat"].values
    ridges = ds["ftle_ridges"].values

X_ridge, Y_ridge = np.meshgrid(lon_ridge, lat_ridge)

# ============================================================
# Chargement atlas eddies
# ============================================================

eddies_dir = "/data/mwemaere/filtered_eddies/"
eddies_atlas = util_eddies.SHPC_class(eddies_dir)

# ============================================================
# Fonctions utilitaires
# ============================================================

def setup_map(ax):
    ax.set_extent([lon_min, lon_max, lat_min, lat_max],
                  crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.8,
        linestyle="--",
        zorder=5
    )

    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = True
    gl.bottom_labels = True
    gl.xlabels_top = False
    gl.ylabels_right = False
    gl.rotate_labels = False

    gl.ylabel_style = {'size': 16}
    gl.xlabel_style = {'size': 16}

    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER

    gl.xlocator = plt.MultipleLocator(2)
    gl.ylocator = plt.MultipleLocator(2)


def plot_eddies(ax, colors):

    eddies_type = [
        ("Anticyclones", colors[0]),
        ("Cyclones", colors[1])
    ]

    for orientation, color in eddies_type:

        i_slice, ishape_list = select_ishapes(
            date,
            eddies_atlas,
            orientation=orientation,
            window=window
        )

        reader_extr = eddies_atlas.get_reader(
            i_slice, orientation, layer="extremum"
        )

        reader_outer = eddies_atlas.get_reader(
            i_slice, orientation, layer="outermost_contour"
        )

        reader_ms = eddies_atlas.get_reader(
            i_slice, orientation, layer="max_speed_contour"
        )

        for ishape_id in ishape_list:

            p_extr = reader_extr.shape(ishape_id)
            p_outer = reader_outer.shape(ishape_id)
            p_ms = reader_ms.shape(ishape_id)

            if len(p_extr.points) > 0:
                x, y = zip(*p_extr.points)
                ax.plot(
                    x, y,
                    color=color,
                    marker="o",
                    markersize=1.5,
                    zorder=4,
                    transform=ccrs.PlateCarree()
                )

            if len(p_outer.points) > 0:
                x, y = zip(*p_outer.points)
                ax.plot(
                    x, y,
                    color=color,
                    linestyle="-",
                    linewidth=2,
                    zorder=4,
                    transform=ccrs.PlateCarree()
                )

            if len(p_ms.points) > 0:
                x, y = zip(*p_ms.points)
                ax.plot(
                    x, y,
                    color=color,
                    linestyle="--",
                    linewidth=2,
                    zorder=4,
                    transform=ccrs.PlateCarree()
                )


# ============================================================
# Figure 2x2
# ============================================================

fig, axs = plt.subplots(
    2,
    2,
    figsize=(27, 19),
    subplot_kw={"projection": ccrs.Mercator()}
)

for ax in axs.flat:
    setup_map(ax)

black_cmap = ListedColormap(["black"])

# ============================================================
# (0,0) FTLE seul
# ============================================================

pcm = axs[0, 0].pcolormesh(
    X_ftle,
    Y_ftle,
    ftle,
    transform=ccrs.PlateCarree(),
    cmap=cmap,
    shading="auto",
    vmin=0,
    vmax=max_ftle,
    zorder=1
)

axs[0, 0].set_title(
    f"(A) FTLE backward (10 days) on {jour}-{mois}-{annee}", fontsize=20
)

# ============================================================
# (0,1) Ridges seuls
# ============================================================

axs[0, 1].pcolormesh(
    X_ridge,
    Y_ridge,
    ridges,
    transform=ccrs.PlateCarree(),
    cmap=black_cmap,
    shading="auto",
    zorder=1
)

axs[0, 1].set_title(
    f"(B) LCS from FTLE backward (10 days) on {jour}-{mois}-{annee}", fontsize=20
)

# ============================================================
# (1,0) FTLE + Eddies
# ============================================================

axs[1, 0].pcolormesh(
    X_ftle,
    Y_ftle,
    ftle,
    transform=ccrs.PlateCarree(),
    cmap=cmap,
    shading="auto",
    vmin=0,
    vmax=max_ftle,
    zorder=1
)

plot_eddies(axs[1, 0], ("yellow", "white"))

axs[1, 0].set_title(
    f"(C) FTLE backward (10 days) + eddies on {jour}-{mois}-{annee}", fontsize=20
)

handles1 = [
    mlines.Line2D([], [], color='white', label='Cyclone'),
    mlines.Line2D([], [], color='yellow', label='Anticyclone'),
    mlines.Line2D([], [], color='black', linestyle='-', label='outermost contour'),
    mlines.Line2D([], [], color='black', linestyle='--', label='maxspeed contour')
]

axs[1, 0].legend(
    handles=handles1,
    loc='upper right',
    fontsize=14,
    facecolor='lightgray',
    framealpha=1
)

# ============================================================
# (1,1) Ridges + Eddies
# ============================================================

axs[1, 1].pcolormesh(
    X_ridge,
    Y_ridge,
    ridges,
    transform=ccrs.PlateCarree(),
    cmap=black_cmap,
    shading="auto",
    zorder=1
)

plot_eddies(axs[1, 1], ("orange", "blue"))

axs[1, 1].set_title(
    f"(D) LCS from FTLE backward (10 days) + eddies on {jour}-{mois}-{annee}", fontsize=20
)

handles2 = [
    mlines.Line2D([], [], color='blue', label='Cyclone'),
    mlines.Line2D([], [], color='orange', label='Anticyclone'),
    mlines.Line2D([], [], color='black', linestyle='-', label='outermost contour'),
    mlines.Line2D([], [], color='black', linestyle='--', label='maxspeed contour')
]

axs[1, 1].legend(
    handles=handles2,
    loc='upper right',
    fontsize=14,
    facecolor='lightgray',
    framealpha=1
)

# ============================================================
# Colorbar FTLE unique
# ============================================================
divider = make_axes_locatable(axs[0, 0])
cax = divider.append_axes("right", size="3%", pad=0.1, axes_class=plt.Axes)
cb = fig.colorbar(pcm, cax=cax, extend='both', label = r'FTLE (days$^{-1}$)')
cb.set_label(r'FTLE (days$^{-1}$)', fontsize= 16)
cb.ax.tick_params(labelsize=14)


divider1 = make_axes_locatable(axs[1, 0])
cax1 = divider1.append_axes("right", size="3%", pad=0.1, axes_class=plt.Axes)
cb1 = fig.colorbar(pcm, cax=cax1, extend='both', label = r'FTLE (days$^{-1}$)')
cb1.set_label(r'FTLE (days$^{-1}$)', fontsize= 16)
cb1.ax.tick_params(labelsize=14)
"""
cbar = fig.colorbar(
    pcm,
    ax=[axs[0, 0], axs[1, 0]],
    shrink=0.85,
    pad=0.02
)

cbar.set_label(r'FTLE (days$^{-1}$)', fontsize=12)
cbar.ax.tick_params(labelsize=10)
"""
# ============================================================
# Sauvegarde
# ============================================================

plt.tight_layout()

plt.savefig(
    f"/home/pschmode/Figures/FTLE_figures/FTLE_Ridges_2x2_{mois}-{jour}-{annee}.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)