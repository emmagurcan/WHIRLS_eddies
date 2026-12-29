#!/usr/bin/env python3

import numpy as np
import xarray as xr
import datetime as dt
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from cmcrameri import cm
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable

cmap=cm.roma_r
cmap.set_over('pink')
cmap.set_under("black")

lcs_dir = "/data/pschmode/FTLE/Ridges_0.5/"

# ----------------- Paramètres spatiaux  -----------------
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window

# ----------------- Initialisation des dates  -----------------
# Début
annee_0, mois_0, jour_0 = "1993", "01", "11"
annee, mois, jour = annee_0, mois_0, jour_0
start_date = dt.date(int(annee_0), int(mois_0), int(jour_0))

day_str_0 = annee_0 + mois_0 + jour_0
day_str = day_str_0

# Fin
annee_end, mois_end, jour_end = "2024", "12", "31"
day_str_end = annee_end + mois_end + jour_end
end_date = dt.date(int(annee_end), int(mois_end), int(jour_end))

# Differrence
delta_time = end_date - start_date
delta_time = delta_time.days

# Liste de toutes les dates à parcourir
all_dates = [start_date + dt.timedelta(days=i) for i in range(delta_time + 1)] # Les dates sont au format datetime.date(annee, mois, jour)

# ----------------- Initialisation des fichiers de probabilité  -----------------

lcs_file_0 = lcs_dir + annee + "/" + mois + "/" + f"ridges_{day_str}.nc"
lcs_file = lcs_file_0
lcs_data = xr.open_dataset(lcs_file)

lon_list, lat_list = lcs_data["lon"], lcs_data["lat"]

Ny, Nx = np.shape(lcs_data["ftle_ridges"]) # Ny : latitudes --> 330, Nx : longitudes --> 564

proba_lcs_total = np.zeros((Ny, Nx))
proba_lcs_july = np.zeros((Ny, Nx))

lcs_data.close()


################### Méthode 1 - naïve ###################
# ----------------- Ouverture des fichiers ridges (--> LCS) -----------------

proba_total_count = 0
proba_july_count = 0

for date in all_dates:
    annee, mois, jour = date.strftime("%Y"), date.strftime("%m"), date.strftime("%d")
    day_str = annee + mois + jour
    
    lcs_file = lcs_dir + annee + "/" + mois + "/" + f"ridges_{day_str}.nc"
    lcs_data = xr.open_dataset(lcs_file)

    mask_lcs = np.where(np.isnan(lcs_data["ftle_ridges"]), 0, 1)

    proba_lcs_total = proba_lcs_total + mask_lcs
    proba_total_count += 1

    if mois == "07":
        proba_lcs_july = proba_lcs_july + mask_lcs
        proba_july_count += 1

    lcs_data.close()

proba_lcs_total = (proba_lcs_total * 100) / max(1, proba_total_count) # en %
proba_lcs_july = (proba_lcs_july * 100) / max(1, proba_july_count) # en %

#################### Bathymétrie ###################
# ---------------------- Bathymétrie ----------------------
bathy_file = "/proju/lmd-oce/data/Topo/ETOPO2v2c_f4.nc"
bathy_data = xr.open_dataset(bathy_file)
bathy_data_sel = bathy_data.sel(y=slice(lat_min, lat_max), x=slice(lon_min, lon_max))
levels_bathy = np.array([i*500 for i in range(-10,0)])
handle_bathy = Line2D([], [], color='lightgray', linestyle='-', label='bathy', linewidth=0.5)
"""
################### Méthode 2 - moyenne pondérée ###################
# ----------------- Ouverture des fichiers ridges (--> LCS) -----------------

proba_total_count = 0
proba_july_count = 0

for date in all_dates:
    annee, mois, jour = date.strftime("%Y"), date.strftime("%m"), date.strftime("%d")
    day_str = annee + mois + jour
    
    lcs_file = lcs_dir + annee + "/" + mois + "/" + f"ridges_{day_str}.nc"
    lcs_data = xr.open_dataset(lcs_file)

    max_local = np.nanmax(lcs_data["ftle_ridges"])
    mask_lcs = np.where(np.isnan(lcs_data["ftle_ridges"]), 0, lcs_data["ftle_ridges"]) # On pourrait aussi associer la valeur max locale de FTLE 

    proba_lcs_total = proba_lcs_total + mask_lcs
    proba_total_count += max_local

    if mois == "07":
        proba_lcs_july = proba_lcs_july + mask_lcs
        proba_july_count += max_local

    lcs_data.close()

proba_lcs_total = (proba_lcs_total * 100) / max(1, proba_total_count) # en %
proba_lcs_july = (proba_lcs_july * 100) / max(1, proba_july_count) # en %

"""
# ----------------- Plot des probabilité sur des cartes -----------------

# Initialisation de la figure avec 2 colonnes
fig, (ax1, ax2) = plt.subplots(
    ncols=2,
    figsize=(27, 10),
    subplot_kw={'projection': ccrs.Mercator()}
)

# Ajout des probabilités
plot_1 = ax1.pcolormesh(
    lon_list, lat_list, proba_lcs_total, cmap=cmap,
    shading='auto', zorder=1,
    transform=ccrs.PlateCarree()
)

plot_2 = ax2.pcolormesh(
    lon_list, lat_list, proba_lcs_july,
    cmap=cmap,
    shading='auto', zorder=1,
    transform=ccrs.PlateCarree()
)

# Colorbars
divider1 = make_axes_locatable(ax1)
cax1 = divider1.append_axes("right", size="3%", pad=0.1, axes_class=plt.Axes)
cb1 = fig.colorbar(plot_1, cax=cax1, extend='both', label = "Probabilité annuelle d'une LCS (%)")
cb1.set_label("Probabilité annuelle d'une LCS (%)", fontsize= 16)
cb1.ax.tick_params(labelsize=14)

divider2 = make_axes_locatable(ax2)
cax2 = divider2.append_axes("right", size="3%", pad=0.1, axes_class=plt.Axes)
cb2 = fig.colorbar(plot_2, cax=cax2, extend='both', label = "Probabilité en juillet d'une LCS (%)")
cb2.set_label("Probabilité en juillet d'une LCS (%)", fontsize= 16)
cb2.ax.tick_params(labelsize=14)


# Boucle pour éviter les répétitions
for ax in [ax1, ax2]:


    # Fond de carte
    ax.set_extent([lon_min, lon_max, lat_min, lat_max],
                  crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

    # Grille
    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=1,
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

# Titres
ax1.set_title(
    f"(a) Annual probability of an LCS\n"
    f"({all_dates[1].strftime('%Y-%m-%d')} → {all_dates[-1].strftime('%Y-%m-%d')})", fontsize = 20
)

ax2.set_title(
    f"(b) July probability of an LCS\n"
    f"({all_dates[1].strftime('%Y-%m-%d')} → {all_dates[-1].strftime('%Y-%m-%d')})", fontsize = 20
)

# Ajustement de la mise en page
plt.tight_layout()

# Sauvegarde
fig.savefig(
    "/home/pschmode/Figures/FTLE_figures/LCS_probability_maps.png",
    dpi=200,
    bbox_inches="tight"
)