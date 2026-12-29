#!/home/pschmode/miniconda3/envs/lamta/bin/python

from netCDF4 import Dataset
from lamta.Load_nc import loadCMEMSuv_modified
import datetime as dt
from FTLE.Python.util_stats import * # à avoir dans le même répertoire que le code
from lamta.Diagnostics import ParticleSet, Lagrangian
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import ListedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import numpy as np
import warnings
from cmcrameri import cm # Pour cmap de Fabio Crameri (avoir préalablement fait pip install cmcrameri)
import math
import xarray as xr
import matplotlib.lines as mlines


warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    module="shapely"
)

# Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window


# Définition des dates de début et de fin en fonction des fichiers disponibles (ici de 1993-01-01 à 2024-12-31) pour le backward
start_date_bw = get_index(dt.datetime(2024, 7, 11))
end_date_bw = get_index(dt.datetime(2024, 7, 21))

all_days_bw = []

for d_index in range(start_date_bw, end_date_bw + 1): # On boucle sur le temps
    # Day au format YYYYMMDD
    date_datetime = str(get_date(d_index))
    annee, mois, jour = date_datetime[:4], date_datetime[5:7], date_datetime[8:10]
    all_days_bw .append((annee, mois, jour))

# Dictionnaire des noms de variable
variable_name = {'longitude':'longitude','latitude':'latitude','u':'ugos','v':'vgos'}
# Selectionner le fichier de la date correspondante
data_dir = "/proju/lmd-oce/data/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411/"
domain = ParticleSet(loni=[lon_min, lon_max], lati=[lat_min, lat_max])  # define domain only

######## On calule d'abord les backward FTLE ########
data_bw = loadCMEMSuv_modified(all_days_bw, data_dir, variable_name, unit = 'deg/d')

# On définit une grille régulière (propriété très importante) de particule de fluide
nb_days_bw = len(all_days_bw) - 1 # On cherche le nombre de jour où l'on va calculer la trajectoire de la particule
lon_initial = [lon_min, lon_max] # bornes de longitude initiales
lat_initial = [lat_min, lat_max] # bornes de latitude initiales (attention en négatif dans l'hémisphère Sud !!)
delta_0 = 0.04 # Delta de longitude et de latitude initiales ---> on pose une particule tous les 0.04 °
day_end_bw = str(get_date(end_date_bw)) # Dernier jour de la liste de jour où la trajectoire est calculée (on calcule les trajectoires en arrière à partir de l'état final).
pset_bw = ParticleSet.from_grid(nb_days_bw, lon_initial, lat_initial, delta_0, day_end_bw, fieldset = data_bw, mode='backward')


# On calcule les trajectoires selon un algorithme de Runge-Kutta 4 à partir des données de vitesses géostrophiques satellitaires (ADT)
numstep = 15
trj_bw = pset_bw.rk4flat(Lagrangian.interpf,numstep,coordinates='spherical') # for ocean experiment coordinates must be spherical

# On calcule le FTLE à partir des trajectoires calculées précédemment et sur le domaine définit au début du programme (ici zone Sud Afrique du Sud)
ftle_bw = domain.FTLE(trj_bw, numdays=nb_days_bw, dayv=day_end_bw)


def criterion_1(i, j, ftle_bw_array):
    max_ftle_bw = np.max(ftle_bw_array)
    if ftle_bw_array[i][j] > (0.5 * max_ftle_bw): # Critère extrait de la revue de Peng et al., 2024
        return True
    else:
        return False

ftle_bw_array = np.asarray(ftle_bw["ftle"])
#ftle_fw_array = np.asarray(ftle_fw["ftle"])

ftle_ridges = []
for i in range(len(ftle_bw_array)):
    ftle_list = ftle_bw_array[i]
    temp_ridges = []
    for j in range(len(ftle_list)):
        ftle = ftle_list[j]
        if criterion_1(i, j, ftle_bw_array): # Critère extrait de la revue de Peng et al., 2024
            temp_ridges.append(ftle)
        else:
            temp_ridges.append(np.nan)
    ftle_ridges.append(temp_ridges)                  

ridges = {"lons": ftle_bw["lons"], "lats": ftle_bw["lats"], "ftle_ridges": ftle_ridges}


#### Plot des FTLE sur une carte ####

# Initialisation de la figure
fig = plt.figure()
ax = plt.axes(projection=ccrs.Mercator())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

# On met en place une grille 
X, Y = np.meshgrid(ridges["lons"], ridges["lats"])  # lon/lat grid
Z = np.asarray(ridges["ftle_ridges"])                   # FTLE values

# On calcule le min et le max du FTLE
min_ftle, max_ftle = np.min(Z), np.max(Z)

# On trace le FTLE sur la carte
black_cmap = ListedColormap(["black"])
pcm = ax.pcolormesh(X, Y, Z, transform=ccrs.PlateCarree(), cmap = black_cmap, zorder=1, shading="auto")

# On ajoute une grille de lecture des longitudes et latitudes
gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0, linestyle="--", zorder=5)
gl.top_labels = False
gl.right_labels = False
gl.ylabel_style = {'size': 8}
gl.xlabel_style = {'size': 8}
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = plt.MultipleLocator(2)
gl.ylocator = plt.MultipleLocator(2)

#### On rajoute la SST en fond
# Selectionner le fichier de la date correspondante
date = str(get_date(end_date_bw))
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
clm = ax.contourf(sst_ds_sel["longitude"], sst_ds_sel["latitude"],sst_ds_sel[var][0].values, cmap=cm.roma_r, shading='auto', zorder = 0, transform=ccrs.PlateCarree())
colorbar = plt.colorbar(clm, ax=ax, orientation='vertical', label='SST (°C)')

#### On rajoute des contours d'ADT ####
# Selectionner le fichier de la date correspondante
adt_dir = "/proju/lmd-oce/data/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411"
adt_file = get_sat_file_path(adt_dir, end_date_bw) # fonction dans util.stats.py
adt_ds = xr.open_dataset(adt_file)

# Selectionner la zone spatiale d'interet
adt_ds_sel = adt_ds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_min, lat_max))

# Ajouter des contours
min, max = math.floor(np.min(adt_ds_sel["adt"][0]) * 10) * 10, math.floor(np.max(adt_ds_sel["adt"][0]) * 10) *10 # min et max de l'adt en cm (à 10 cm près)
levels_adt = np.array([i/10 for i in range(min, max)]) # On ajoute 1 contour tous les 10 cm
contour = ax.contour(adt_ds_sel["longitude"], adt_ds_sel["latitude"],adt_ds_sel["adt"][0].values, levels = levels_adt, colors = 'gray', linewidths = 0.5, zorder = 3, transform=ccrs.PlateCarree())
ax.clabel(contour, contour.levels, fontsize=5, fmt = "%.1f")

#### On rajoute la bathymétrie ####
bathy_file = "/proju/lmd-oce/data/Topo/ETOPO2v2c_f4.nc"
bathy_ds = xr.open_dataset(bathy_file)

# Selectionner la zone spatiale d'interet
bathy_ds_sel = bathy_ds.sel(y = slice(lat_min, lat_max), x=slice(lon_min, lon_max))

#
levels_bathy = np.array([i * 500 for i in range(-7, 0)]) # Un contour tous les 500 m de profondeur
contour = ax.contour(bathy_ds_sel["x"], bathy_ds_sel["y"], bathy_ds_sel["z"].values, levels = levels_bathy, colors = 'lightgray', linewidths = 0.3, zorder = 2, transform=ccrs.PlateCarree())


# On formate correctement la légende
handle_adt= mlines.Line2D([], [], color='gray', linestyle='-', label='ADT', linewidth=0.7)
handle_bathy = mlines.Line2D([],[], color = 'lightgray', linestyle = '-', label = 'bathy', linewidth=0.5)
ax.legend(handles=[handle_adt, handle_bathy], loc='upper right', fontsize=5, markerscale=0.8, handlelength=2, labelspacing=0.3, borderpad=0.4)


ax.set_title("LCS calculated from " + str(get_date(start_date_bw)) + " to " + str(get_date(end_date_bw)))
plt.savefig("/home/pschmode/FTLE/Figures/SST_and_FTLE_ridges_map.png", dpi=200, bbox_inches="tight")
plt.show()