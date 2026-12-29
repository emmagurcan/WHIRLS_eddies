#!/usr/bin/env python3

import numpy as np
from code_py.STATISTIQUES.util_stats import *
from code_py.STATISTIQUES.util_eddies import *
from rasterio import features
import rasterio
from tqdm import tqdm
import datetime as dt
import xarray as xr
from scipy.ndimage import binary_erosion
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from cmcrameri import cm # Pour cmap de Fabio Crameri (avoir préalablement fait pip install cmcrameri ou conda install -c conda-forge cmcrameri)
from matplotlib.colors import ListedColormap

eddies_dir = "/data/pschmode/filtered_eddies/"
annee, mois, jour = "2021", "06", "29"
day_str = annee + mois + jour
date = dt.datetime(int(annee), int(mois), int(jour)) # or date = None
var_name = "outermost_contour" #"maxspeed_contour"
month_range = []
ftle_dir = "/data/pschmode/FTLE/"
ftle_file = ftle_dir + annee + "/" + mois + "/" + f"ftle_{day_str}.nc"
ftle_data = xr.open_dataset(ftle_file)
lon_list, lat_list = ftle_data["lon"], ftle_data["lat"]
ftle = np.asarray(ftle_data["ftle"])
print(np.shape(ftle), np.size(ftle))


#### Zone spatiale d'intéret
window_list = [[5.69, -44.52, 28.22, -31.35]]
window_name = ["all_Agulhas_region"]

delta_grille_ftle = 0.04# degree
resolution = 0.04 # degree



for k in range(len(window_list)):
    window = window_list[k]
    lon_min, lat_min, lon_max, lat_max = window
    lon_min = math.floor(lon_min / resolution) * resolution
    lon_max = math.ceil(lon_max / resolution) * resolution
    lat_min = math.floor(lat_min / resolution) * resolution
    lat_max = math.ceil(lat_max / resolution) * resolution

    print(lon_min, lon_max, lat_min, lat_max)

    current_day = date
    current_day_index = [get_index(current_day, d_ref=dt.datetime(1950, 1, 1))]

    orientation_1 = ["Anticyclones"]
    mask_anticyclone_outermost = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + window_name[k] +"_mask_anticyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
    mask_anticyclone_maxspeed = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_anticyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
   
    orientation_2 = ["Cyclones"]
    mask_cyclone_outermost = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + window_name[k] +"_mask_cyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
    mask_cyclone_maxspeed = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_cyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
   
    mask_out = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + window_name[k] +"_mask_out_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")


mask_all_eddies = mask_cyclone_outermost[:-1, :] + mask_anticyclone_outermost[:-1, :]
mask_contour_anticyclone = mask_anticyclone_outermost[:-1, :] - mask_anticyclone_maxspeed[:-1, :]
mask_contour_cyclone = mask_cyclone_outermost[:-1, :] - mask_cyclone_maxspeed[:-1, :]
mask_contour_all_eddies = mask_contour_anticyclone + mask_contour_cyclone

# Aplatir en 1D pour calculer la corrélation globale

ftle_flat = ftle.flatten()
mask_anticyclone_flat = mask_anticyclone_outermost[:-1, :].flatten()
mask_cyclone_flat = mask_cyclone_outermost[:-1, :].flatten()

mask_contour_anticyclone_flat = mask_contour_anticyclone.flatten()
mask_contour_cyclone_flat = mask_contour_cyclone.flatten()
mask_contour_all_eddies_flat = mask_contour_all_eddies.flatten()


# Moyennes
mean_ftle = np.mean(ftle_flat)
mean_mask_anticyclone = np.mean(mask_anticyclone_flat)
mean_mask_cyclone = np.mean(mask_cyclone_flat)

mean_mask_contour_anticyclone = np.mean(mask_contour_anticyclone_flat)
mean_mask_contour_cyclone = np.mean(mask_contour_cyclone_flat)
mean_mask_contour_all_eddies = np.mean(mask_contour_all_eddies_flat)

# Covariance
cov_ftle_mask_anticyclone = np.mean((ftle_flat - mean_ftle) * (mask_anticyclone_flat - mean_mask_anticyclone))
cov_ftle_mask_contour_anticyclone = np.mean((ftle_flat - mean_ftle) * (mask_contour_anticyclone_flat - mean_mask_contour_anticyclone))
cov_ftle_mask_contour_cyclone = np.mean((ftle_flat - mean_ftle) * (mask_contour_cyclone_flat - mean_mask_contour_cyclone))
cov_ftle_mask_contour_all_eddies = np.mean((ftle_flat - mean_ftle) * (mask_contour_all_eddies_flat - mean_mask_contour_all_eddies))


# Écarts-types
std_ftle = np.std(ftle_flat)
std_mask_anticyclone = np.std(mask_anticyclone_flat)
std_mask_contour_anticyclone = np.std(mask_contour_anticyclone_flat)
std_mask_contour_cyclone = np.std(mask_contour_cyclone_flat)
std_mask_contour_all_eddies = np.std(mask_contour_all_eddies_flat)

# Corrélation
r = cov_ftle_mask_anticyclone / (std_ftle * std_mask_anticyclone)
r_contour_anticyclone = cov_ftle_mask_contour_anticyclone / (std_ftle * std_mask_contour_anticyclone)
r_contour_cyclone = cov_ftle_mask_contour_cyclone / (std_ftle * std_mask_contour_cyclone)
r_contour_all_eddies = cov_ftle_mask_contour_all_eddies / (std_ftle * std_mask_contour_all_eddies)
print("Corrélation globale à cette date :", r_contour_anticyclone, r_contour_cyclone, r_contour_all_eddies)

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
#pcm = ax.pcolormesh(X, Y, Z, transform=ccrs.PlateCarree(), cmap=cm.batlow, zorder=1, shading="auto", vmin=0, vmax=max_ftle)
extent = [lon_min, lon_max, lat_min, lat_max]
pcm = ax.imshow(mask_contour_all_eddies, extent = extent, cmap = cm.batlow, zorder = 2, transform=ccrs.PlateCarree())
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
plt.colorbar(pcm, ax=ax, label=r'FTLE (days$^{-1}$)')

# On ajoute un titre
ax.set_title("FTLE backward (10 days) on " + jour + "-" + mois + "-" + annee)


"""
#!/usr/bin/env python3

import numpy as np
from util_stats import *
from util_eddies import *
from rasterio import features
import rasterio
from tqdm import tqdm
import datetime as dt
import xarray as xr
from scipy.ndimage import binary_erosion
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from cmcrameri import cm # Pour cmap de Fabio Crameri (avoir préalablement fait pip install cmcrameri ou conda install -c conda-forge cmcrameri)
from matplotlib.colors import ListedColormap

eddies_dir = "/data/pschmode/filtered_eddies/"
annee, mois, jour = "2024", "06", "29"
day_str = annee + mois + jour
date = dt.datetime(int(annee), int(mois), int(jour)) # or date = None
var_name = "max_speed_contour" #"max_speed_contour"
var_name_1 = "outermost_contour"
month_range = []
ftle_dir = "/data/pschmode/FTLE/Ridges_0.5/"
ftle_file = ftle_dir + annee + "/" + mois + "/" + f"ridges_{day_str}.nc"
ftle_data = xr.open_dataset(ftle_file)
lon_list, lat_list = ftle_data["lon"], ftle_data["lat"]
ftle = np.asarray(ftle_data["ftle_ridges"])
ftle = np.where(np.isnan(ftle), 0, 1)
print(np.shape(ftle), np.size(ftle))


#### Zone spatiale d'intéret
window_list = [[5.69, -44.52, 28.22, -31.35]]
window_name = ["all_Agulhas_region"]

delta_grille_ftle = 0.04# degree
resolution = 0.04 # degree



for k in range(len(window_list)):
    window = window_list[k]
    lon_min, lat_min, lon_max, lat_max = window
    lon_min = math.floor(lon_min / resolution) * resolution
    lon_max = math.ceil(lon_max / resolution) * resolution
    lat_min = math.floor(lat_min / resolution) * resolution
    lat_max = math.ceil(lat_max / resolution) * resolution

    print(lon_min, lon_max, lat_min, lat_max)

    current_day = date
    current_day_index = [get_index(current_day, d_ref=dt.datetime(1950, 1, 1))]

    orientation_1 = ["Anticyclones"]
    mask_anticyclone_outermost = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name_1 + "_" + window_name[k] +"_mask_anticyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
    mask_anticyclone_maxspeed = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_anticyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
   
    orientation_2 = ["Cyclones"]
    mask_cyclone_outermost = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name_1 + "_" +  window_name[k] +"_mask_cyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
    mask_cyclone_maxspeed = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_cyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
   
    mask_out = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name_1 + "_" +  window_name[k] +"_mask_out_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")


mask_all_eddies = mask_cyclone_outermost[:-1, :] + mask_anticyclone_outermost[:-1, :]
mask_contour_anticyclone = mask_anticyclone_outermost[:-1, :] - mask_anticyclone_maxspeed[:-1, :]
mask_contour_cyclone = mask_cyclone_outermost[:-1, :] - mask_cyclone_maxspeed[:-1, :]
mask_contour_all_eddies = mask_contour_anticyclone + mask_contour_cyclone

# Aplatir en 1D pour calculer la corrélation globale

ftle_flat = ftle.flatten()
mask_anticyclone_flat = mask_anticyclone_outermost[:-1, :].flatten()
mask_cyclone_flat = mask_cyclone_outermost[:-1, :].flatten()
mask_all_eddies_flat = mask_all_eddies.flatten()

mask_contour_anticyclone_flat = mask_contour_anticyclone.flatten()
mask_contour_cyclone_flat = mask_contour_cyclone.flatten()
mask_contour_all_eddies_flat = mask_contour_all_eddies.flatten()


# Moyennes
mean_ftle = np.mean(ftle_flat)
mean_mask_anticyclone = np.mean(mask_anticyclone_flat)
mean_mask_cyclone = np.mean(mask_cyclone_flat)
mean_mask_all_eddies = np.mean(mask_all_eddies_flat)

mean_mask_contour_anticyclone = np.mean(mask_contour_anticyclone_flat)
mean_mask_contour_cyclone = np.mean(mask_contour_cyclone_flat)
mean_mask_contour_all_eddies = np.mean(mask_contour_all_eddies_flat)

# Covariance
cov_ftle_mask_anticyclone = np.mean((ftle_flat - mean_ftle) * (mask_anticyclone_flat - mean_mask_anticyclone))
cov_ftle_mask_cyclone = np.mean((ftle_flat - mean_ftle) * (mask_cyclone_flat - mean_mask_cyclone))
cov_ftle_mask_all_eddies = np.mean((ftle_flat - mean_ftle) * (mask_all_eddies_flat - mean_mask_all_eddies))


cov_ftle_mask_contour_anticyclone = np.mean((ftle_flat - mean_ftle) * (mask_contour_anticyclone_flat - mean_mask_contour_anticyclone))
cov_ftle_mask_contour_cyclone = np.mean((ftle_flat - mean_ftle) * (mask_contour_cyclone_flat - mean_mask_contour_cyclone))
cov_ftle_mask_contour_all_eddies = np.mean((ftle_flat - mean_ftle) * (mask_contour_all_eddies_flat - mean_mask_contour_all_eddies))


# Écarts-types
std_ftle = np.std(ftle_flat)
std_mask_anticyclone = np.std(mask_anticyclone_flat)
std_mask_cyclone = np.std(mask_cyclone_flat)
std_mask_all_eddies = np.std(mask_all_eddies_flat)

std_mask_contour_anticyclone = np.std(mask_contour_anticyclone_flat)
std_mask_contour_cyclone = np.std(mask_contour_cyclone_flat)
std_mask_contour_all_eddies = np.std(mask_contour_all_eddies_flat)

# Corrélation
r_anticyclone = cov_ftle_mask_anticyclone / (std_ftle * std_mask_anticyclone)
r_cyclone = cov_ftle_mask_cyclone / (std_ftle * std_mask_cyclone)
r_all_eddies = cov_ftle_mask_all_eddies / (std_ftle * std_mask_all_eddies)

r_contour_anticyclone = cov_ftle_mask_contour_anticyclone / (std_ftle * std_mask_contour_anticyclone)
r_contour_cyclone = cov_ftle_mask_contour_cyclone / (std_ftle * std_mask_contour_cyclone)
r_contour_all_eddies = cov_ftle_mask_contour_all_eddies / (std_ftle * std_mask_contour_all_eddies)
print("Corrélation anticyclone à cette date :", r_anticyclone, r_contour_anticyclone)
print("Corrélation cyclone à cette date :", r_cyclone,r_contour_cyclone)
print("Corrélation all_eddies à cette date :", r_all_eddies, r_contour_all_eddies)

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
#pcm = ax.pcolormesh(X, Y, Z, transform=ccrs.PlateCarree(), cmap=cm.batlow, zorder=1, shading="auto", vmin=0, vmax=max_ftle)
extent = [lon_min, lon_max, lat_min, lat_max]
pcm = ax.imshow(mask_contour_all_eddies, extent = extent, cmap = cm.batlow, zorder = 2, transform=ccrs.PlateCarree())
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
plt.colorbar(pcm, ax=ax, label=r'')

# On ajoute un titre
ax.set_title("")

print("Prochaine étape longue - 25 min")

#!/usr/bin/env python3

import numpy as np
from util_stats import *
from util_eddies import *
from rasterio import features
import rasterio
from tqdm import tqdm
import datetime as dt
import xarray as xr
from scipy.ndimage import binary_erosion
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from cmcrameri import cm # Pour cmap de Fabio Crameri (avoir préalablement fait pip install cmcrameri ou conda install -c conda-forge cmcrameri)
from matplotlib.colors import ListedColormap

eddies_dir = "/data/pschmode/filtered_eddies/"

debut = dt.date(1993, 1, 11)
fin = dt.date(2024, 12, 31)

day = debut -  dt.timedelta(days=1)

date_list = []
r_anticyclone_list = []
r_cyclone_list = []
r_all_eddies_list = []
r_contour_anticyclone_list = []
r_contour_cyclone_list = []
r_contour_all_eddies_list = []

while day < fin:
    day += dt.timedelta(days=1)
    print(day)
    annee, mois, jour = day.strftime("%Y"), day.strftime("%m"), day.strftime("%d")
    date_list.append(day)
    day_str = annee + mois + jour
    d = dt.datetime(int(annee), int(mois), int(jour)) # or date = None
    var_name = "max_speed_contour"
    var_name_1 = "outermost_contour"
    month_range = []
    ftle_dir = "/data/pschmode/FTLE/Ridges_0.5/"
    ftle_file = ftle_dir + annee + "/" + mois + "/" + f"ridges_{day_str}.nc"
    ftle_data = xr.open_dataset(ftle_file)
    lon_list, lat_list = ftle_data["lon"], ftle_data["lat"]
    ftle = np.asarray(ftle_data["ftle_ridges"])
    ftle = np.where(np.isnan(ftle), 0, 1)
    ftle_data.close()

    #### Zone spatiale d'intéret
    window_list = [[5.69, -44.52, 28.22, -31.35]]
    window_name = ["all_Agulhas_region"]

    delta_grille_ftle = 0.04 # degree
    resolution = 0.04 # degree



    for k in range(len(window_list)):
        window = window_list[k]
        lon_min, lat_min, lon_max, lat_max = window
        lon_min = math.floor(lon_min / resolution) * resolution
        lon_max = math.ceil(lon_max / resolution) * resolution
        lat_min = math.floor(lat_min / resolution) * resolution
        lat_max = math.ceil(lat_max / resolution) * resolution


        current_day = d
        current_day_index = [get_index(current_day, d_ref=dt.datetime(1950, 1, 1))]

        orientation_1 = ["Anticyclones"]
        mask_anticyclone_outermost = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name_1 + "_" + window_name[k] +"_mask_anticyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
        mask_anticyclone_maxspeed = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_anticyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
    
        orientation_2 = ["Cyclones"]
        mask_cyclone_outermost = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name_1 + "_" +  window_name[k] +"_mask_cyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
        mask_cyclone_maxspeed = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name + "_" + window_name[k] +"_mask_cyclone_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")
    
        mask_out = np.load("/data/pschmode/MASK_EDDIES/resolution_"+ str(resolution) + "/" + var_name_1 + "_" +  window_name[k] +"_mask_out_"+ str(resolution)+"_"+ current_day.strftime("%Y%m%d")+".npy")


    mask_all_eddies = mask_cyclone_outermost[:-1, :] + mask_anticyclone_outermost[:-1, :]
    mask_contour_anticyclone = mask_anticyclone_outermost[:-1, :] - mask_anticyclone_maxspeed[:-1, :]
    mask_contour_cyclone = mask_cyclone_outermost[:-1, :] - mask_cyclone_maxspeed[:-1, :]
    mask_contour_all_eddies = mask_contour_anticyclone + mask_contour_cyclone

    # Aplatir en 1D pour calculer la corrélation globale

    ftle_flat = ftle.flatten()
    mask_anticyclone_flat = mask_anticyclone_outermost[:-1, :].flatten()
    mask_cyclone_flat = mask_cyclone_outermost[:-1, :].flatten()
    mask_all_eddies_flat = mask_all_eddies.flatten()

    mask_contour_anticyclone_flat = mask_contour_anticyclone.flatten()
    mask_contour_cyclone_flat = mask_contour_cyclone.flatten()
    mask_contour_all_eddies_flat = mask_contour_all_eddies.flatten()


    # Moyennes
    mean_ftle = np.mean(ftle_flat)
    mean_mask_anticyclone = np.mean(mask_anticyclone_flat)
    mean_mask_cyclone = np.mean(mask_cyclone_flat)
    mean_mask_all_eddies = np.mean(mask_all_eddies_flat)

    mean_mask_contour_anticyclone = np.mean(mask_contour_anticyclone_flat)
    mean_mask_contour_cyclone = np.mean(mask_contour_cyclone_flat)
    mean_mask_contour_all_eddies = np.mean(mask_contour_all_eddies_flat)

    # Covariance
    cov_ftle_mask_anticyclone = np.mean((ftle_flat - mean_ftle) * (mask_anticyclone_flat - mean_mask_anticyclone))
    cov_ftle_mask_cyclone = np.mean((ftle_flat - mean_ftle) * (mask_cyclone_flat - mean_mask_cyclone))
    cov_ftle_mask_all_eddies = np.mean((ftle_flat - mean_ftle) * (mask_all_eddies_flat - mean_mask_all_eddies))


    cov_ftle_mask_contour_anticyclone = np.mean((ftle_flat - mean_ftle) * (mask_contour_anticyclone_flat - mean_mask_contour_anticyclone))
    cov_ftle_mask_contour_cyclone = np.mean((ftle_flat - mean_ftle) * (mask_contour_cyclone_flat - mean_mask_contour_cyclone))
    cov_ftle_mask_contour_all_eddies = np.mean((ftle_flat - mean_ftle) * (mask_contour_all_eddies_flat - mean_mask_contour_all_eddies))


    # Écarts-types
    std_ftle = np.std(ftle_flat)
    std_mask_anticyclone = np.std(mask_anticyclone_flat)
    std_mask_cyclone = np.std(mask_cyclone_flat)
    std_mask_all_eddies = np.std(mask_all_eddies_flat)

    std_mask_contour_anticyclone = np.std(mask_contour_anticyclone_flat)
    std_mask_contour_cyclone = np.std(mask_contour_cyclone_flat)
    std_mask_contour_all_eddies = np.std(mask_contour_all_eddies_flat)

    # Corrélation
    r_anticyclone = cov_ftle_mask_anticyclone / (std_ftle * std_mask_anticyclone)
    r_anticyclone_list.append(r_anticyclone)
    r_cyclone = cov_ftle_mask_cyclone / (std_ftle * std_mask_cyclone)
    r_cyclone_list.append(r_cyclone)
    r_all_eddies = cov_ftle_mask_all_eddies / (std_ftle * std_mask_all_eddies)
    r_all_eddies_list.append(r_all_eddies)

    r_contour_anticyclone = cov_ftle_mask_contour_anticyclone / (std_ftle * std_mask_contour_anticyclone)
    r_contour_anticyclone_list.append(r_contour_anticyclone)
    r_contour_cyclone = cov_ftle_mask_contour_cyclone / (std_ftle * std_mask_contour_cyclone)
    r_contour_cyclone_list.append(r_contour_cyclone)
    r_contour_all_eddies = cov_ftle_mask_contour_all_eddies / (std_ftle * std_mask_contour_all_eddies)
    r_contour_all_eddies_list.append(r_contour_all_eddies)


r_anticyclone_mean = np.mean(np.asarray(r_anticyclone_list))

r_cyclone_mean = np.mean(np.asarray(r_cyclone_list))

r_all_eddies_mean = np.mean(np.asarray(r_all_eddies_list))

r_contour_anticyclone_mean = np.mean(np.asarray(r_contour_anticyclone_list))

r_contour_cyclone_mean = np.mean(np.asarray(r_contour_cyclone_list))

r_contour_all_eddies_mean = np.mean(np.asarray(r_contour_all_eddies_list))



f = plt.figure(figsize=(22, 12))
ax = plt.axes()


ax.plot(date_list, r_anticyclone_list, "rx", markersize=2)

ax.plot(date_list, r_contour_anticyclone_list, "ro", markersize=0.5)

ax.plot(date_list, r_cyclone_list, "bx", markersize=0.5)
ax.plot(date_list, r_contour_cyclone_list, "bo", markersize=0.5)
ax.plot(date_list, r_all_eddies_list, "gx", markersize=0.5)
ax.plot(date_list, r_contour_all_eddies_list, "go", markersize=0.5)


"""