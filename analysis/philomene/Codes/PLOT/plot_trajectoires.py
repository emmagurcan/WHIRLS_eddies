#!/home/pschmode/miniconda3/envs/lamta/bin/python

from netCDF4 import Dataset
from lamta.Load_nc import loadCMEMSuv_modified
import datetime as dt
from FTLE.Python.util_stats import * # à avoir dans le même répertoire que le code
from lamta.Diagnostics import ParticleSet, Lagrangian
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import numpy as np
import warnings

warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    module="shapely"
)



# Zone spatiale d'intéret
window = [5.69, -44.52, 28.22, -31.35] 
lon_min, lat_min, lon_max, lat_max = window


# Définition des dates de début et de fin en fonction des fichiers disponibles (ici de 1993-01-01 à 2024-12-31)
start_date = get_index(dt.datetime(2023, 1, 1))
end_date = get_index(dt.datetime(2023, 1, 10))

all_days = []

for d_index in range(start_date, end_date + 1): # On boucle sur le temps
    # Day au format YYYYMMDD
    date_datetime = str(get_date(d_index))
    annee, mois, jour = date_datetime[:4], date_datetime[5:7], date_datetime[8:10]
    all_days .append((annee, mois, jour))

# Dictionnaire des noms de variable
variable_name = {'longitude':'longitude','latitude':'latitude','u':'ugos','v':'vgos'}

# Selectionner le fichier de la date correspondante
data_dir = "/proju/lmd-oce/data/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411/"
data = loadCMEMSuv_modified(all_days, data_dir, variable_name, unit = 'deg/d')



# Set initial particle on regular grid data object is saved in pset object 
#(see ParticleSet.ipynb)
nb_days = len(all_days) - 1 # On cherche le nombre de jour où l'on va calculer la trajectoire de la particule
lon_initial = [16, 20] # bornes de longitude initiales
lat_initial = [-40, -36] # bornes de latitude initiales (attention en négatif dans l'hémisphère Sud !!)
delta_0 = 2 # Delta de longitude et de latitude initiales
day_end = str(get_date(end_date)) # Dernier jour de la liste de jour où la trajectoire est calculée
pset = ParticleSet.from_grid(nb_days, lon_initial, lat_initial, delta_0, day_end, fieldset = data)



## Trajectories advected with RK4 using ocean data
# default advection is backward (see Advection.ipynb)
numstep = 20
# for ocean experiment coordinates must be spherical 
trj = pset.rk4flat(Lagrangian.interpf,numstep,coordinates='spherical')


# On trace la figure

lat = np.asarray(data["lat"])
lon = np.asarray(data["lon"])
Y, X = np.meshgrid(lat, lon)  # shapes: (nlon, nlat)  <-- same as your Basemap code

u0 = np.asarray(data["u"][0, :, :])
v0 = np.asarray(data["v"][0, :, :])


if u0.shape != X.shape:
    if u0.T.shape == X.shape:
        u0 = u0.T
        v0 = v0.T
    else:
        raise ValueError(f"Cannot align u/v with grid: grid={X.shape}, u0={u0.shape}")


fig = plt.figure()
ax = plt.axes(projection=ccrs.Mercator())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

ax.add_feature(cfeature.LAND, facecolor="0.83", edgecolor="none", zorder= 5)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=101)


gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, linestyle="--", color="0.5")
gl.top_labels = False
gl.right_labels = False
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlocator = MultipleLocator(2)
gl.ylocator = MultipleLocator(2)



skip = 2
ax.quiver(X[::skip, ::skip], Y[::skip, ::skip], u0[::skip, ::skip], v0[::skip, ::skip], transform=ccrs.PlateCarree(), scale=40, color="k", zorder=1)


trjx = np.asarray(trj["trjx"])
trjy = np.asarray(trj["trjy"])


# Ensure (ntime, ntraj) using the *real* ntime from your list-of-steps structure
ntime = len(trj["trjx"]) if isinstance(trj["trjx"], (list, tuple)) else None
if ntime is not None and trjx.ndim == 2 and trjx.shape[0] != ntime and trjx.shape[1] == ntime:
    trjx = trjx.T
    trjy = trjy.T

ax.plot(trjx, trjy, transform=ccrs.PlateCarree(), zorder=2)

ax.plot(trjx[-2, :], trjy[-2, :], "bx", transform=ccrs.PlateCarree(), zorder=3, label = "start")
ax.plot(trjx[0, :], trjy[0, :], "rx", transform=ccrs.PlateCarree(), zorder=4, label = "end")
ax.legend(loc="upper right")  # coin supérieur droit

plt.savefig("/home/pschmode/FTLE/Figures/trajectoires_exemple.png", dpi=200, bbox_inches="tight")
plt.show()

print("FIN ALGORITHME")
