#!/usr/bin/env python3

import numpy as np
import datetime as dt
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import maximum_filter
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from cmcrameri import cm 
from global_land_mask import globe
import matplotlib.lines as mlines
from code_py.SST_figures.PLOT.util_eddies import *
from code_py.SST_figures.PLOT.util_stats import *


def respecte_A(lambda1_ij, lambda2_ij):
    if (lambda2_ij - lambda1_ij) > 1e-8 and lambda2_ij > 1: # avec les float lambda1_ij et lambda2_ij quasi toujours != alors on mets plutot un critère qu'ils soient différents d'au moins 1e-8
        return True
    else:
        return False

def respecte_B(vp2_ij_x, vp2_ij_y, lap_prodx_ij, lap_prody_ij):
    dot_prod = (vp2_ij_x * lap_prodx_ij) + (vp2_ij_y * lap_prody_ij)
    if dot_prod > 0:
        return False
    else:
        return True
    

def out_of_boundaries(lon, lat, lon_min, lon_max, lat_min, lat_max):
    if lon_min < lon and lon < lon_max and lat_min < lat and lat < lat_max:
        return False
    else:
        return True

def rk4_step(y, x, f_old_interpole, sign):
    k1 = sign * f_old_interpole([y, x])[0]

    k2 = sign * f_old_interpole([y + h/2*k1[0], x + h/2*k1[1]])[0]

    k3 = sign * f_old_interpole([y + h/2*k2[0], x + h/2*k2[1]])[0]

    k4 = sign * f_old_interpole([y + h*k3[0], x + h*k3[1]])[0]

    x_new = x + h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
    y_new = y + h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
    return y_new, x_new

def distance_sphere(lon1, lat1, lon2, lat2):
    """
    La fonction haversine donne la distance en kilomètres entre deux positions
    données en lon/lat (degrés). Ne renvoie jamais NaN.
    """
    lat1_rad = lat1 * (np.pi / 90)
    lat2_rad = lat2 * (np.pi / 90)
    lon1_rad = lon1 * (np.pi / 90)
    lon2_rad = lon2 * (np.pi / 90)

    somme = np.sin((lat2_rad - lat1_rad)/2) ** 2 + np.cos(lat1_rad)*np.cos(lat2_rad)*(np.sin((lon2_rad - lon1_rad)/2) ** 2)
    if somme < 0:
        somme = 0

    c = np.arcsin(np.sqrt(somme))

    distance = 2 * R * c  # distance en kilomètres

    return distance

def local_max(array, rayon):
    size = int(2 * rayon + 1)
    
    # max dans un carré de coté = size
    max_filtered = maximum_filter(array, size=size, mode='nearest')

    return array == max_filtered


def sort_maxima(values, positions):
    """
    Trie les maxima par ordre décroissant
    """
    order = np.argsort(-values)  # décroissant
    return values[order], positions[order]

def is_far_enough(occupe, lon, lat, radius):
    i = int(np.argmin(np.abs(lat_i_1D - lat)))
    j = int(np.argmin(np.abs(lon_i_1D - lon)))

    i_min = max(0, i - radius)
    i_max = min(Ny, i + radius + 1)
    j_min = max(0, j - radius)
    j_max = min(Nx, j + radius + 1)

    # extrait voisinage
    neighborhood = occupe[i_min:i_max, j_min:j_max]

    # si aucun True → c'est bon
    return not np.any(neighborhood)

def mark_neighborhood(occupe, lon, lat, radius):

    i = np.argmin(np.abs(lat_i_1D - lat))
    j = np.argmin(np.abs(lon_i_1D - lon))
    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            if di**2 + dj**2 <= radius**2:
                ii = i + di
                jj = j + dj
                if 0 <= ii < Ny and 0 <= jj < Nx:
                    occupe[ii, jj] = True
    

#### ======================================================
#### Constante du programme
#### ======================================================

R = 6371  # rayon de la Terre en kilomètres
lf = 1 # erreur max acceptée de condition A ou B non respectée en kilomètres
h = 0.01 # en degré de lon ou lat
l_min = 0 # longueur minimale d'une LCS en kilomètres
rayon_mask = 0 # nombre de colonnes/lignes défissant le rayon du carré d'un voisinage local

#### ======================================================
#### Zone spatiale d'intéret
#### ======================================================
window = [5.69, -44.52, 28.22, -31.35]
lon_min, lat_min, lon_max, lat_max = window

bornes_lon = [lon_min, lon_max] # bornes de longitude initiales
bornes_lat = [lat_min, lat_max] # bornes de latitude initiales (attention en négatif dans l'hémisphère Sud !!)
delta_grille = 0.04 # Delta de longitude et de latitude initiales ---> on pose une particule tous les 0.04 °
lon_i_1D, lat_i_1D = np.arange(bornes_lon[0], bornes_lon[1], delta_grille), np.arange(bornes_lat[0], bornes_lat[1], delta_grille)

Nx, Ny = len(lon_i_1D), len(lat_i_1D)

lon_i_2D_deg, lat_i_2D_deg = np.tile(lon_i_1D, (Ny, 1)), np.tile(lat_i_1D, (Nx, 1)).T # en °
lat_i_2D = np.deg2rad(lat_i_2D_deg) # en rad
lon_i_2D = np.deg2rad(lon_i_2D_deg) # en rad

lon_i_2D_interpole = RegularGridInterpolator((lat_i_1D, lon_i_1D), lon_i_2D_deg, method="linear", bounds_error=False, fill_value=np.nan)
lat_i_2D_interpole = RegularGridInterpolator((lat_i_1D, lon_i_1D), lat_i_2D_deg, method="linear", bounds_error=False, fill_value=np.nan)


#### ======================================================
#### Date
#### ======================================================
annee, mois, jour = "2023", "06", "29"
date = dt.datetime(int(annee), int(mois), int(jour))


#### ======================================================
#### Importation des trajectoires
#### ======================================================
traj_dir = "/data/pschmode/TRAJECTOIRES/"
traj_file = traj_dir + annee + "/" + mois + "/traj_" + annee + mois +  jour + ".nc"
traj_data = xr.open_dataset(traj_file)

lon_f_2D, lat_f_2D = traj_data["lon_finale"].values, traj_data["lat_finale"].values


#### ======================================================
#### Calcul du gradient de flux en coordonnées sphériques sans unité
#### ======================================================

X_f = R * np.sin(lat_f_2D) * np.cos(lon_f_2D) # en kilomètres
Y_f = R * np.sin(lat_f_2D) * np.sin(lon_f_2D) # en kilomètres

d_lonf_dlon = np.full((Ny, Nx), np.nan)
d_lonf_dlon[:, 1:-1] = ((X_f[:, 2:] - X_f[:, :-2]) / ((lon_i_2D[:, 2:] - lon_i_2D[:, :-2])*( R * np.cos(lat_i_2D[:, 1:-1])))) - ((Y_f[:, 1:-1] * np.tan(lat_i_2D[:, 1:-1])) / R)
d_lonf_dlon[:, 0] = ((X_f[:, 1] - X_f[:, 0]) / ((lon_i_2D[:, 1] - lon_i_2D[:, 0])*( R * np.cos(lat_i_2D[:, 0])))) - ((Y_f[:, 0] * np.tan(lat_i_2D[:, 0])) / R)
d_lonf_dlon[:, -1] = ((X_f[:, -1] - X_f[:, -2]) / ((lon_i_2D[:, -1] - lon_i_2D[:, -2])*( R * np.cos(lat_i_2D[:, -1])))) - ((Y_f[:, -1] * np.tan(lat_i_2D[:, -1])) / R)


d_lonf_dlat = np.full((Ny, Nx), np.nan)
d_lonf_dlat[1:-1, :] = (X_f[2:, :] - X_f[:-2, :]) / (R * (lat_i_2D[2:, :] - lat_i_2D[:-2, :]))
d_lonf_dlat[0, :] = (X_f[1, :] - X_f[0, :]) / (R * (lat_i_2D[1, :] - lat_i_2D[0, :]))
d_lonf_dlat[-1, :] = (X_f[-1, :] - X_f[-2, :]) / (R * (lat_i_2D[-1, :] - lat_i_2D[-2, :]))

d_latf_dlon = np.full((Ny, Nx), np.nan)
d_latf_dlon[:, 1:-1] = ((Y_f[:, 2:] - Y_f[:, :-2]) / ((lon_i_2D[:, 2:] - lon_i_2D[:, :-2])*( R * np.cos(lat_i_2D[:, 1:-1])))) + ((X_f[:, 1:-1] * np.tan(lat_i_2D[:, 1:-1])) / R)
d_latf_dlon[:, 0] = ((Y_f[:, 1] - Y_f[:, 0]) / ((lon_i_2D[:, 1] - lon_i_2D[:, 0])*( R * np.cos(lat_i_2D[:, 0])))) + ((X_f[:, 0] * np.tan(lat_i_2D[:, 0])) / R)
d_latf_dlon[:, -1] = ((Y_f[:, -1] - Y_f[:, -2]) / ((lon_i_2D[:, -1] - lon_i_2D[:, -2])*( R * np.cos(lat_i_2D[:, -1])))) + ((X_f[:, -1] * np.tan(lat_i_2D[:, -1])) / R)

d_latf_dlat = np.full((Ny, Nx), np.nan)
d_latf_dlat[1:-1, :] = (Y_f[2:, :] - Y_f[:-2, :]) / (R * (lat_i_2D[2:, :] - lat_i_2D[:-2, :]))
d_latf_dlat[0, :] = (Y_f[1, :] - Y_f[0, :]) / (R * (lat_i_2D[1, :] - lat_i_2D[0, :]))
d_latf_dlat[-1, :] = (Y_f[-1, :] - Y_f[-2, :]) / (R * (lat_i_2D[-1, :] - lat_i_2D[-2, :]))


#### ======================================================
#### Calcul du tenseur de Green-Cauchy : C = (DΦ)^T (transposée) * DΦ de taille (Ny * Nx)
#### ======================================================
Cxx = d_lonf_dlon** 2 + d_latf_dlon** 2
Cyy = d_lonf_dlat ** 2 + d_latf_dlat ** 2
Cxy = (d_lonf_dlon * d_lonf_dlat) + (d_latf_dlat * d_latf_dlon)
Cyx = Cxy # tenseur symétrique

#### ======================================================
#### Calcul des valeurs propres : λ1 ≤ λ2 
#### ======================================================
trace = Cxx + Cyy
det = Cxx*Cyy - Cxy**2
disc = trace**2 - 4*det
disc[disc < 0] = 0
discriminant = np.sqrt(disc) # racine du discriminant du polynome caractéristique

lambda1 = 0.5 * (trace - discriminant)
lambda2 = 0.5 * (trace + discriminant)

lambda1_interpole = RegularGridInterpolator((lat_i_1D, lon_i_1D), lambda1, method="linear", bounds_error=False, fill_value=np.nan)
lambda2_interpole = RegularGridInterpolator((lat_i_1D, lon_i_1D), lambda2, method="linear", bounds_error=False, fill_value=np.nan)


#### ======================================================
#### Calcul des vecteurs propres associées à λ1 et λ2
#### ======================================================
vp_x = 2*Cxy
vp_y = Cyy - Cxx + discriminant

norm = np.sqrt(vp_x**2 + vp_y**2)
norm[norm == 0] = 1.0 # éviter division par zéro

vp2 = np.zeros((Ny, Nx) + (2,)) # tableau 2D où à chaque position i, j est enregistré un vecteur (1 ligne, 2 colonnes)
vp2[...,0] = vp_x / norm
vp2[...,1] = vp_y / norm

vp1 = np.zeros((Ny, Nx) + (2,))
vp1[...,0] = -vp2[...,1]
vp1[...,1] = vp2[...,0]

vp1_interpole = RegularGridInterpolator((lat_i_1D, lon_i_1D), vp1, method="linear", bounds_error=False, fill_value=np.nan)
vp2_interpole = RegularGridInterpolator((lat_i_1D, lon_i_1D), vp2, method="linear", bounds_error=False, fill_value=np.nan)

#### ======================================================
#### Calcul du laplacien du produit lambda2 * vp2
#### ======================================================
prodx = np.zeros((Ny, Nx))
prody = np.zeros((Ny, Nx))

prodx = lambda2 * vp2[..., 0]
prody = lambda2 * vp2[..., 1]

d_prodx2_d2lon = np.full((Ny, Nx), np.nan)
d_prodx2_d2lon[:, 1:-1] = (prodx[:, 2:] - 2 * prodx[:, 1:-1] + prodx[:, :-2]) / (R * np.cos(lat_i_2D[:, 1:-1]) * delta_grille) ** 2
d_prodx2_d2lon[:, 0] = (prodx[:, 2] - 2 * prodx[:, 1] + prodx[:, 0]) / (R * np.cos(lat_i_2D[:, 0]) * delta_grille) ** 2
d_prodx2_d2lon[:, -1] = (prodx[:, -1] - 2 * prodx[:, -2] + prodx[:, -3]) / (R * np.cos(lat_i_2D[:, -1]) * delta_grille) ** 2

d_prodx2_d2lat = np.full((Ny, Nx), np.nan)
d_prodx2_d2lat[1:-1, :] = (prodx[2:, :] - 2 * prodx[1:-1, :] + prodx[:-2, :]) / (R * delta_grille) ** 2
d_prodx2_d2lat[0, :] = (prodx[2, :] - 2 * prodx[1, :] + prodx[0, :]) / (R * delta_grille) ** 2
d_prodx2_d2lat[-1, :] = (prodx[-1, :] - 2 * prodx[-2, :] + prodx[-3, :]) / (R * delta_grille) ** 2

d_prody2_d2lon = np.full((Ny, Nx), np.nan)
d_prody2_d2lon[:, 1:-1] = (prody[:, 2:] - 2 * prody[:, 1:-1] + prody[:, :-2]) / (R * np.cos(lat_i_2D[:, 1:-1]) * delta_grille) ** 2
d_prody2_d2lon[:, 0] = (prody[:, 2] - 2 * prody[:, 1] + prody[:, 0]) / (R * np.cos(lat_i_2D[:, 0]) * delta_grille) ** 2
d_prody2_d2lon[:, -1] = (prody[:, -1] - 2 * prody[:, -2] + prody[:, -3]) / (R * np.cos(lat_i_2D[:, -1]) * delta_grille) ** 2

d_prody2_d2lat = np.full((Ny, Nx), np.nan)
d_prody2_d2lat[1:-1, :] = (prody[2:, :] - 2 * prody[1:-1, :] + prody[:-2, :]) / (R * delta_grille) ** 2
d_prody2_d2lat[0, :] = (prody[2, :] - 2 * prody[1, :] + prody[0, :]) / (R * delta_grille) ** 2
d_prody2_d2lat[-1, :] = (prody[-1, :] - 2 * prody[-2, :] + prody[-3, :]) / (R * delta_grille) ** 2

d_prodx_dlon = np.full((Ny, Nx), np.nan)
d_prodx_dlon[:, 1:-1] = (prodx[:, 2:] - prodx[:, :-2]) / (2 * delta_grille)
d_prodx_dlon[:, 0] = (prodx[:, 1] - prodx[:, 0]) / (delta_grille)
d_prodx_dlon[:, -1] = (prodx[:, -1] - prodx[:, -2]) / (delta_grille)

d_prody_dlon = np.full((Ny, Nx), np.nan)
d_prody_dlon[:, 1:-1] = (prody[:, 2:] - prody[:, :-2]) / (2 * delta_grille)
d_prody_dlon[:, 0] = (prody[:, 1] - prody[:, 0]) / (delta_grille)
d_prody_dlon[:, -1] = (prody[:, -1] - prody[:, -2]) / (delta_grille)

d_prody_dlat = np.full((Ny, Nx), np.nan)
d_prody_dlat[1:-1, :] = (prody[2:, :] - prody[:-2, :]) / (2 * delta_grille)
d_prody_dlat[0, :] = (prody[1, :] - prody[0, :]) / (delta_grille)
d_prody_dlat[-1, :] = (prody[-1, :] - prody[-2, :]) / (delta_grille)

d_prodx_dlat = np.full((Ny, Nx), np.nan)
d_prodx_dlat[1:-1, :] = (prodx[2:, :] - prodx[:-2, :]) / (2 * delta_grille)
d_prodx_dlat[0, :] = (prodx[1, :] - prodx[0, :]) / (delta_grille)
d_prodx_dlat[-1, :] = (prodx[-1, :] - prodx[-2, :]) / (delta_grille)


lap_prodx = np.full((Ny, Nx), np.nan)
lap_prodx = d_prodx2_d2lon + d_prodx2_d2lon - ((np.tan(lat_i_2D) * d_prodx_dlat) / R**2) - ((2 * np.tan(lat_i_2D) * d_prody_dlon) / R**2)

lap_prody = np.full((Ny, Nx), np.nan)
lap_prody = d_prody2_d2lon + d_prody2_d2lon - ((np.tan(lat_i_2D) * d_prody_dlat) / R**2) - ((2 * np.tan(lat_i_2D) * d_prodx_dlon) / R**2)

lap_prodx_interpole = RegularGridInterpolator((lat_i_1D, lon_i_1D), lap_prodx, method="linear", bounds_error=False, fill_value=np.nan)
lap_prody_interpole = RegularGridInterpolator((lat_i_1D, lon_i_1D), lap_prody , method="linear", bounds_error=False, fill_value=np.nan)


#### ======================================================
#### Importation des ftle
#### ======================================================
ftle_dir = "/data/pschmode/FTLE/"
ftle_file = ftle_dir + annee + "/" + mois + "/ftle_" + annee+mois+jour + ".nc"
champ_ftle = xr.open_dataset(ftle_file)["ftle"]


mask = local_max(lambda2, rayon_mask)
pos_mask = np.argwhere(mask)

lambda2_mask = lambda2[mask]

order = np.argsort(-lambda2_mask)

pos_l2_max_sorted = pos_mask[order]
l2_max_sorted = lambda2_mask[order]

occupe = np.zeros((Ny, Nx), dtype=bool)


#### ======================================================
#### Parcourt de la grille
#### ======================================================

k = -1
lon_LCS_list = []
lat_LCS_list = []
l = []
mean_l2 = []

alpha = ((lambda2 - lambda1) / (lambda2 + lambda1))

f_old = np.zeros((Ny, Nx) + (2,))
f_old[..., 0], f_old[..., 1] = alpha* vp1[..., 0], alpha * vp1[..., 1]
f_old_interpole = RegularGridInterpolator((lat_i_1D, lon_i_1D), f_old, method="linear", bounds_error=False, fill_value=np.nan)

print(len(l2_max_sorted))

for i in range(len(l2_max_sorted)):
    print(i)
    
    y, x = pos_l2_max_sorted[i]

    if respecte_A(lambda1[y, x], lambda2[y, x]): # Condition A

        if respecte_B(vp2[y, x, 0], vp2[y, x, 1], lap_prodx[y, x], lap_prody[y, x]):# Condition B

            L = 0
            n = 1
            k = k + 1
            lon, lat = lon_i_1D[x], lat_i_1D[y]
            lon_LCS_list.append([])
            lon_LCS_list[k].append(lon)

            lat_LCS_list.append([])
            lat_LCS_list[k].append(lat)

            f_old_ij = f_old[y, x]


            while L < lf and not out_of_boundaries(lon_i_2D_interpole([lat, lon])[0], lat_i_2D_interpole([lat, lon])[0], lon_min, lon_max, lat_min, lat_max):
                if globe.is_land(lat, lon):
                    print("raison 0")
                    break

                f_new_ij = f_old_interpole([lat, lon])[0]
                sign = np.sign(f_old_ij[0]*f_new_ij[0] + f_old_ij[1]*f_new_ij[1])
                f_new_ij = sign * f_new_ij
                lat_new, lon_new = rk4_step(lat, lon, f_old_interpole, sign)
                if lat_new == np.nan or lon_new == np.nan:
                    print("raison 1")
                    break
                if out_of_boundaries(lon_new, lat_new, lon_min, lon_max, lat_min, lat_max):
                    print("raison 2")
                    break

                if respecte_A(lambda1_interpole([lat_new, lon_new])[0], lambda2_interpole([lat_new, lon_new])[0]) and respecte_B(vp2_interpole([lat_new, lon_new])[0][0], vp2_interpole([lat_new, lon_new])[0][1], lap_prodx_interpole([lat_new, lon_new])[0], lap_prody_interpole([lat_new, lon_new])[0]):
                    L = 0
                else:
                    L = L + distance_sphere(lon, lat, lon_new, lat_new)
                
                if lat_new in lat_LCS_list[k] and lon_new in lon_LCS_list[k]:
                    print("raison 3")
                    break
                 
                lon_LCS_list[k].append(lon_new)
                lat_LCS_list[k].append(lat_new)

                lat, lon = lat_new, lon_new
                f_old_ij = f_new_ij
                n = n + 1

            longueur_k = np.sum([distance_sphere(lon_LCS_list[k][i], lat_LCS_list[k][i], lon_LCS_list[k][i + 1], lat_LCS_list[k][i + 1]) for i in range(len(lat_LCS_list[k]) - 1)])
            l.append(longueur_k)
            
            if longueur_k == 0:
                mean_l2_k = 0
            else:
                mean_l2_k = np.sum([lambda2_interpole([lat_LCS_list[k][i], lon_LCS_list[k][i]]) for i in range(len(lat_LCS_list[k]))]) / longueur_k
            mean_l2.append(mean_l2_k)


# Initialisation de la figure
fig = plt.figure(figsize = (10, 6))
ax = plt.axes(projection=ccrs.Mercator())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor="0.83", zorder=3)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=4)

# On met en place une grille 
X, Y = np.meshgrid(lon_i_1D, lat_i_1D)  # lon/lat grid
"""
# On trace le FTLE sur la carte
pcm = ax.pcolormesh(X, Y, champ_ftle, transform=ccrs.PlateCarree(), cmap=cm.batlow, zorder=1, shading="auto")
"""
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

l_min = 0.3 * np.max(l)
print("l_min = ", l_min)

"""
# On ajoute la colorbar des FTLE
plt.colorbar(pcm, ax=ax, label=r'FTLE (days$^{-1}$)')
"""
for j in range(k + 1):
    if l[j] > l_min:
        print("Plot 1")
        ax.plot(lon_LCS_list[j], lat_LCS_list[j], color = "k", linestyle = '-' ,linewidth=0.5, zorder = 4, transform=ccrs.PlateCarree())
    """
    elif j == k:
        if l[j] > l_min and mean_l2[j] >= mean_l2[j - 1]:
            print("Plot 2")
            ax.plot(lon_LCS_list[j], lat_LCS_list[j], color = "k",linestyle = '-' ,linewidth=0.5, zorder = 4, transform=ccrs.PlateCarree())
    else:
        if l[j] > l_min and mean_l2[j] >= mean_l2[j - 1] and mean_l2[j] >= mean_l2[j + 1]:
            print("Plot 3")
            ax.plot(lon_LCS_list[j], lat_LCS_list[j], color = "k", linestyle = '-' ,linewidth=0.5, zorder = 4, transform=ccrs.PlateCarree())
    """

ax.set_title("FTLE backward (10 days) and attractive LCS on " + date.strftime("%Y-%m-%d") + ": lf = " + str(lf) + " km, lmin = " + str(l_min) + " km")
ax.legend(handles=[handle_cyclone, handle_anticyclone, handle_outermost, handle_maxspeed], loc='upper right', fontsize=5, markerscale=0.8, handlelength=2, labelspacing=0.3, borderpad=0.4)


plt.savefig("/home/pschmode/FTLE/Figures/variational_LCS_map_on_"+ date.strftime("%Y-%m-%d") +".png", dpi=200, bbox_inches="tight")





