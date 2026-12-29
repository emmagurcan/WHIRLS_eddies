import os
import Codes.STATISTIQUES.util_eddies as util_eddies
from shapely.geometry import MultiPoint, Polygon, Point
import numpy as np
from scipy.ndimage import binary_fill_holes
from shapely.ops import unary_union
from contextlib import redirect_stdout
import os
from datetime import datetime, timedelta, date
import glob
from matplotlib import patches
import json
import sys
import itertools
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature



def select_ishapes(
    d, SHPC: util_eddies.SHPC_class, orientation: str, window: list = None
):
    """Select ishapes at date d and in window."""

    i_slice, ishape_list = SHPC.ishape_range(d, orientation)

    if i_slice is None:
        ishape_list_filt = []
    elif window is None:
        ishape_list_filt = ishape_list
    else:
        ishape_list_filt = []
        reader = SHPC.get_reader(i_slice, orientation, layer="extremum")

        for ishape in ishape_list:
            points = reader.shape(ishape).points[0]
            if util_eddies.in_window(points, window):
                ishape_list_filt.append(ishape)

    return i_slice, ishape_list_filt



def get_month_indices(start_idx, end_idx, months, base_date=datetime(1950, 1, 1)):
    """
    Retourne la liste des indices des jours dont le mois est dans `months`,
    entre start_idx et end_idx (inclus), en supposant que start_idx correspond
    à base_date + start_idx jours.
    
    Args:
        start_idx (int): index de début
        end_idx (int): index de fin
        months (list of int): liste de mois à sélectionner (1=janvier, ..., 12=décembre)
        base_date (datetime, optional): date correspondant à l'index 0. Par défaut 1957-01-01.
        
    Returns:
        list: indices des jours correspondant aux mois spécifiés
    """
    indices = []
    for idx in range(start_idx, end_idx + 1):
        date = base_date + timedelta(days=idx)
        if date.month in months:
            indices.append(idx)
    return indices


def get_days_indices(start_idx, end_idx, months, years,base_date=datetime(1950, 1, 1)):
    """
    Retourne la liste des indices des jours dont le mois est dans `months`,
    et l'année est dans `years`, entre start_idx et end_idx (inclus), en supposant que start_idx correspond
    à base_date + start_idx jours.
    
    Args:
        start_idx (int): index de début
        end_idx (int): index de fin
        months (list of int): liste de mois à sélectionner (1=janvier, ..., 12=décembre)
        years (list of int): liste des années à sélectionner
        base_date (datetime, optional): date correspondant à l'index 0. Par défaut 1950-01-01.
        
    Returns:
        list: indices des jours correspondant aux mois spécifiés
    """
    indices = []
    for idx in range(start_idx, end_idx + 1):
        date = base_date + timedelta(days=idx)
        if date.month in months and date.year in years:
            indices.append(idx)
    return indices


def get_date(d_index, base_date=datetime(1950, 1, 1)):
    """
    Convertit un index de jour en une date.
    Args:
        d_index (int): index du jour
        base_date (datetime, optional): date correspondant à l'index 0. Par défaut 1950-01-01.
    """
    return base_date + timedelta(days=d_index)



def get_sat_file_path(sat_repo, day_index, base_date=datetime(1950, 1, 1)):
    """
    Génère le chemin du fichier satellite pour un index de jour donné.
    Args:
        sat_repo (str): répertoire de base des données satellite
        day_index (int): index du jour
        base_date (datetime, optional): date correspondant à l'index 0. Par défaut 1950-01-01.
    """

    d = get_date(day_index, base_date=base_date)


    # construction du motif
    pattern = os.path.join(
        sat_repo,
        f"{d.strftime('%Y')}",
        f"{d.strftime('%m')}",
        f"dt_global_allsat_phy_l4_{d.strftime('%Y')}{d.strftime('%m')}{d.strftime('%d')}_*.nc")

    # recherche du fichier correspondant
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"Aucun fichier trouvé pour {pattern}")
    return files[0]  # retourne le premier fichier correspondant


def get_index(d,d_ref=date(1950, 1, 1)):
    
    delta = d - d_ref
    return delta.days




def get_extr_coord(traj, e_overestim, SHPC, orientation, date_range=None):
    x_list = []
    y_list = []

    for node in traj:
        if date_range is None:
            i_slice, ishape = SHPC.comp_ishape_n(node, e_overestim, orientation)
            shape = SHPC.get_reader(i_slice, orientation, layer="extremum").shape(ishape)
            x_list.append(shape.points[0][0])
            y_list.append(shape.points[0][1])
        else:
            i_slice, ishape = SHPC.comp_ishape_n_date_range(node, e_overestim, orientation, date_range)
            if i_slice is None or ishape is None:
                continue
  

            shape = SHPC.get_reader(i_slice, orientation, layer="extremum").shape(ishape)
            x_list.append(shape.points[0][0])
            y_list.append(shape.points[0][1])

            
    return x_list, y_list

def plot_single_traj(
    traj,
    e_overestim,
    SHPC,
    orientation,
    ax,
    src_crs,
    annotate_flag,
    color,
    color_initial,
    arrows,
    date_range=None,
):
    x, y = get_extr_coord(traj, e_overestim, SHPC, orientation,date_range)
    if len(x) == 0 or len(y) == 0:
        return 0


    if arrows:
        # Markers at eatch point and arrows between points, all in the
        # same color

        ax.plot(
            x,
            y,
            marker="o",
            linestyle="",
            markersize=2,
            color=color,
            transform=src_crs,
        )

        # We do not use quiver because it does not work easily with a
        # projection and angles="xy", scale_units="xy", scale=1.
        for i in range(len(x) - 1):
            # Do not use argument transform of FancyArrowPatch because
            # it does not work with ccrs.Geodetic().
            posA = ax.projection.transform_point(x[i], y[i], src_crs)
            posB = ax.projection.transform_point(x[i + 1], y[i + 1], src_crs)
            arrow = patches.FancyArrowPatch(
                posA, posB, arrowstyle="-|>", color=color, mutation_scale=10
            )
            ax.add_patch(arrow)
    else:
        # Marker at the initial point only, with a different color, no arrows
        ax.plot(x, y, color, linewidth=0.5, transform=src_crs)
        ax.plot(
            x[0],
            y[0],
            marker="s",
            markersize=2,
            color=color_initial,
            transform=src_crs,
        )

    if annotate_flag:
        ax.annotate(
            str(traj[0]),
            ax.projection.transform_point(x[0], y[0], src_crs),
            xytext=(3 * random.random(), 3 * random.random()),
            textcoords="offset points",
        )

    return 1


def get_duration(traj_list, e_overestim):
    duration_list = []

    for traj in traj_list:
        init_date = util_eddies.node_to_date_eddy(
            traj[0], e_overestim, only_date=True
        )
        final_date = util_eddies.node_to_date_eddy(
            traj[-1], e_overestim, only_date=True
        )
        duration_list.append(final_date - init_date)

    return np.array(duration_list)