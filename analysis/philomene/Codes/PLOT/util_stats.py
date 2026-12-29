import os
import code_py.SST_figures.PLOT.util_eddies as util_eddies
from shapely.geometry import MultiPoint, Polygon, Point
import numpy as np
from scipy.ndimage import binary_fill_holes
from shapely.ops import unary_union
from contextlib import redirect_stdout
import os
from datetime import datetime, timedelta, date
import glob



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


def get_date(d_index, base_date=date(1950, 1, 1)):
    """
    Convertit un index de jour en une date.
    Args:
        d_index (int): index du jour
        base_date (datetime, optional): date correspondant à l'index 0. Par défaut 1950-01-01.
    """
    return base_date + timedelta(days=d_index)

def get_index(d,d_ref=datetime(1950, 1, 1)):
    """
    Convertit une date en un index de jour.
    Args:
        d : date du jour sous forme d'un datetime
        d_ref : date correspondant à l'index 0. Par défaut 1950-01-01.
    """
    delta = d - d_ref
    return delta.days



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

