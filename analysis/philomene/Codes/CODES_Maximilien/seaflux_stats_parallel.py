Codes/STATISTIQUES/util_stats.pyimport xarray as xr
import numpy as np
from shapely.geometry import shape, mapping
import glob
from datetime import datetime

import Codes.STATISTIQUES.util_eddies as util_eddies
import sys
import os
import rasterio
from rasterio import features
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from pathlib import Path
import calendar
from scipy.ndimage import gaussian_filter

# =========================================================
# GLOBAL PARAMETERS
# =========================================================

shpc_dir = "/data/mwemaere/filtered_eddies/"

lat_min, lat_max = -39, -31.5
lon_min, lon_max = 5.5, 19


# =========================================================
# FUNCTION : COMPUTE ANOMALIES
# =========================================================
def get_anomalies(date, ds_var, var_name, window):

    SHPC = util_eddies.SHPC_class(shpc_dir)

    d = (date - datetime(1950, 1, 1)).days

    lon_min, lat_min, lon_max, lat_max = window

    stderr_fileno = sys.stderr
    sys.stderr = open(os.devnull, 'w')

    var = ds_var[var_name][0, :, :].values

    res = ds_var.lon[1].item() - ds_var.lon[0].item()

    transform = rasterio.transform.from_origin(
        lon_min,
        lat_max,
        res,
        res
    )

    grid_cy = np.zeros(var.shape, dtype=np.float32)
    grid_anticy = np.zeros(var.shape, dtype=np.float32)

    geometries_anticy_ms = []
    geometries_anticy_oc = []
    geometries_cy_ms = []
    geometries_cy_oc = []

    # =====================================================
    # ANTICYCLONES
    # =====================================================

    i_slice_anticy, ishape_list_anticy = util_eddies.select_ishapes(
        d,
        SHPC,
        orientation='Anticyclones',
        window=[lon_min, lat_min, lon_max, lat_max]
    )

    reader_outer_anticy = SHPC.get_reader(
        i_slice_anticy,
        'Anticyclones',
        layer="outermost_contour"
    )

    reader_maxspeed_anticy = SHPC.get_reader(
        i_slice_anticy,
        'Anticyclones',
        layer="max_speed_contour"
    )

    for ishape_id in ishape_list_anticy:

        s = reader_outer_anticy.shape(
            ishape_id
        ).__geo_interface__

        geometries_anticy_oc.append(s)

        try:
            s = reader_maxspeed_anticy.shape(
                ishape_id
            ).__geo_interface__

        except:
            s = reader_outer_anticy.shape(
                ishape_id
            ).__geo_interface__

        geometries_anticy_ms.append(s)

    # =====================================================
    # CYCLONES
    # =====================================================

    i_slice_cy, ishape_list_cy = util_eddies.select_ishapes(
        d,
        SHPC,
        orientation='Cyclones',
        window=[lon_min, lat_min, lon_max, lat_max]
    )

    reader_outer_cy = SHPC.get_reader(
        i_slice_cy,
        'Cyclones',
        layer="outermost_contour"
    )

    reader_maxspeed_cy = SHPC.get_reader(
        i_slice_cy,
        'Cyclones',
        layer="max_speed_contour"
    )

    for ishape_id in ishape_list_cy:

        s = reader_outer_cy.shape(
            ishape_id
        ).__geo_interface__

        geometries_cy_oc.append(s)

        try:
            s = reader_maxspeed_cy.shape(
                ishape_id
            ).__geo_interface__

        except:
            s = reader_outer_cy.shape(
                ishape_id
            ).__geo_interface__

        geometries_cy_ms.append(s)

    # =====================================================
    # RASTERIZE
    # =====================================================

    mask_cy_ms = features.rasterize(
        geometries_cy_ms,
        out_shape=grid_cy.shape,
        transform=transform,
        fill=0,
        dtype=np.uint8
    )

    mask_cy_oc = features.rasterize(
        geometries_cy_oc,
        out_shape=grid_cy.shape,
        transform=transform,
        fill=0,
        dtype=np.uint8
    )

    mask_anticy_ms = features.rasterize(
        geometries_anticy_ms,
        out_shape=grid_anticy.shape,
        transform=transform,
        fill=0,
        dtype=np.uint8
    )

    mask_anticy_oc = features.rasterize(
        geometries_anticy_oc,
        out_shape=grid_anticy.shape,
        transform=transform,
        fill=0,
        dtype=np.uint8
    )

    # =====================================================
    # COMPUTE MEANS
    # =====================================================

    var_in_cyclones_ms = np.where(mask_cy_ms == 1, var, np.nan)
    var_in_cyclones_oc = np.where(mask_cy_oc == 1, var, np.nan)

    var_in_anticyclones_ms = np.where(mask_anticy_ms == 1, var, np.nan)
    var_in_anticyclones_oc = np.where(mask_anticy_oc == 1, var, np.nan)

    var_out_eddies_ms = np.where((1 - mask_anticy_ms - mask_cy_ms) == 1, var, np.nan)
    var_out_eddies_oc = np.where((1 - mask_anticy_oc - mask_cy_oc) == 1, var, np.nan)

    sys.stderr.close()
    sys.stderr = stderr_fileno

    mean_cy_ms = np.nanmean(var_in_cyclones_ms) 
    mean_cy_oc = np.nanmean(var_in_cyclones_oc) 

    mean_anti_ms = np.nanmean(var_in_anticyclones_ms)

    mean_anti_oc = np.nanmean(var_in_anticyclones_oc)

    mean_out_ms = np.nanmean(var_out_eddies_ms)
    mean_out_oc = np.nanmean(var_out_eddies_oc)

    return (
        mean_cy_ms,
        mean_anti_ms,
        mean_out_ms,
        mean_cy_oc,
        mean_anti_oc,
        mean_out_oc
    )




# =========================================================
# FUNCTION : PROCESS ONE DAY
# =========================================================

def process_day(args):

    year, month, day = args

    file = Path(
        f"/bdd/SeaFlux-CDR/NASA/{year}/"
        f"SeaFluxV3_Hourly_{year}{month:02d}{day:02d}.nc4"
    )

    if not file.exists():
        return None

    try:

        ds_sf = xr.open_dataset(
            file,
            engine="h5netcdf"
        )[["lhf"]]

    except:
        return None

    ds_sf = ds_sf.sel(
        lat=slice(lat_min, lat_max),
        lon=slice(lon_min, lon_max)
    )

    ds_sf = ds_sf.sortby("lat")

    # SOUTH
    south = get_anomalies(
        datetime(year, month, day),
        ds_sf,
        "lhf",
        window=[5.69, -41, 20, -37]
    )

    # NORTH
    north = get_anomalies(
        datetime(year, month, day),
        ds_sf,
        "lhf",
        window=[5.69, -37, 20, -32]
    )

    ds_sf.close()

    return south, north


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    # ============================================
    # BUILD DATE LIST
    # ============================================

    all_dates = []

    for year in range(1993, 2019):

        for month in range(6, 8):

            n_days = calendar.monthrange(year, month)[1]

            for day in range(1, n_days + 1):

                all_dates.append(
                    (year, month, day)
                )

    # ============================================
    # PARALLEL COMPUTATION
    # ============================================

    results = []

    n_workers = min(16, cpu_count())

    with Pool(n_workers) as pool:

        for result in tqdm(
            pool.imap(
                process_day,
                all_dates
            ),
            total=len(all_dates)
        ):

            if result is not None:

                results.append(result)

    # ============================================
    # ACCUMULATE RESULTS
    # ============================================

    mean_cy_ms_s = []
    mean_anti_ms_s = []
    mean_out_ms_s = []
    mean_cy_oc_s = []
    mean_anti_oc_s = []
    mean_out_oc_s = []

    mean_cy_ms_n = []
    mean_anti_ms_n = []
    mean_out_ms_n = []
    mean_cy_oc_n = []
    mean_anti_oc_n = []
    mean_out_oc_n = []

    n = 0

    for south, north in results:

        (
            cy_ms_s,
            anti_ms_s,
            out_ms_s,
            cy_oc_s,
            anti_oc_s,
            out_oc_s
        ) = south

        (
            cy_ms_n,
            anti_ms_n,
            out_ms_n,
            cy_oc_n,
            anti_oc_n,
            out_oc_n
        ) = north

        # SOUTH
        mean_cy_ms_s.append(cy_ms_s)
        mean_anti_ms_s.append(anti_ms_s)
        mean_out_ms_s.append(out_ms_s)

        mean_cy_oc_s.append(cy_oc_s)
        mean_anti_oc_s.append(anti_oc_s)
        mean_out_oc_s.append(out_oc_s)

        # NORTH
        mean_cy_ms_n.append(cy_ms_n)
        mean_anti_ms_n.append(anti_ms_n)
        mean_out_ms_n.append(out_ms_n)

        mean_cy_oc_n.append(cy_oc_n)
        mean_anti_oc_n.append(anti_oc_n)
        mean_out_oc_n.append(out_oc_n)

        n += 1

    # ============================================
    # PRINT RESULTS
    # ============================================

    print("\nNorth zone:\n")

    print(
        "Mean lhf in cyclones (max speed contour):",
        round(np.mean(mean_cy_ms_n), 2)
    )

    print(
        "Mean lhf in anticyclones (max speed contour):",
        round(np.mean(mean_anti_ms_n), 2)
    )

    print(
        "Mean lhf outside eddies (max speed contour):",
        round(np.mean(mean_out_ms_n), 2)
    )

    print()

    print(
        "Mean lhf in cyclones (outermost contour):",
        round(np.mean(mean_cy_oc_n), 2)
    )

    print(
        "Mean lhf in anticyclones (outermost contour):",
        round(np.mean(mean_anti_oc_n), 2)
    )

    print(
        "Mean lhf outside eddies (outermost contour):",
        round(np.mean(mean_out_oc_n), 2)
    )

    print("\nSouth zone:\n")

    print(
        "Mean lhf in cyclones (max speed contour):",
        round(np.mean(mean_cy_ms_s), 2)
    )

    print(
        "Mean lhf in anticyclones (max speed contour):",
        round(np.mean(mean_anti_ms_s), 2)
    )

    print(
        "Mean lhf outside eddies (max speed contour):",
        round(np.mean(mean_out_ms_s), 2)
    )

    print()

    print(
        "Mean lhf in cyclones (outermost contour):",
        round(np.mean(mean_cy_oc_s), 2)
    )

    print(
        "Mean lhf in anticyclones (outermost contour):",
        round(np.mean(mean_anti_oc_s), 2)
    )

    print(
        "Mean lhf outside eddies (outermost contour):",
        round(np.mean(mean_out_oc_s), 2)
    )


    with open("results_lhf_winter.txt", "w") as f:

        f.write("North zone:\n\n")

        f.write(f"Mean lhf in cyclones (max speed contour): {round(np.nanmean(mean_cy_ms_n),2)}\n")
        f.write(f"Mean lhf in anticyclones (max speed contour): {round(np.nanmean(mean_anti_ms_n),2)}\n")
        f.write(f"Mean lhf outside eddies (max speed contour): {round(np.nanmean(mean_out_ms_n),2)}\n")

        f.write("\n")

        f.write(f"Mean lhf in cyclones (outermost contour): {round(np.nanmean(mean_cy_oc_n),2)}\n")
        f.write(f"Mean lhf in anticyclones (outermost contour): {round(np.nanmean(mean_anti_oc_n),2)}\n")
        f.write(f"Mean lhf outside eddies (outermost contour): {round(np.nanmean(mean_out_oc_n),2)}\n")

        f.write("\n\n")

        f.write("South zone:\n\n")

        f.write(f"Mean lhf in cyclones (max speed contour): {round(np.nanmean(mean_cy_ms_s),2)}\n")
        f.write(f"Mean lhf in anticyclones (max speed contour): {round(np.nanmean(mean_anti_ms_s),2)}\n")
        f.write(f"Mean lhf outside eddies (max speed contour): {round(np.nanmean(mean_out_ms_s),2)}\n")

        f.write("\n")

        f.write(f"Mean lhf in cyclones (outermost contour): {round(np.nanmean(mean_cy_oc_s),2)}\n")
        f.write(f"Mean lhf in anticyclones (outermost contour): {round(np.nanmean(mean_anti_oc_s),2)}\n")
        f.write(f"Mean lhf outside eddies (outermost contour): {round(np.nanmean(mean_out_oc_s),2)}\n")