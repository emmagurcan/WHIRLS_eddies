import warnings
import numpy as np
from cartopy.mpl import geoaxes
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import Codes.STATISTIQUES.util_eddies as util_eddies
from Codes.STATISTIQUES.util_stats import *
import rasterio
from tqdm import tqdm
from rasterio import features
from shapely.geometry import shape, mapping
import sys,os
import io
from contextlib import redirect_stdout
import matplotlib.pyplot as plt
import matplotlib
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import glob
import cartopy.io.shapereader as shpreader


os.environ["CARTOPY_DATA_DIR"] = "/home/mwemaere/.local/share/cartopy"

month_dict = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December"
}

lat_min,lat_max = -44.5,-31.5
lon_min,lon_max = 5.5,28.5
bbox = (lon_min, lon_max, lat_min, lat_max)

from scipy.ndimage import uniform_filter

def fast_local_correlation(x, y, window_size=7):
    
    mask = (~np.isnan(x)) & (~np.isnan(y))
    x = np.where(mask, x, 0)
    y = np.where(mask, y, 0)
    
    w = uniform_filter(mask.astype(float), window_size)
    
    eps = 1e-10
    valid = w > 0.3
    
    mean_x = np.full_like(x, np.nan)
    mean_y = np.full_like(y, np.nan)
    mean_xy = np.full_like(x, np.nan)
    
    ux = uniform_filter(x, window_size)
    uy = uniform_filter(y, window_size)
    uxy = uniform_filter(x*y, window_size)
    
    mean_x[valid] = ux[valid] / (w[valid] + eps)
    mean_y[valid] = uy[valid] / (w[valid] + eps)
    mean_xy[valid] = uxy[valid] / (w[valid] + eps)
    
    var_x = uniform_filter(x*x, window_size)/(w+eps) - mean_x**2
    var_y = uniform_filter(y*y, window_size)/(w+eps) - mean_y**2
    
    cov_xy = mean_xy - mean_x * mean_y
    
    denom = np.sqrt(var_x * var_y)
    
    corr = cov_xy / (denom + eps)
    
    # filtres qualité
    corr[denom < 1e-8] = np.nan
    corr[~valid] = np.nan
    
    return corr

def lhf_mean_value(slhf,lat,lon,years):
    orientation = ["Cyclones", "Anticyclones"]

    var_name = "outermost_contour"


    # load shapefiles

    SHPC = Codes.STATISTIQUES.util_eddies.SHPC_class("/data/mwemaere/filtered_eddies/")

    res = np.mean(np.diff(lat))
    grid = np.zeros((len(lat), len(lon)), dtype=np.uint16)



    set_days = list(range(get_index(datetime(years[0],1,1).date()), get_index(datetime(years[-1],12,31).date())))




    transform = rasterio.transform.from_origin(lon_min, lat_max, np.mean(np.diff(lon)), np.mean(np.diff(lat)))

    i = 0
    lhf_in_eddies = []
    lhf_out_eddies = []
    lhf_in_cy = []
    lhf_in_anticy = []
    for day in tqdm(set_days, desc="Processing shapes"):

        grid = np.zeros((len(lat), len(lon)), dtype=np.uint16)
        for orient in orientation:
            i_slice, ishape_list = select_ishapes(
                day, SHPC, orientation=orient, window=[5.69, -44.52, 28.22, -31.35]
            )

            if not ishape_list:
                continue
            reader = SHPC.get_reader(
                i_slice, orient, layer=var_name
            )

            stderr_fileno = sys.stderr
            sys.stderr = open(os.devnull, 'w')
            if var_name == "outermost_contour":
                geometries = [reader.shape(ishape_id).__geo_interface__ for ishape_id in ishape_list]
            else:
                reader_2 = SHPC.get_reader(
                i_slice, orient, layer='outermost_contour'
                )
                geometries = []
                for ishape_id in ishape_list:
                    try:
                        s = reader.shape(ishape_id).__geo_interface__
                        geometries.append(s)
                    except:
                        s = reader_2.shape(ishape_id).__geo_interface__
                        geometries.append(s)

                        

            mask = features.rasterize(
                geometries,
                out_shape=grid.shape,
                transform=transform,
                fill=0,
                dtype=np.uint8
            )
            grid += mask


            sys.stderr.close()
            sys.stderr = stderr_fileno  # restaurer stderr

            if orient == 'Cyclones':
                lhf_in_cy.append(np.where(mask == 1, slhf[i], np.nan))
            else:
                lhf_in_anticy.append(np.where(mask == 1, slhf[i], np.nan))

        lhf_in_eddies.append(np.where(grid == 1, slhf[i], np.nan))
        lhf_out_eddies.append(np.where(grid == 0, slhf[i], np.nan))
        i+=1



    proba_lhf_eddies = np.nanmean(np.array(lhf_in_eddies))
    proba_lhf_out_eddies = np.nanmean(np.array(lhf_out_eddies))
    proba_lhf_cy = np.nanmean(np.array(lhf_in_cy))
    proba_lhf_anticy = np.nanmean(np.array(lhf_in_anticy))
    proba_lhf_global = np.nanmean(slhf)


    print('lhf mean value in eddies:',proba_lhf_eddies)
    print('lhf mean value out of eddies:',proba_lhf_out_eddies)
    print('lhf mean value in cyclones:',proba_lhf_cy)
    print('lhf mean value in anticyclones:',proba_lhf_anticy)

    data = [

        np.array(lhf_in_eddies).flatten(),
        np.array(lhf_out_eddies).flatten(),
        np.array(lhf_in_cy).flatten(),
        np.array(lhf_in_anticy).flatten()
    ]
    data = [d[~np.isnan(d)] for d in data]

    labels = [
        "Eddies",
        "Hors eddies",
        "Cyclones",
        "Anticyclones"
    ]

    from matplotlib.patches import Patch
    fig, ax = plt.subplots()

    vp = ax.violinplot(data, showmeans=True, showmedians=True)

    colors = ["blue", "gray", "red", "green"]

    for i, body in enumerate(vp['bodies']):
        body.set_facecolor(colors[i])
        body.set_alpha(0.6)

    # --- axe X ---
    ax.set_xticks(range(1, len(labels)+1))
    ax.set_xticklabels(labels)

    # --- limite Y ---
    ax.set_ylim(0, 250)

    ax.set_ylabel("LHF")
    ax.set_title("Distribution du LHF")

    # --- légende ---
    legend_elements = [
        Patch(facecolor=colors[i], label=labels[i], alpha=0.6)
        for i in range(len(labels))
    ]

    ax.legend(handles=legend_elements, loc="upper right")

    # plt.show()

    return fig