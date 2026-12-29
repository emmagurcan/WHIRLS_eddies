#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.interpolate import RegularGridInterpolator
from matplotlib.lines import Line2D

import json
import pandas as pd
import xarray as xr

from datetime import datetime, timedelta
from datetime import date
import matplotlib.dates as mdates

from tqdm import tqdm

from scipy.ndimage import gaussian_filter
from scipy.ndimage import uniform_filter

from collections import OrderedDict

from scipy import stats
from point_in_box_L import *



DATA_PATH="/home/xperrot/LOUISE/PYTHON/point_in_box_L.py"
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = f.read()



DATA_PATH="/data/xperrot/LOUISE/AR_full_catalog.json"
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)
    
df = pd.DataFrame(data)

for col in df.columns:
    globals()[f'df_{col}'] = (df[col].apply(pd.Series).T.set_axis(df.index, axis=1).reset_index(drop=True))

def extract_coords(data_list):
    lon = [point[0] for point in data_list]
    lat = [point[1] for point in data_list]
    return lon, lat

outermost_data = df_19139.iloc[2]['Outermost contour points in degree']
max_speed_data = df_19139.iloc[2]['Max speed contour points in degree']
lon_center = df_19139.iloc[2]['Value of Xcenter extremum in degree']
lat_center = df_19139.iloc[2]['Value of Ycenter extremum in degree']


lon_outer, lat_outer = extract_coords(outermost_data)
lon_max, lat_max = extract_coords(max_speed_data)


base_SF = "/bdd/SeaFlux-CDR/NASA/"

def build_path_SEAFLUX(t):
    ref_date = date(1950, 1, 1) + timedelta(days=int(t))
    year, month, day = ref_date.strftime("%Y"), ref_date.strftime("%m"), ref_date.strftime("%d")

    path = base_SF + year + "/SeaFluxV3_Hourly_" + year + month + day +".nc4"

    return path

base_ERA = "/scratchu/xperrot/PHILOMENE/SLHF/"

def build_path_ERA(t):
    ref_date = date(1950, 1, 1) + timedelta(days=int(t))
    year = ref_date.strftime("%Y")

    path = base_ERA + "slhf_" + year + "_ERA5.nc"

    return path

cache = OrderedDict()
MAX_CACHE = 10

def get_dataset(path):
    if path in cache:
        return cache[path]
    
    try:
        d = Dataset(path)
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"Erreur inattendue pour {path}: {e}")
        return None
    
    cache[path] = d
    if len(cache) > MAX_CACHE:
        oldest_key = next(iter(cache))
        cache[oldest_key].close()
        del cache[oldest_key]
    
    return d




dfs = {j: globals()[f'df_{j}'] for j in df.columns}

for j in tqdm(dfs.keys(), desc="Trajectoires"):
    traj = dfs[j]
    if len(traj) < 200:
        continue

    t = traj['Date in days since 01/01/1950'].values
    
    lon_vals = traj['Value of Xcenter extremum in degree'].values
    lat_vals = traj['Value of Ycenter extremum in degree'].values
    
    valid_mask = lon_vals >= -10
    valid_indices = np.where(valid_mask)[0]
    
    # Initialisation
    moy_LHF_result = np.full(len(traj), np.nan)

    anomaly_result_g = np.full(len(traj), np.nan)
    anomaly_result_u = np.full(len(traj), np.nan)
    anomaly_result_box5 = np.full(len(traj), np.nan)

    pval_g = np.full(len(traj), np.nan)
    tstat_g = np.full(len(traj), np.nan)

    pval_u = np.full(len(traj), np.nan)
    tstat_u = np.full(len(traj), np.nan)

    pval_box5 = np.full(len(traj), np.nan)
    tstat_box5 = np.full(len(traj), np.nan)

    for i in valid_indices:
        path = build_path_SEAFLUX(t[i])
        d = get_dataset(path)
        if d is None:
            continue

        polygon = np.array(traj['Max speed contour points in degree'].values[i])[:, ::-1]
        polygon_out = np.array(traj['Outermost contour points in degree'].values[i])[:, ::-1]

        lon0 = lon_vals[i]
        lat0 = lat_vals[i]

        lon = d['lon'][:]
        lat = d['lat'][:]
        LHF = d['lhf'][:][0]

        # sub box
        sub_size = 15
        imin = np.searchsorted(lat, lat0 - sub_size/2)
        imax = np.searchsorted(lat, lat0 + sub_size/2)
        jmin = np.searchsorted(lon, lon0 - sub_size/2)
        jmax = np.searchsorted(lon, lon0 + sub_size/2)

        LHF_sub = LHF[imin:imax, jmin:jmax]
        lon_sub = lon[jmin:jmax]
        lat_sub = lat[imin:imax]

        lon2d, lat2d = np.meshgrid(lon_sub, lat_sub)

        # Polygones
        prep = prepare_polygon_ray(polygon)
        points = np.column_stack((lat2d.ravel(), lon2d.ravel()))
        mask = np.array([point_in_polygon_ray(p, prep) for p in points]).reshape(lat2d.shape)
        mask = mask.astype(bool)

        prep_out = prepare_polygon_ray(polygon_out)
        mask_out = np.array([point_in_polygon_ray(p, prep_out) for p in points]).reshape(lat2d.shape)

        #Lissages
        LHF_fill = LHF_sub.filled(0.0)
        weights = (~LHF_sub.mask).astype(float)

        sigma = 7

        smooth_data_g = gaussian_filter(LHF_fill, sigma=sigma)
        smooth_weights_g = gaussian_filter(weights, sigma=sigma)
        sss_smooth_g = smooth_data_g / smooth_weights_g

        smooth_data_u = uniform_filter(LHF_fill, size=3*sigma)
        smooth_weights_u = uniform_filter(weights, size=3*sigma)
        sss_smooth_u = smooth_data_u / smooth_weights_u

        # Anomalie par pts
        anomaly_map_g = LHF_sub - sss_smooth_g
        anomaly_map_u = LHF_sub - sss_smooth_u

        half_box = 5 / 2
        box_mask = (
            (lon2d >= lon0 - half_box) & (lon2d <= lon0 + half_box) &
            (lat2d >= lat0 - half_box) & (lat2d <= lat0 + half_box)
        )
        box_values = np.ma.masked_where(~box_mask, LHF_sub).compressed()
        
        # sécurité
        if len(box_values) > 0:
            box_mean = box_values.mean()
        else:
            box_mean = np.nan
        anomaly_map_box = np.ma.masked_where(~box_mask, LHF_sub - box_mean)

        core_anom_g = np.ma.masked_where(~mask, anomaly_map_g).compressed()
        core_anom_u = np.ma.masked_where(~mask, anomaly_map_u).compressed()
        core_anom_box = np.ma.masked_where(~mask, anomaly_map_box).compressed()
        
        env_anom_g = np.ma.masked_where(mask, anomaly_map_g).compressed()
        env_anom_u = np.ma.masked_where(mask, anomaly_map_u).compressed()
        env_anom_box = np.ma.masked_where(mask, anomaly_map_box).compressed()

        env_anom_g_out = np.ma.masked_where(mask_out, anomaly_map_g).compressed()
        env_anom_box_out = np.ma.masked_where(mask_out, anomaly_map_box).compressed()
        env_anom_u_out = np.ma.masked_where(mask_out, anomaly_map_u).compressed()
        

        if len(core_anom_g) > 5 and len(env_anom_g) > 5:
            tstat_g[i], pval_g[i] = stats.ttest_ind(
                core_anom_g,
                env_anom_g_out,
                equal_var=False,
                alternative='greater'
            )


        if len(core_anom_u) > 5 and len(env_anom_u) > 5:
            tstat_u[i], pval_u[i] = stats.ttest_ind(
                core_anom_u,
                env_anom_u_out,
                equal_var=False,
                alternative='greater'
            )

        if len(core_anom_box) > 5 and len(env_anom_box) > 5:
            tstat_box5[i], pval_box5[i] = stats.ttest_ind(
                core_anom_box,
                env_anom_box_out,
                equal_var=False,
                alternative='greater'
            )


        core = np.ma.masked_where(~mask, LHF_sub)

        moy_LHF_result[i] = core.mean()

        anomaly_result_g[i] = core_anom_g.mean() if len(core_anom_g) > 0 else np.nan
        anomaly_result_u[i] = core_anom_u.mean() if len(core_anom_u) > 0 else np.nan
        anomaly_result_box5[i] = core_anom_box.mean() if len(core_anom_box) > 0 else np.nan

    traj['moy_LHF'] = moy_LHF_result

    traj['anomaly_gauss'] = anomaly_result_g
    traj['anomaly_unif'] = anomaly_result_u
    traj['anomaly_box5'] = anomaly_result_box5

    traj['pval_gauss'] = pval_g
    traj['tstat_gauss'] = tstat_g

    traj['pval_unif'] = pval_u
    traj['tstat_unif'] = tstat_u

    traj['pval_box5'] = pval_box5
    traj['tstat_box5'] = tstat_box5


records = []

for j in dfs:
    traj = dfs[j]
    if len(traj) < 200:
        continue

    records.append({
        'trajectory_id': j,
        'dates': traj['Date in days since 01/01/1950'].values,
        'lon': traj['Value of Xcenter extremum in degree'].values,
        'lat': traj['Value of Ycenter extremum in degree'].values,

        'moy_LHF': traj['moy_LHF'].values,

        'anomaly_gauss': traj['anomaly_gauss'].values,
        'pval_gauss': traj['pval_gauss'].values,
        'tstat_gauss': traj['tstat_gauss'].values,

        'anomaly_unif': traj['anomaly_unif'].values,
        'pval_unif': traj['pval_unif'].values,
        'tstat_unif': traj['tstat_unif'].values,

        'anomaly_box5': traj['anomaly_box5'].values,
        'pval_box5': traj['pval_box5'].values,
        'tstat_box5': traj['tstat_box5'].values
    })

df_all = pd.DataFrame(records).set_index('trajectory_id')
df_all.to_pickle('df_anomaly_contour_SEAFLUX.pkl')


dfs = {j: globals()[f'df_{j}'] for j in df.columns}

for j in tqdm(dfs.keys(), desc="Trajectoires"):
    traj = dfs[j]
    if len(traj) < 200:
        continue

    t = traj['Date in days since 01/01/1950'].values
    
    lon_vals = traj['Value of Xcenter extremum in degree'].values
    lat_vals = traj['Value of Ycenter extremum in degree'].values
    
    valid_mask = lon_vals >= -10
    valid_indices = np.where(valid_mask)[0]
    
    # Initialisation
    moy_LHF_result = np.full(len(traj), np.nan)

    anomaly_result_g = np.full(len(traj), np.nan)
    anomaly_result_u = np.full(len(traj), np.nan)
    anomaly_result_box5 = np.full(len(traj), np.nan)

    pval_g = np.full(len(traj), np.nan)
    tstat_g = np.full(len(traj), np.nan)

    pval_u = np.full(len(traj), np.nan)
    tstat_u = np.full(len(traj), np.nan)

    pval_box5 = np.full(len(traj), np.nan)
    tstat_box5 = np.full(len(traj), np.nan)

    for i in valid_indices:
        path = build_path_ERA(t[i])
        d = get_dataset(path)
        if d is None:
            continue

        polygon = np.array(traj['Max speed contour points in degree'].values[i])[:, ::-1]
        polygon_out = np.array(traj['Outermost contour points in degree'].values[i])[:, ::-1]

        lon0 = lon_vals[i]
        lat0 = lat_vals[i]

        lon = d['longitude'][:]
        lat = d['latitude'][:]
        LHF = d['slhf'][:][0]

        # sub box
        sub_size = 15
        imin = np.searchsorted(lat, lat0 - sub_size/2)
        imax = np.searchsorted(lat, lat0 + sub_size/2)
        jmin = np.searchsorted(lon, lon0 - sub_size/2)
        jmax = np.searchsorted(lon, lon0 + sub_size/2)

        LHF_sub = LHF[imin:imax, jmin:jmax]
        lon_sub = lon[jmin:jmax]
        lat_sub = lat[imin:imax]

        lon2d, lat2d = np.meshgrid(lon_sub, lat_sub)

        # Polygones
        prep = prepare_polygon_ray(polygon)
        points = np.column_stack((lat2d.ravel(), lon2d.ravel()))
        mask = np.array([point_in_polygon_ray(p, prep) for p in points]).reshape(lat2d.shape)
        mask = mask.astype(bool)
        
        prep_out = prepare_polygon_ray(polygon_out)
        mask_out = np.array([point_in_polygon_ray(p, prep_out) for p in points]).reshape(lat2d.shape)

        #Lissages
        LHF_fill = LHF_sub.filled(0.0)
        weights = (~LHF_sub.mask).astype(float)

        sigma = 7

        smooth_data_g = gaussian_filter(LHF_fill, sigma=sigma)
        smooth_weights_g = gaussian_filter(weights, sigma=sigma)
        sss_smooth_g = smooth_data_g / smooth_weights_g

        smooth_data_u = uniform_filter(LHF_fill, size=3*sigma)
        smooth_weights_u = uniform_filter(weights, size=3*sigma)
        sss_smooth_u = smooth_data_u / smooth_weights_u

        # Anomalie par pts
        anomaly_map_g = LHF_sub - sss_smooth_g
        anomaly_map_u = LHF_sub - sss_smooth_u

        half_box = 5 / 2
        box_mask = (
            (lon2d >= lon0 - half_box) & (lon2d <= lon0 + half_box) &
            (lat2d >= lat0 - half_box) & (lat2d <= lat0 + half_box)
        )
        box_values = np.ma.masked_where(~box_mask, LHF_sub).compressed()
        
        # sécurité
        if len(box_values) > 0:
            box_mean = box_values.mean()
        else:
            box_mean = np.nan
        anomaly_map_box = np.ma.masked_where(~box_mask, LHF_sub - box_mean)

        core_anom_g = np.ma.masked_where(~mask, anomaly_map_g).compressed()
        core_anom_u = np.ma.masked_where(~mask, anomaly_map_u).compressed()
        core_anom_box = np.ma.masked_where(~mask, anomaly_map_box).compressed()
        
        env_anom_g = np.ma.masked_where(mask, anomaly_map_g).compressed()
        env_anom_u = np.ma.masked_where(mask, anomaly_map_u).compressed()
        env_anom_box = np.ma.masked_where(mask, anomaly_map_box).compressed()

        env_anom_g_out = np.ma.masked_where(mask_out, anomaly_map_g).compressed()
        env_anom_box_out = np.ma.masked_where(mask_out, anomaly_map_box).compressed()
        env_anom_u_out = np.ma.masked_where(mask_out, anomaly_map_u).compressed()
        

        if len(core_anom_g) > 5 and len(env_anom_g) > 5:
            tstat_g[i], pval_g[i] = stats.ttest_ind(
                core_anom_g,
                env_anom_g_out,
                equal_var=False,
                alternative='greater'
            )


        if len(core_anom_u) > 5 and len(env_anom_u) > 5:
            tstat_u[i], pval_u[i] = stats.ttest_ind(
                core_anom_u,
                env_anom_u_out,
                equal_var=False,
                alternative='greater'
            )

        if len(core_anom_box) > 5 and len(env_anom_box) > 5:
            tstat_box5[i], pval_box5[i] = stats.ttest_ind(
                core_anom_box,
                env_anom_box_out,
                equal_var=False,
                alternative='greater'
            )


        core = np.ma.masked_where(~mask, LHF_sub)

        moy_LHF_result[i] = core.mean()

        anomaly_result_g[i] = core_anom_g.mean() if len(core_anom_g) > 0 else np.nan
        anomaly_result_u[i] = core_anom_u.mean() if len(core_anom_u) > 0 else np.nan
        anomaly_result_box5[i] = core_anom_box.mean() if len(core_anom_box) > 0 else np.nan

    traj['moy_LHF'] = moy_LHF_result

    traj['anomaly_gauss'] = anomaly_result_g
    traj['anomaly_unif'] = anomaly_result_u
    traj['anomaly_box5'] = anomaly_result_box5

    traj['pval_gauss'] = pval_g
    traj['tstat_gauss'] = tstat_g

    traj['pval_unif'] = pval_u
    traj['tstat_unif'] = tstat_u

    traj['pval_box5'] = pval_box5
    traj['tstat_box5'] = tstat_box5


records = []

for j in dfs:
    traj = dfs[j]
    if len(traj) < 200:
        continue

    records.append({
        'trajectory_id': j,
        'dates': traj['Date in days since 01/01/1950'].values,
        'lon': traj['Value of Xcenter extremum in degree'].values,
        'lat': traj['Value of Ycenter extremum in degree'].values,

        'moy_LHF': traj['moy_LHF'].values,

        'anomaly_gauss': traj['anomaly_gauss'].values,
        'pval_gauss': traj['pval_gauss'].values,
        'tstat_gauss': traj['tstat_gauss'].values,

        'anomaly_unif': traj['anomaly_unif'].values,
        'pval_unif': traj['pval_unif'].values,
        'tstat_unif': traj['tstat_unif'].values,

        'anomaly_box5': traj['anomaly_box5'].values,
        'pval_box5': traj['pval_box5'].values,
        'tstat_box5': traj['tstat_box5'].values
    })

df_all = pd.DataFrame(records).set_index('trajectory_id')
df_all.to_pickle('df_anomaly_contour_ERA.pkl')

