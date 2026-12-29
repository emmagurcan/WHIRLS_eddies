#!/usr/bin/env python3


import xarray as xr
import numpy as np
from shapely.geometry import shape, mapping
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import glob
from datetime import datetime
import util_eddies
import matplotlib.lines as mlines
import matplotlib.gridspec as gridspec
import sys 
import os
import rasterio
from rasterio import features
from tqdm import tqdm
import calendar




lon_min, lat_min, lon_max, lat_max = [5.69, -44.52, 28.22, -31.35]




shpc_dir = "/data/mwemaere/filtered_eddies/"


def get_anomalies(date,ds_var,var_name,window,verbose=False):


    SHPC = util_eddies.SHPC_class(shpc_dir)

    d = (date - datetime(1950, 1, 1)).days

    lon_min,lat_min,lon_max,lat_max = window

    stderr_fileno = sys.stderr      
    sys.stderr = open(os.devnull, 'w')  # redirect stderr to null to suppress warnings from rasterio about missing geotransform and CRS

    var = ds_var[var_name][0,:,:].values  
    # lon_min = ds_var.lon.min().item()
    # lon_max = ds_var.lon.max().item()
    # lat_min = ds_var.lat.min().item()
    # lat_max = ds_var.lat.max().item()
    res = ds_var.longitude[1].item() - ds_var.longitude[0].item()  # resolution in degrees

    # Create a rasterio transform for the SST grid
    transform = rasterio.transform.from_origin(lon_min, lat_max, res, res)
    grid_cy = np.zeros(var.shape, dtype=np.float32)
    grid_anticy = np.zeros(var.shape, dtype=np.float32)


    geometries_anticy_ms = []
    geometries_anticy_oc = []
    geometries_cy_ms = []
    geometries_cy_oc = []


    # Anticyclones

    i_slice_anticy, ishape_list_anticy = util_eddies.select_ishapes(
        d,
        SHPC,
        orientation='Anticyclones',
        window=[lon_min,lat_min,lon_max,lat_max]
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

        s = reader_outer_anticy.shape(ishape_id).__geo_interface__
        geometries_anticy_oc.append(s)

        try:
            s = reader_maxspeed_anticy.shape(ishape_id).__geo_interface__
            geometries_anticy_ms.append(s)
        except:
            s = reader_outer_anticy.shape(ishape_id).__geo_interface__
        geometries_anticy_ms.append(s)



    # Cyclones

    i_slice_cy, ishape_list_cy = util_eddies.select_ishapes(
        d,
        SHPC,
        orientation='Cyclones',
        window=[lon_min,lat_min,lon_max,lat_max]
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

        s = reader_outer_cy.shape(ishape_id).__geo_interface__
        geometries_cy_oc.append(s)

        try:
            s = reader_maxspeed_cy.shape(ishape_id).__geo_interface__
            geometries_cy_ms.append(s)
        except:
            s = reader_outer_cy.shape(ishape_id).__geo_interface__
        geometries_cy_ms.append(s)


    # rasterize the geometries to create masks for cyclones and anticyclones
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
                
    mask_anticy_ms = rasterio.features.rasterize(
                    geometries_anticy_ms,
                    out_shape=grid_anticy.shape,
                    transform=transform,
                    fill=0,
                    dtype=np.uint8
                )

    mask_anticy_oc = rasterio.features.rasterize(
                    geometries_anticy_oc,
                    out_shape=grid_anticy.shape,
                    transform=transform,
                    fill=0,
                    dtype=np.uint8
                )

    # extract the SST values inside cyclones, anticyclones and outside eddies using the masks
    var_in_cyclones_ms = var * mask_cy_ms
    var_in_cyclones_oc = var * mask_cy_oc

    var_in_anticyclones_ms = var * mask_anticy_ms
    var_in_anticyclones_oc = var * mask_anticy_oc

    var_out_eddies_ms = var * (1 - mask_anticy_ms -mask_cy_ms)
    var_out_eddies_oc = var * (1 - mask_anticy_oc -mask_cy_oc)

    var_out_cy_ms = var * (1 -mask_cy_ms)
    var_out_cy_oc = var * (1 -mask_cy_oc)
   
    var_out_anticy_ms = var * (1 - mask_anticy_ms )
    var_out_anticy_oc = var * (1 - mask_anticy_oc )


    sys.stderr.close()
    sys.stderr = stderr_fileno  # restaure stderr to its original state

    mean_cy_ms = np.nansum(var_in_cyclones_ms)/np.sum(mask_cy_ms)
    mean_cy_oc = np.nansum(var_in_cyclones_oc)/np.sum(mask_cy_oc)
    mean_anti_ms = np.nansum(var_in_anticyclones_ms)/np.sum(mask_anticy_ms)
    mean_anti_oc = np.nansum(var_in_anticyclones_oc)/np.sum(mask_anticy_oc)
    mean_out_ms = np.nansum(var_out_eddies_ms)/np.sum(1 - mask_anticy_ms -mask_cy_ms)
    mean_out_oc = np.nansum(var_out_eddies_oc)/np.sum(1 - mask_anticy_oc -mask_cy_oc)

    if verbose:
        print(f"Mean {var_name} in cyclones (max speed contour):", round(mean_cy_ms,2))
        print(f"Mean {var_name} in anticyclones (max speed contour):", round(mean_anti_ms,2))
        print(f"Mean {var_name} outside eddies (max speed contour):", round(mean_out_ms,2))

        print('    ')

        print(f"Mean {var_name} in cyclones (outermost contour):", round(mean_cy_oc,2))
        print(f"Mean {var_name} in anticyclones (outermost contour):", round(mean_anti_oc,2))
        print(f"Mean {var_name} outside eddies (outermost contour):", round(mean_out_oc,2))



        # print(f"Mean {var_name} outside cyclones (max speed contour):", round(np.nansum(var_out_cy_ms)/np.sum(1 - mask_cy_ms),2))
        # print(f"Mean {var_name} outside cyclones (outermost contour):", round(np.nansum(var_out_cy_oc)/np.sum(1 - mask_cy_oc),2))
        # print(f"Mean {var_name} outside anticyclones (max speed contour):", round(np.nansum(var_out_anticy_ms)/np.sum(1 - mask_anticy_ms),2))
        # print(f"Mean {var_name} outside anticyclones (outermost contour):", round(np.nansum(var_out_anticy_oc)/np.sum(1 - mask_anticy_oc),2))
        

    return mean_cy_ms, mean_anti_ms, mean_out_ms, mean_cy_oc, mean_anti_oc, mean_out_oc

mean_cy_ms_a = -412747.01
mean_anti_ms_a =  -407898.83
mean_out_ms_a = -387446.6

mean_cy_oc_a = -405401.09
mean_anti_oc_a = -389692.69
mean_out_oc_a = -389572.36

sd_cy_ms_a = 0
sd_anti_ms_a = 0
sd_out_ms_a = 0
sd_cy_oc_a = 0
sd_anti_oc_a = 0
sd_out_oc_a = 0   

n = 0

for year in tqdm(range(1993, 2019)):  # 1993 à 2018 inclus
    file = f"/scratchu/xperrot/PHILOMENE/SLHF/slhf_{year}_ERA5.nc"
    try:
        ds_sf = xr.open_dataset(file)
    except:
        continue
    
    ds_sf = ds_sf.sel(
        latitude=slice(lat_max, lat_min),
        longitude=slice(lon_min, lon_max)
    )

    ds_sf = ds_sf.resample(time="1D").mean()
    ds_sf = ds_sf.sortby('latitude')

    for month in range(1, 13):
        nb_days = calendar.monthrange(year, month)[1]
        for day in range(1, nb_days + 1):
            
            #all
            cy_ms_a, anti_ms_a, out_ms_a, cy_oc_a, anti_oc_a, out_oc_a = get_anomalies(datetime(year,month,day),ds_sf,"slhf",window=[5.69, -44.52, 28.22, -31.35])
            sd_cy_ms_a += ((cy_ms_a - mean_cy_ms_a) / 3600)**2
            sd_anti_ms_a += ((anti_ms_a - mean_anti_ms_a) / 3600)**2
            sd_out_ms_a += ((out_ms_a - mean_out_ms_a) / 3600) ** 2
            sd_cy_oc_a += ((cy_oc_a - mean_cy_oc_a) / 3600) ** 2
            sd_anti_oc_a += ((anti_oc_a - mean_anti_oc_a) / 3600) ** 2
            sd_out_oc_a += ((out_oc_a - mean_out_oc_a) / 3600 ) ** 2


            n+=1

    ds_sf.close()

print(' All zone: ')

print(f"StD lhf in cyclones (max speed contour):", round(np.sqrt(sd_cy_ms_a/n),2))
print(f"StD lhf in anticyclones (max speed contour):", round(np.sqrt(sd_anti_ms_a/n),2))
print(f"StD lhf outside eddies (max speed contour):", round(np.sqrt(sd_out_ms_a/n),2))

print('    ')

print(f"StD lhf in cyclones (outermost contour):", round(np.sqrt(sd_cy_oc_a/n),2))
print(f"StD lhf in anticyclones (outermost contour):", round(np.sqrt(sd_anti_oc_a/n),2))
print(f"StD lhf outside eddies (outermost contour):", round(np.sqrt(sd_out_oc_a/n),2))

print('     ')

with open("Résultats_SD_lhf_ERA5.txt", "w") as f:

    f.write("All zone:\n\n")

    f.write(f"StD lhf in cyclones (max speed contour): {round(np.sqrt(sd_cy_ms_a/n),2)}\n")
    f.write(f"StD lhf in anticyclones (max speed contour): {round(np.sqrt(sd_anti_ms_a/n),2)}\n")
    f.write(f"np.sqrt(sd lhf outside eddies (max speed contour): {round(np.sqrt(sd_out_ms_a/n),2)}\n")

    f.write("\n")

    f.write(f"StD lhf in cyclones (outermost contour): {round(np.sqrt(sd_cy_oc_a/n),2)}\n")
    f.write(f"StD lhf in anticyclones (outermost contour): {round(np.sqrt(sd_anti_oc_a/n),2)}\n")
    f.write(f"StD lhf outside eddies (outermost contour): {round(np.sqrt(sd_out_oc_a/n),2)}\n")