import sys
sys.path.append('..')
from lamtaLR.lamta.Diagnostics import ParticleSet, Lagrangian
from lamtaLR.lamta.Save import Create
from lamtaLR.lamta.Load_nc import loadCMEMSuv,loadsst, loadbathy
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from tqdm import tqdm
from datetime import date, timedelta
from cartopy import feature as cfeature
import Codes.STATISTIQUES.util_eddies as util_eddies
from Codes.STATISTIQUES.util_stats import *
import xarray as xr
import matplotlib.lines as mlines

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

lon_min, lon_max = 5.69, 28.22
lat_min, lat_max = -44.52, -31.35
bbox = (lon_min, lon_max, lat_min, lat_max)


def get_ftle(d:date):
    f_root = "/proju/lmd-oce/data/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411/"
    rep = f_root+d.strftime("%Y/%m/") 

    # load field from netcdf

    all_days = [d.strftime("%Y%m%d")]
    varn = {'longitude':'longitude','latitude':'latitude','u':'ugos','v':'vgos'}
    field = loadCMEMSuv(all_days,rep,varn,unit='m/s')



    # Set particles along a regular grid
    numdays = 1
    loni = [lon_min,lon_max]
    lati = [lat_min,lat_max]
    delta0 = 0.05
    dayv = d.strftime("%Y-%m-%d")
    step = 4
    pset = ParticleSet.from_grid(numdays,loni,lati,delta0,dayv,fieldset=field,mode='backward')

    # Compute trajectories only (diag=None)
    out = pset.diag(diag=None,method='rk4flat',
                    f=Lagrangian.interpf,numstep=step,
                    coordinates='spherical',numdays=numdays,dayv=dayv)

    trjf = out[0]
    

    domain = ParticleSet(loni=loni,lati=lati) # we only need to define the domain
    ftle = domain.FTLE(trjf,numdays=numdays,dayv=dayv)

    return ftle, loni, lati, dayv

if __name__ == "__main__":

    d = date(2022,6,15)
    dayindex = (d - date(1950,1,1)).days 
    

    # plot FTLE using cartopy
    ftle, loni, lati, dayv = get_ftle(d)
    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(1, 2, 1, projection=ccrs.Mercator())
    ax.set_extent([loni[0], loni[1], lati[0], lati[1]], crs=ccrs.PlateCarree())
    ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.Mercator())
    ax2.set_extent([loni[0], loni[1], lati[0], lati[1]], crs=ccrs.PlateCarree())
    fig.subplots_adjust(wspace=0.3)  # espace horizontal entre les axes
    
    m = ax.pcolormesh(ftle['lons'],ftle['lats'],ftle['ftle'],transform=ccrs.PlateCarree(),cmap='seismic',alpha=0.65)
    plt.colorbar(m, ax=ax, orientation="horizontal", label='FTLE')


    # plot adt
    sat_repo = "/proju/lmd-oce/data/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411"
    f_path = get_sat_file_path(sat_repo, dayindex)
    ds = xr.open_dataset(f_path)
    ds_sel = ds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_min, lat_max))
    img = ds_sel["adt"].values[0,:,:]
    lons = ds_sel["longitude"].values
    lats = ds_sel["latitude"].values
    ds.close()
    m2 = ax2.contourf(lons, lats, img, transform=ccrs.PlateCarree(), cmap="seismic", origin="lower", vmin=-0.7, vmax=1.7, levels=60)

    plt.colorbar(m2, ax=ax2, orientation="horizontal", label="ADT (m)")

    #plot eddies contours and centers
    shpc_dir = "/data/mwemaere/filtered_eddies/"

    SHPC = Codes.STATISTIQUES.util_eddies.SHPC_class(shpc_dir)

    contours = [[],[]]
    centers = [[],[]]

    for i,orientation in enumerate(["Anticyclones", "Cyclones"]):
        i_slice, ishape_list = select_ishapes(
                    dayindex, SHPC, orientation=orientation, window=[5.69, -44.52, 28.22, -31.35]
                )


        reader_extr = SHPC.get_reader(i_slice, orientation, layer="extremum")
        reader_outer = SHPC.get_reader(
            i_slice, orientation, layer="outermost_contour"
        )
        # reader_m_s = SHPC.get_reader(
        #     i_slice, orientation, layer="max_speed_contour"
        # )


        for ishape_id in ishape_list:
            p_extr = reader_extr.shape(ishape_id)
            p_outer = reader_outer.shape(ishape_id)
            # p_m_s = reader_m_s.shape(ishape_id)

            if len(p_extr.points) >0:
                x_center, y_center = zip(*p_extr.points)
                centers[i].append((x_center[0], y_center[0]))

            if len(p_outer.points) >0:
                x_outer, y_outer = zip(*p_outer.points)
                contours[i].append(list(zip(x_outer, y_outer)))


    for i in range(len(contours[0])):
        ax.plot(*zip(*contours[0][i]), color='black', linestyle='--',zorder=5, transform=ccrs.PlateCarree())
        ax2.plot(*zip(*contours[0][i]), color='black', linestyle='--',zorder=5, transform=ccrs.PlateCarree())
    for i in range(len(contours[1])):
        ax.plot(*zip(*contours[1][i]), color='black', linestyle='-',zorder=5, transform=ccrs.PlateCarree())
        ax2.plot(*zip(*contours[1][i]), color='black', linestyle='-',zorder=5, transform=ccrs.PlateCarree())
    for center in centers[0]:
        ax.plot(center[0], center[1], marker='+', color='black', zorder=6, transform=ccrs.PlateCarree())
        ax2.plot(center[0], center[1], marker='+', color='black', zorder=6, transform=ccrs.PlateCarree())
    for center in centers[1]:
        ax.plot(center[0], center[1], marker='+', color='black', zorder=6, transform=ccrs.PlateCarree())
        ax2.plot(center[0], center[1], marker='+', color='black', zorder=6, transform=ccrs.PlateCarree())

    # Crée des "handles" invisibles pour la légende
    handle_cyclone = mlines.Line2D([], [], color='black', linestyle='-', label='Cyclone')
    handle_anticyclone = mlines.Line2D([], [], color='black', linestyle='--', label='Anticyclone')

    ax.legend(handles=[handle_cyclone, handle_anticyclone], loc='upper right')
    ax.coastlines(resolution='10m',zorder=7)
    ax.add_feature(cfeature.LAND, facecolor="grey",zorder=7)
    ax.gridlines(draw_labels=True)

    ax2.legend(handles=[handle_cyclone, handle_anticyclone], loc='upper right')
    ax2.coastlines(resolution='10m',zorder=7)
    ax2.add_feature(cfeature.LAND, facecolor="grey",zorder=7)
    ax2.gridlines(draw_labels=True)

    plt.title('FTLE '+str(dayv))
    plt.savefig('images/ftle_'+str(dayv)+'.png', dpi=300)
