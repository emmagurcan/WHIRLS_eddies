import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from matplotlib.animation import FuncAnimation
import cartopy.feature as cfeature
import util_eddies
from util_stats import *
from tqdm import tqdm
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


def create_animation(years_range=[], month_range=[]):

    ## define days for the animation
    d_start  = 15706  # day index for 2000-01-01
    d_end    = 27515  # day index for 2024-12-31

    #rasterize eddies shapes over the period
    if month_range == [] :
        month_range = [1,2,3,4,5,6,7,8,9,10,11,12]
        month_name = "AllMonths"
    else:
        month_name = str(month_range[0])+"_to_"+str(month_range[-1])
    


    if years_range == [] :
        year_name = "AllYears"
        years_range = list(range(1993,2025))
    else:
        year_name = "_".join(str(y) for y in years_range)


    set_days = get_days_indices(d_start, d_end, months=month_range,years=years_range)




    ## Get sat data 
    sat_repo = "/proju/lmd-oce/data/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411"

    images_sat = []
    for day in tqdm(set_days,desc="Loading satellite images"):

        f_path = get_sat_file_path(sat_repo, day)
        ds = xr.open_dataset(f_path)
        ds_sel = ds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_min, lat_max))
        img = ds_sel["adt"].values
        images_sat.append(img[0,:,:])
        ds.close()
    

    ## Get eddies contour data

    # load shapefiles
    shpc_dir = "/data/mwemaere/filtered_eddies/"

    SHPC = util_eddies.SHPC_class(shpc_dir)

    all_anticyclone_contours = []
    all_cyclone_contours = []
    all_anticyclone_centers = []
    all_cyclone_centers = []

    for d in tqdm(set_days,desc="Processing eddies shapes"):

        contours = [[],[]]
        centers = [[],[]]

        for i,orientation in enumerate(["Anticyclones", "Cyclones"]):
            i_slice, ishape_list = select_ishapes(
                        d, SHPC, orientation=orientation, window=[5.69, -44.52, 28.22, -31.35]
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

                # if len(p_m_s.points) >0:
                #     x_m_s, y_m_s     = zip(*p_m_s.points)
                #     ax.plot(x_m_s, y_m_s, color='red', linewidth=2)



        all_anticyclone_contours.append(contours[0])
        all_cyclone_contours.append(contours[1])
        all_anticyclone_centers.append(centers[0])
        all_cyclone_centers.append(centers[1])

    max_lines_anticyclones = max(len(c) for c in all_anticyclone_contours)
    max_lines_cyclones = max(len(c) for c in all_cyclone_contours)
    max_lines_centers_anticyclones = max(len(c) for c in all_anticyclone_centers)
    max_lines_centers_cyclones = max(len(c) for c in all_cyclone_centers)

    
    fig, ax = plt.subplots(figsize=(9, 6),
                            subplot_kw={"projection": ccrs.PlateCarree()})


    # crée une liste de lignes vides (invisibles)
    lines_anticyclones = [ax.plot([], [])[0] for _ in range(max_lines_anticyclones)]
    lines_cyclones = [ax.plot([], [])[0] for _ in range(max_lines_cyclones)]
    lines_anticyclones_center = [ax.plot([], [])[0] for _ in range(max_lines_centers_anticyclones)]
    lines_cyclones_center = [ax.plot([], [])[0] for _ in range(max_lines_centers_cyclones)]





    img = ax.imshow(images_sat[0], extent=bbox, cmap="seismic", origin="lower", vmin=-0.7, vmax=1.7, alpha=0.6)
    n_base_collections = len(ax.collections)
    level_lines = ax.contour(images_sat[0], extent=bbox, cmap="seismic", origin="lower", vmin=-0.7, vmax=1.7, levels=20)

    # Une seule colorbar pour toutes les frames
    cbar = fig.colorbar(img, ax=ax, orientation="vertical", label="ADT (m)")


    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.LAND, facecolor="lightgray")
    ax.gridlines(draw_labels=True)

    # Crée des "handles" invisibles pour la légende
    handle_cyclone = mlines.Line2D([], [], color='black', linestyle='-', label='Cyclone')
    handle_anticyclone = mlines.Line2D([], [], color='black', linestyle='--', label='Anticyclone')

    # Ajoute la légende à ton axe
    ax.legend(handles=[handle_cyclone, handle_anticyclone], loc='upper right')
    ax.set_title(f"Eddies on: {get_date(set_days[0]).strftime('%Y-%m-%d')}")


    def update(i):
        nonlocal level_lines

        # Met à jour l'image satellite
        img.set_data(images_sat[i])

        # supprimer les artistes ajoutés par les contours précédents
        while len(ax.collections) > n_base_collections:
            ax.collections[-1].remove()

        # Recalcule de nouveaux contours
        level_lines = ax.contour(images_sat[i], extent=bbox, cmap="seismic",
                            origin="lower", vmin=-0.7, vmax=1.7, levels=20)

        # Met à jour le titre avec la date correspondante
        ax.set_title(f"Eddies on: {get_date(set_days[i]).strftime('%Y-%m-%d')}")

        # Met à jour les lignes des anticyclones
        n = len(all_anticyclone_contours[i])
        for j in range(n):
            lines_anticyclones[j].set_data(*zip(*all_anticyclone_contours[i][j]))
            lines_anticyclones[j].set_visible(True)
            lines_anticyclones[j].set_color('black')
            lines_anticyclones[j].set_linestyle('--')
            lines_anticyclones[j].set_zorder(5)
        for j in range(n, max_lines_anticyclones):
            lines_anticyclones[j].set_visible(False)
        
        # Met à jour les lignes des cyclones
        n = len(all_cyclone_contours[i])
        for j in range(n):
            lines_cyclones[j].set_data(*zip(*all_cyclone_contours[i][j]))
            lines_cyclones[j].set_visible(True)
            lines_cyclones[j].set_color('black')
            lines_cyclones[j].set_linestyle('-')
            lines_cyclones[j].set_zorder(5)
        for j in range(n, max_lines_cyclones):
            lines_cyclones[j].set_visible(False)
        
        # Met à jour les centres des anticyclones
        n = len(all_anticyclone_centers[i])
        for j in range(n):
            lines_anticyclones_center[j].set_data(*zip(*[all_anticyclone_centers[i][j]]))
            lines_anticyclones_center[j].set_visible(True)
            lines_anticyclones_center[j].set_color('black')
            lines_anticyclones_center[j].set_marker('o')
            lines_anticyclones_center[j].set_linestyle('None')
            lines_anticyclones_center[j].set_zorder(5)
        for j in range(n, max_lines_centers_anticyclones):
            lines_anticyclones_center[j].set_visible(False)
        
        # Met à jour les centres des cyclones
        n = len(all_cyclone_centers[i])
        for j in range(n):
            lines_cyclones_center[j].set_data(*zip(*[all_cyclone_centers[i][j]]))
            lines_cyclones_center[j].set_visible(True)
            lines_cyclones_center[j].set_color('black')
            lines_cyclones_center[j].set_marker('+')
            lines_cyclones_center[j].set_linestyle('None')
            lines_cyclones_center[j].set_zorder(5)
        for j in range(n, max_lines_centers_cyclones):
            lines_cyclones_center[j].set_visible(False)

        return [img] + lines_anticyclones + lines_cyclones + lines_anticyclones_center + lines_cyclones_center

    print('Creating animation...')
    ani = FuncAnimation(fig, update, frames=len(set_days), interval=200)


    titre = "videos/Eddies_Animation"+"_"+year_name+"_"+month_name+".mp4"
    print(f'Saving animation to {titre}...')
    ani.save(titre, writer="ffmpeg", fps=10)



if __name__ == "__main__":

    create_animation(years_range=[2007], month_range=[])

    # for year in range(1996,1998):
    #     print(f'YEAR: {year}...')
    #     create_animation(years_range=[year], month_range=[])

    # create_animation(years_range=[2025], month_range=[1,2,3,4])
