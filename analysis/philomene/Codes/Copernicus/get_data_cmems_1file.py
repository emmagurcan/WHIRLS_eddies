#!/usr/bin/env python3
import copernicusmarine

for i in range(2025, 2026):
    annee = str(i)
    for j in range(1, 11):
        if j <10:
            mois = "0"+str(j)
        else:
            mois = str(j)
        if j in [1, 3, 5, 7, 8, 10, 12]:
            end_day = 31
        elif j in [4, 6, 9, 11]:
            end_day = 30
        elif j == 2 and i in [1996, 2000, 2004, 2008, 2012, 2016, 2020, 2024]:
            end_day = 29
        else:
            end_day = 28
        for k in range(1, end_day + 1):
            if k < 10:
                jour = "0" + str(k)
            else:
                jour = str(k)  


            copernicusmarine.subset(
            dataset_id="cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D",
            variables=["adt", "ugos", "vgos"],
            minimum_longitude=-179.9375,
            maximum_longitude=179.9375,
            minimum_latitude=-89.9375,
            maximum_latitude=89.9375,
            start_datetime=annee+"-"+mois+"-"+jour+"T00:00:00",
            end_datetime=annee+"-"+mois+"-"+jour+"T00:00:00",
            output_filename = "/data/pschmode/ADT/"+annee+"/"+mois+"/adt_"+ annee + "_" + mois + "_" + jour+".nc",
            username = "pschmoderer", password = "C6p&lcd1sb.O",
            overwrite = True)
            force_download = True
