#!/bin/bash

file_in="/data/pschmode/data_sat/cmems_sst_2021_2025.nc"
dir_out="/data/pschmode/SST"

# nombre total de pas de temps
ntimes=$(ncdump -h "$file_in" | grep "time =" | awk '{print $3}' | tr -d ';')

for ((i=0; i<ntimes; i++)); do
    # récupérer la date correspondante
    date=$(cdo showdate -seltimestep,$((i+1)) "$file_in")   # -seltimestep commence à 1
    date=$(echo $date | tr -d '[:space:]')                 # enlever espaces éventuels
    annee=${date:0:4}
    mois=${date:5:2}
    jour=${date:8:2}

    # créer dossier année/mois
    mkdir -p "$dir_out/$annee/$mois"

    # extraire le pas de temps correspondant et ne garder que analysed_sst
    ncks -v analysed_sst -d time,$i,$i "$file_in" \
        "$dir_out/$annee/$mois/sst_${annee}_${mois}_${jour}.nc"
done



