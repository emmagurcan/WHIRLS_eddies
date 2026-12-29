#!/usr/bin/env python3
import copernicusmarine
 

copernicusmarine.subset(dataset_id="METOFFICE-GLO-SST-L4-REP-OBS-SST",
                        variables=["analysed_sst"],
                        minimum_longitude=5.69, maximum_longitude=28.22, minimum_latitude=-44.52, maximum_latitude=-31.35,
                        start_datetime="1993-01-31T00:00:00",
                        end_datetime="2024-07-31T00:00:00",
                        output_filename = "/data/pschmode/SST/sst_1993_2024.nc",
                        username = "pschmoderer", password = "C6p&lcd1sb.O",
                        overwrite = True)
force_download = True
