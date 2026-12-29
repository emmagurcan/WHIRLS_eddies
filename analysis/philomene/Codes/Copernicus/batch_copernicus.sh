#!/usr/bin/bash

#SBATCH --time=07:00:00
#SBATCH --mem=2G

set -xe
./get_data_sst.py