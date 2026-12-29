#!/usr/bin/bash

#SBATCH --time=10:59:59
#SBATCH --mem=8G

set -xe
./ERA5_stats.py