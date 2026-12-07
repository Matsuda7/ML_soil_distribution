#!/usr/bin/env sh
# Submit from the repository root with qsub go.sh.
#PBS -N soil_analysis
#PBS -l nodes=1:ppn=128:same03
#PBS -l walltime=500:00:00
#PBS -e ./stderr/
#PBS -o ./stdout/

set -eu
cd "${PBS_O_WORKDIR:?Submit this job from the repository root}"
exec sh scripts/orca_analysis.pbs
