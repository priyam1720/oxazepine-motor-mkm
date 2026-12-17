#!/bin/bash
# PBS job for this step only (1 core, < 1 min). Submit from this folder:  qsub run_pbs.sh
#PBS -N step3_assumption_tests
#PBS -l select=1:ncpus=1:mem=2gb
##  older PBS/Torque clusters: use the next line instead of the one above
##PBS -l nodes=1:ppn=1
#PBS -l walltime=00:15:00
#PBS -j oe
cd "$PBS_O_WORKDIR"
module load python 2>/dev/null || module load anaconda3 2>/dev/null    # change to your cluster's Python module
source "$HOME/mkm_env/bin/activate"                                    # made once, see README
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python step3_assumption_tests.py > step3_assumption_tests.log 2>&1
