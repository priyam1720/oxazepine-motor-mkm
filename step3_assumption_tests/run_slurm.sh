#!/bin/bash
# SLURM job for this step only (1 core, < 1 min). Submit from this folder:  sbatch run_slurm.sh
#SBATCH -J step3_assumption_tests
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=2G
#SBATCH -t 00:15:00
#SBATCH -o slurm_%j.out
cd "$SLURM_SUBMIT_DIR"
module load python 2>/dev/null || module load anaconda3 2>/dev/null    # change to your cluster's Python module
source "$HOME/mkm_env/bin/activate"                                    # made once, see README
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python step3_assumption_tests.py > step3_assumption_tests.log 2>&1
