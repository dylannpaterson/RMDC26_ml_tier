#!/bin/bash
# ============================================================
# submit_format_parquet.sh
#
# SLURM array job to run format_to_parquet.py in parallel,
# followed by a dependency job that merges the partial outputs.
#
# Usage (from RMDC26_experienced/):
#   sbatch Experienced_Scripts/submit_format_parquet.sh
#
# To change the number of workers, edit N_WORKERS below and
# update --array=0-<N_WORKERS-1> to match.
# ============================================================

# ---- Array job: one task per worker ----
#SBATCH --job-name=format_parquet
#SBATCH --output=logs/format_parquet_%A_%a.out
#SBATCH --error=logs/format_parquet_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-15                   # 16 workers (0..15); edit to match N_WORKERS

set -e
export HDF5_USE_FILE_LOCKING=FALSE
mkdir -p logs sanity_plots

N_WORKERS=16                           # Must match --array=0-<N_WORKERS-1> above
SIMS_CONFIG="ml_sims.yaml"
SCRIPT="format_to_parquet.py"

module load mamba
mamba activate ~/synthpop_env

echo "=========================================================="
echo "format_to_parquet array job"
echo "  Array job ID : $SLURM_ARRAY_JOB_ID"
echo "  Task ID      : $SLURM_ARRAY_TASK_ID  (worker $SLURM_ARRAY_TASK_ID / $N_WORKERS)"
echo "  Node         : $SLURM_NODELIST"
echo "  Started      : $(date)"
echo "=========================================================="

python $SCRIPT \
    --sims-config  "$SIMS_CONFIG" \
    --n-workers    $N_WORKERS \
    --worker-index $SLURM_ARRAY_TASK_ID

echo "=========================================================="
echo "Worker $SLURM_ARRAY_TASK_ID finished at $(date)"
echo "=========================================================="
