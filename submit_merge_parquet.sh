#!/bin/bash
# ============================================================
# submit_merge_parquet.sh
#
# Merge partial parquet files after the array job completes.
#
# Usage:
#   # Submit immediately after the array job:
#   ARRAY_JOB_ID=$(sbatch --parsable Experienced_Scripts/submit_format_parquet.sh)
#   sbatch --dependency=afterok:$ARRAY_JOB_ID Experienced_Scripts/submit_merge_parquet.sh
#
#   # Or manually after all parts exist:
#   sbatch Experienced_Scripts/submit_merge_parquet.sh
# ============================================================

#SBATCH --job-name=merge_parquet
#SBATCH --output=logs/merge_parquet_%j.out
#SBATCH --error=logs/merge_parquet_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=00:30:00

set -e
mkdir -p logs

N_WORKERS=16                           # Must match the array job
SCRIPT="merge_parquet_parts.py"

module load mamba
mamba activate ~/synthpop_env

echo "=========================================================="
echo "merge_parquet job"
echo "  Job ID  : $SLURM_JOB_ID"
echo "  Node    : $SLURM_NODELIST"
echo "  Started : $(date)"
echo "=========================================================="

python $SCRIPT \
    --config    ml_sims.yaml \
    --n-workers $N_WORKERS

echo "=========================================================="
echo "Merge finished at $(date)"
echo "=========================================================="
