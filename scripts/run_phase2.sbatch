#!/bin/bash

#SBATCH -J segqual_phase2

#SBATCH --output=out/%x.%j.out
#SBATCH --error=out/%x.%j.err

#SBATCH -t 04:00:00
#SBATCH --mem=48G

#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH -A revvity

set -euo pipefail

MODE="${1:-gt}"
if [ "$#" -ge 1 ]; then
    shift
fi

REPO_DIR="/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/mic-2026-1_8-segmentation-quality"
DATA_ROOT="/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/1.8 Datasets"
cd "$REPO_DIR"
mkdir -p out

set +u
module load any/python/3.8.3-conda
conda activate hackathon
set -u

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Host: $(hostname) | JobID: ${SLURM_JOB_ID:-local} | Mode: ${MODE} ==="
nvidia-smi || true

case "$MODE" in
    gt)
        python -u scripts/run_phase2.py \
            --data-root "$DATA_ROOT" \
            --gt-only \
            --device cuda \
            --output-dir "$REPO_DIR/outputs/phase2" \
            "$@"
        ;;
    full)
        python -u scripts/run_phase2.py \
            --data-root "$DATA_ROOT" \
            --no-gt-only \
            --device cuda \
            --output-dir "$REPO_DIR/outputs/phase2_full" \
            "$@"
        ;;
    *)
        echo "Unknown mode '$MODE'. Expected: gt | full"
        exit 1
        ;;
esac

echo "=== Done ==="
