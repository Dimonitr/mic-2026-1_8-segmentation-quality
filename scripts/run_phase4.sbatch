#!/bin/bash
#SBATCH -J segqual_phase4
#SBATCH --output=out/%x.%j.out
#SBATCH --error=out/%x.%j.err
#SBATCH -t 24:00:00
#SBATCH --mem=120G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200-141g:1
#SBATCH --cpus-per-task=16
#SBATCH -A revvity

# Usage:
#   sbatch scripts/run_phase4.sbatch all              # train reference+critic folds, score, fit, export
#   sbatch scripts/run_phase4.sbatch cryoet           # one dataset
# Sequential (one fold at a time); for interactive runs use the README commands instead.

set -euo pipefail
TARGET="${1:-all}"

REPO_DIR="/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/mic-2026-1_8-segmentation-quality"
cd "$REPO_DIR"
mkdir -p out

set +u
if ! command -v conda >/dev/null 2>&1; then module load any/python/3.8.3-conda; fi
conda activate mic_1_8
set -u

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NW=$(( ${SLURM_CPUS_PER_TASK:-8} > 2 ? ${SLURM_CPUS_PER_TASK:-8} - 2 : 1 ))

echo "=== Host: $(hostname) | JobID: ${SLURM_JOB_ID:-interactive} | Target: ${TARGET} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

run_dataset () {
    local ds="$1"
    python -u scripts/train_reference.py --dataset "$ds" --fold all --num-workers "$NW"
    python -u scripts/train_reference.py --dataset "$ds" --fold all --num-workers "$NW" --critic
    python -u scripts/score_candidates.py --dataset "$ds"
    python -u scripts/compute_prior_features.py --dataset "$ds" --workers "$NW"
}

case "$TARGET" in
    all)
        for ds in cryofib cryoet sct; do run_dataset "$ds"; done
        python -u scripts/fit_final_ranker.py --export-dir submission/final
        ;;
    cryoet|sct|cryofib)
        run_dataset "$TARGET"
        ;;
    *)
        echo "Unknown target '$TARGET' (all | cryoet | sct | cryofib)"; exit 1 ;;
esac
echo "=== Done ==="
