#!/bin/bash
#SBATCH -J segqual
#SBATCH --output=out/%x.%j.out
#SBATCH --error=out/%x.%j.err
#SBATCH -t 24:00:00
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
# Add --partition / --account lines for your cluster.

# Usage (from the repository root; Slurm needs out/ to exist before submission: mkdir -p out):
#   sbatch scripts/run_pipeline.sbatch all              # train reference+critic folds, score, fit, export
#   sbatch scripts/run_pipeline.sbatch cryoet           # one dataset
# Sequential (one fold at a time); for interactive runs use the README commands instead.

set -euo pipefail
TARGET="${1:-all}"

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p out

set +u
eval "$(conda shell.bash hook)"   # load your cluster's conda module first if needed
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
    python -u scripts/compute_consensus_reference.py --dataset "$ds"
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
