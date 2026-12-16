#!/bin/bash
#SBATCH -J segqual_phase4
#SBATCH --output=out/%x.%j.out
#SBATCH --error=out/%x.%j.err
#SBATCH -t 08:00:00
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=8
#SBATCH -A revvity

# Usage:
#   sbatch scripts/run_phase4.sbatch all              # train all folds + score, all 3 datasets
#   sbatch scripts/run_phase4.sbatch cryoet           # one dataset
#   sbatch scripts/run_phase4.sbatch smoke            # 30-step / 1-sample pipeline check (~minutes)
# Also works in an interactive GPU shell: bash scripts/run_phase4.sbatch cryofib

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
    python -u scripts/score_reference.py --dataset "$ds"
}

case "$TARGET" in
    smoke)
        for ds in cryofib cryoet sct; do
            python -u scripts/train_reference.py --dataset "$ds" --fold 0 --steps 30 --log-every 10 \
                --num-workers "$NW" --models-dir outputs/phase4_smoke/models --overwrite
            # Smoke checkpoints exist only for fold 0, so score with the ensemble path on 1 sample.
            python -u scripts/score_reference.py --dataset "$ds" --models-dir outputs/phase4_smoke/models \
                --output-dir outputs/phase4_smoke --ensemble-all --limit 1
        done
        ;;
    all)
        for ds in cryofib cryoet sct; do run_dataset "$ds"; done
        python -u scripts/evaluate_phase4.py
        ;;
    cryoet|sct|cryofib)
        run_dataset "$TARGET"
        python -u scripts/evaluate_phase4.py --datasets "$TARGET"
        ;;
    *)
        echo "Unknown target '$TARGET' (all | smoke | cryoet | sct | cryofib)"; exit 1 ;;
esac
echo "=== Done ==="
