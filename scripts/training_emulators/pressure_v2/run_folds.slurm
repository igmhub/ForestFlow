#!/bin/bash
# Outer folds, four per node with 32 workers each. Resubmitting resumes from the saved attempts.
#   sbatch --array=0-7 run_folds.slurm                                     task i: folds 4i..4i+3 (30 = full)
#   FOLDS="mpg_0 full" sbatch -q debug -t 30 run_folds.slurm               chosen folds
#   FOLDS="$(echo mpg_{0..29} full)" salloc -A desi -C cpu -q interactive -N 4 -t 2:00:00 bash run_folds.slurm
# Never run two jobs on the same fold. CAMPAIGN (default $SCRATCH/pressure_campaign) holds inputs and outputs.
#SBATCH -A desi
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J pressure
#SBATCH -o /pscratch/sd/j/jjchaves/pressure_campaign/slurm/%x_%A_%a.out
source "${SLURM_SUBMIT_DIR}/environment.sh"
if [ -z "$FOLDS" ]; then
  all=(mpg_{0..29} full)
  FOLDS="${all[*]:$((4 * SLURM_ARRAY_TASK_ID)):4}"
fi
mkdir -p "$CAMPAIGN/logs"
export HERE CAMPAIGN FEATURES PY
one() {
  srun --exact -N 1 -n 1 -c 64 --mem=110G --cpu-bind=cores "$PY" -u "$HERE/run_fold.py" \
    "$FEATURES/optimization_v2/training_cache.npz" "$1" --out "$CAMPAIGN/fits" \
    --legacy "$FEATURES/optimization_v2/fits" --workers 32 >> "$CAMPAIGN/logs/$1.log" 2>&1
  code=$?; echo "exit $code: $(tail -n 1 "$CAMPAIGN/logs/$1.log")"; return $code
}
export -f one
printf '%s\n' $FOLDS | xargs -P $((4 * SLURM_NNODES)) -I{} bash -c 'one {}'
