#!/bin/bash
# Numerical checks and reload of every laptop bundle, all at once on one node.
#SBATCH -A desi
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:25:00
#SBATCH -J pressure_checks
#SBATCH -o /pscratch/sd/j/jjchaves/pressure_campaign/slurm/checks_%j.out
source "${SLURM_SUBMIT_DIR}/environment.sh"
C=$FEATURES/optimization_v2/training_cache.npz; O=$CAMPAIGN/checks; mkdir -p "$O/reload"
seq 0 12 | xargs -P 13 -I{} sh -c "$PY $HERE/verify_numerics.py $C {} $O > $O/job_{}.log 2>&1 || echo FAILED numerics {}" &
$PY $HERE/verify_reference.py $C $FEATURES/nested_loo $O/reference.json > $O/reference.log 2>&1 || echo FAILED reference &
ls -d $FEATURES/optimization_v2/fits/*/ | while read d; do [ -f $d/predictions.npz ] && basename $d; done > $O/bundles.txt
xargs -P 40 -I{} sh -c "$PY $HERE/reload_fit.py $C $FEATURES/optimization_v2/fits/{} > $O/reload/{}.log 2>&1 || echo FAILED reload {}" < $O/bundles.txt &
wait
echo "bundles $(wc -l < $O/bundles.txt) verified $(grep -l Verified $O/reload/*.log | wc -l)"; tail -n 1 $O/job_*.log
