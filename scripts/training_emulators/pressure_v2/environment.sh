# Shared by the batch scripts and interactive use (source it from this directory).
HERE=/global/cfs/projectdirs/desi/users/jjchaves/packages/ForestFlow/scripts/training_emulators/pressure_v2
CAMPAIGN=${CAMPAIGN:-$SCRATCH/pressure_campaign}
FEATURES=$CAMPAIGN/pressure-features
PY=$HOME/miniconda3/envs/lace/bin/python
# cma 4.4.4 lives in $CAMPAIGN/site (pip install --no-deps --target), not in the lace environment
export PYTHONPATH="$HERE:$HERE/..:$CAMPAIGN/site${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
