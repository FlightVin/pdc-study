# Source on a Babel compute node (study "ars"). Sets the ars data root, venv and JAX settings.
export ARS=/data/user_data/$USER/pdc-study/ars
source $ARS/venv/bin/activate
export PYTHONPATH=$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=$ARS/jax_cache
# Deterministic GPU kernels: bitwise-reproducible updates and exact interrupt/resume (decision D9).
export XLA_FLAGS="--xla_gpu_deterministic_ops=true ${XLA_FLAGS:-}"
export ARS_GIT_COMMIT=$(git rev-parse HEAD)
