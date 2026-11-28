# Source on a Babel compute node (study "ars"). Sets the ars data root, venv and JAX settings.
export ARS=/data/user_data/$USER/pdc-study/ars
source $ARS/venv/bin/activate
export PYTHONPATH=$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=$ARS/jax_cache
# Default (non-deterministic) GPU kernels in production; ARS_DETERMINISTIC=1 enables bitwise-reproducible kernels
# for exactness tests (decision D9: they cost 14 % of throughput).
if [ "${ARS_DETERMINISTIC:-0}" = "1" ]; then export XLA_FLAGS="--xla_gpu_deterministic_ops=true ${XLA_FLAGS:-}"; fi
export ARS_GIT_COMMIT=$(git rev-parse HEAD)
