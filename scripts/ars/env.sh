# Source on a Babel compute node (study "ars"). Sets the ars data root, venv and JAX settings.
export ARS=/data/user_data/$USER/pdc-study/ars
# 50M extension data root (the completed 10M study under $ARS/runs is a read-only milestone).
export ARX=/data/user_data/$USER/pdc-study/arx
source $ARS/venv/bin/activate
export PYTHONPATH=$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Default (non-deterministic) GPU kernels in production; ARS_DETERMINISTIC=1 enables bitwise-reproducible kernels
# for exactness tests (decision D9: they cost 14 % of throughput).
# Separate compilation caches: the deterministic-ops flag is not reliably part of the cache key (observed 00:40:
# deterministic tests reused cached non-deterministic executables).
if [ "${ARS_DETERMINISTIC:-0}" = "1" ]; then
  export XLA_FLAGS="--xla_gpu_deterministic_ops=true ${XLA_FLAGS:-}"
  export JAX_COMPILATION_CACHE_DIR=$ARS/jax_cache_deterministic
else
  export JAX_COMPILATION_CACHE_DIR=$ARS/jax_cache
fi
export ARS_GIT_COMMIT=$(git rev-parse HEAD)
