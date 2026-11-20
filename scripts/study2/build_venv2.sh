#!/bin/bash
# Build the study-2 environment ($PROJ_DATA/venv2). Pins from the first study (project.md §2.3).
set -euxo pipefail
export PD=/data/user_data/$USER/pdc-study
export UV_CACHE_DIR=$PD/uv-cache UV_PYTHON_INSTALL_DIR=$PD/uv-python
mkdir -p $PD/study2
if [ ! -x $PD/venv2/bin/python ]; then ~/.local/bin/uv venv --python 3.11 $PD/venv2; fi
source $PD/venv2/bin/activate
~/.local/bin/uv pip install "numpy==1.26.4" "jax[cuda12]==0.5.3" "flax==0.10.4" "optax==0.2.4" "chex" \
    "envpool==0.8.4" "ale-py>=0.9" "rliable" "scipy" "pandas" "matplotlib" "pytest" "wandb" "opencv-python-headless"
python -c "import sys, jax, flax, optax, envpool, numpy, scipy, ale_py, wandb; print('python', sys.version.split()[0], 'jax', jax.__version__, 'flax', flax.__version__, 'optax', optax.__version__, 'envpool', envpool.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'ale_py', ale_py.__version__, 'wandb', wandb.__version__)"
~/.local/bin/uv pip freeze > $PD/study2/venv2-freeze.txt
