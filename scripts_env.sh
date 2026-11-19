# Source on a Babel compute node: activates the project environment.
export PROJ_DATA=/data/user_data/$USER/pdc-study
source $PROJ_DATA/venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=${PYTHONPATH:-}:$(pwd)/src:$(pwd)
