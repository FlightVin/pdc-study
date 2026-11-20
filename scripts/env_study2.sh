# Source on a Babel compute node (study 2): activates the study-2 environment.
export PROJ_DATA=/data/user_data/$USER/pdc-study
export S2=$PROJ_DATA/study2
source $PROJ_DATA/venv2/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export WANDB_SILENT=true
export PYTHONPATH=${PYTHONPATH:-}:$(pwd)/src:$(pwd)
