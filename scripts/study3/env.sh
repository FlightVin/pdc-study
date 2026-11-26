# Source on a Babel compute node (study 3): the study-2 environment, plus $S3 for study-3 data and checkpoints.
export PROJ_DATA=/data/user_data/$USER/pdc-study
export S2=$PROJ_DATA/study2
export S3=$PROJ_DATA/study3
source $PROJ_DATA/venv2/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export WANDB_SILENT=true
export PYTHONPATH=${PYTHONPATH:-}:$(pwd)/src:$(pwd)
