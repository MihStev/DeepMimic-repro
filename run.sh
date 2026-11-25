#!/bin/bash
# Runs a command inside the "deepmimic" conda environment from the repo root: ./run.sh python tools/simtool.py info ...
set -e
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate deepmimic
cd "$(dirname "$(readlink -f "$0")")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
