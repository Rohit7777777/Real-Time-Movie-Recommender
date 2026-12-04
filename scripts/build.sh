#!/usr/bin/env bash
set -eu
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash scripts/download-data.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python train.py
