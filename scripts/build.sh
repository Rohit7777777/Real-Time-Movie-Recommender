#!/usr/bin/env bash
set -eu
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
dataset=data/ml-latest-small
mkdir -p "$dataset"
source_url=https://raw.githubusercontent.com/smanihwr/ml-latest-small/ba3cd91761e54faa64483456b619d1a1f4d70971
for file in movies.csv ratings.csv README.txt; do
  curl --fail --silent --show-error --location --retry 3 "$source_url/$file" -o "$dataset/$file"
done
(cd "$dataset" && sha256sum --check ../../scripts/dataset.sha256)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python train.py
