#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec .venv/bin/python -m uvicorn api:app --host 0.0.0.0 --port "${PORT:-3000}"
