#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
exec "${PYTHON:-python}" -m pytest tests -q -p no:cacheprovider
