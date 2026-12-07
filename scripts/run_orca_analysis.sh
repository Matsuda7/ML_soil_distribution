#!/usr/bin/env bash
# Reuse or bootstrap a model environment, then run the shared Phi profile.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

model="${1:-}"
case "$model" in
    autogluon) import_check='from module.autogluon_training import predictor_class; predictor_class()' ;;
    xgboost) import_check='import geopandas, joblib, matplotlib, pandas, scipy, sklearn, xgboost' ;;
    *) echo "Usage: bash scripts/run_orca_analysis.sh {autogluon|xgboost} [analysis options]" >&2; exit 2 ;;
esac
shift

env_root="${SOIL_VENV_ROOT:-$PWD/.venvs}"
env_dir="$env_root/$model"
env_python="$env_dir/bin/python"
if ! "$env_python" -c "$import_check" >/dev/null 2>&1; then
    base_python="${SOIL_PYTHON:-python3.12}"
    if ! "$base_python" -c 'import encodings, ensurepip, sys; assert sys.version_info[:2] == (3, 12)' >/dev/null 2>&1; then
        if ! command -v uv >/dev/null; then
            echo 'A working Python 3.12 or uv is required. Set SOIL_PYTHON to the full path of a working Python 3.12.' >&2
            exit 1
        fi
        export UV_PYTHON_INSTALL_DIR="$env_root/python-$model"
        uv python install 3.12
        base_python="$(uv python find --managed-python 3.12)"
        "$base_python" -c 'import encodings, ensurepip'
    fi

    if [[ -e "$env_dir" || -L "$env_dir" ]]; then
        backup="$(mktemp -d "$env_root/$model-backup.XXXXXX")"
        mv -- "$env_dir" "$backup/environment"
        printf 'Previous %s environment kept at %s\n' "$model" "$backup/environment" >&2
    fi
    SOIL_PYTHON="$base_python" SOIL_VENV_ROOT="$env_root" bash scripts/setup_environment.sh "$model"
    "$env_python" -c "$import_check"
fi

export MPLBACKEND="${MPLBACKEND:-Agg}"
exec "$env_python" -u run_analysis.py --model "$model" --config "${SOIL_CONFIG:-config/pipeline.autogluon-phi.jsonc}" "$@"
