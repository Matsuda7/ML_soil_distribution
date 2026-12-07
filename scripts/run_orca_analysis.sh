#!/usr/bin/env bash
# Reuse or bootstrap a model environment and run the selected pipeline.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# TORQUE jobs may omit the directory used by the per-user uv installer.
if [[ -x "${HOME}/.local/bin/uv" ]]; then
    export PATH="$PATH:${HOME}/.local/bin"
fi

env_root="${SOIL_VENV_ROOT:-$PWD/.venvs}"
base_python="${SOIL_PYTHON:-python3.12}"

working_base() {
    "$1" -c 'import encodings, ensurepip, sys; assert sys.version_info[:2] == (3, 12)' >/dev/null 2>&1
}

prepare_base() {
    if working_base "$base_python"; then
        return
    fi
    if ! command -v uv >/dev/null; then
        echo 'A working Python 3.12 or uv is required. Set SOIL_PYTHON to a working Python 3.12.' >&2
        exit 1
    fi
    export UV_PYTHON_INSTALL_DIR="$env_root/python"
    uv python install 3.12
    base_python="$(uv python find --managed-python 3.12)"
    "$base_python" -c 'import encodings, ensurepip'
}

model="${1:-auto}"
if (( $# )); then shift; fi
config="${SOIL_CONFIG:-config/pipeline.autogluon-phi.jsonc}"
if [[ "$model" == auto ]]; then
    config="${SOIL_CONFIG:-config/pipeline.jsonc}"
    # Read the setting using an existing interpreter when possible. This only
    # requires the standard library, so loading it does not import ML packages.
    if ! working_base "$base_python"; then
        for profile in autogluon xgboost tabpfn; do
            candidate="$env_root/$profile/bin/python"
            if working_base "$candidate"; then
                base_python="$candidate"
                break
            fi
        done
    fi
    prepare_base
    model="$("$base_python" -c 'from module.model_backend import selected_model; print(selected_model())')"
fi

case "$model" in
    autogluon) import_check='from module.autogluon_training import predictor_class; predictor_class()' ;;
    xgboost) import_check='import geopandas, joblib, matplotlib, pandas, scipy, sklearn, xgboost' ;;
    tabpfn) import_check='from tabpfn import TabPFNRegressor' ;;
    *) echo "Unknown model: $model. Use auto, autogluon, xgboost, or tabpfn." >&2; exit 2 ;;
esac

# This script selects the environment. Keep the analysis estimator identical.
for option in "$@"; do
    case "$option" in
        --model|--model=*) echo 'Select the model with the first argument or config/model.jsonc.' >&2; exit 2 ;;
    esac
done

env_dir="$env_root/$model"
env_python="$env_dir/bin/python"
if ! "$env_python" -c "$import_check" >/dev/null 2>&1; then
    # Resolve the actual base executable before moving a partially installed venv.
    prepare_base
    base_python="$("$base_python" -c 'import sys; print(sys._base_executable)')"
    build=cpu
    if [[ "$model" == tabpfn ]]; then
        build="$("$base_python" -c '
from module.configuration import load_model_settings
device = load_model_settings().get("tabpfn", {}).get("device", "cpu")
print("cpu" if device == "cpu" else "default")
')"
    fi

    if [[ -e "$env_dir" || -L "$env_dir" ]]; then
        backup="$(mktemp -d "$env_root/$model-backup.XXXXXX")"
        mv -- "$env_dir" "$backup/environment"
        printf 'Previous %s environment kept at %s\n' "$model" "$backup/environment" >&2
    fi
    SOIL_PYTHON="$base_python" SOIL_VENV_ROOT="$env_root" bash scripts/setup_environment.sh "$model" "$build"
    "$env_python" -c "$import_check"
fi

export MPLBACKEND="${MPLBACKEND:-Agg}"
exec "$env_python" -u run_analysis.py --model "$model" --config "$config" "$@"
