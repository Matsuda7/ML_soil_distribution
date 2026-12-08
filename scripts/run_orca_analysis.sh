#!/usr/bin/env bash
# Run an analysis using a model environment that has already been prepared.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -d "${HOME}/.local/bin" ]]; then
    export PATH="$PATH:${HOME}/.local/bin"
fi

env_root="${SOIL_VENV_ROOT:-$PWD/.venvs}"
model="${1:-auto}"
if (( $# )); then shift; fi
config="${SOIL_CONFIG:-config/pipeline.autogluon-phi.jsonc}"
if [[ "$model" == auto ]]; then
    config="${SOIL_CONFIG:-config/pipeline.jsonc}"
    for interpreter in "${SOIL_PYTHON:-python3.12}" "$env_root"/{autogluon,xgboost,tabpfn}/bin/python; do
        if ! "$interpreter" -c 'import encodings' >/dev/null 2>&1; then
            continue
        fi
        model="$("$interpreter" -c 'from module.model_backend import selected_model; print(selected_model())')"
        break
    done
    if [[ "$model" == auto ]]; then
        echo 'No working Python found. Run bash scripts/setup_environment.sh before submitting the job.' >&2
        exit 1
    fi
fi

case "$model" in
    autogluon) import_check='from module.autogluon_training import predictor_class; predictor_class()' ;;
    xgboost) import_check='import geopandas, joblib, matplotlib, pandas, scipy, sklearn, xgboost' ;;
    tabpfn) import_check='from tabpfn import TabPFNRegressor' ;;
    *) echo "Unknown model: $model. Use auto, autogluon, xgboost, or tabpfn." >&2; exit 2 ;;
esac
for option in "$@"; do
    case "$option" in
        --model|--model=*) echo 'Select the model with the first argument or config/model.jsonc.' >&2; exit 2 ;;
    esac
done

env_python="$env_root/$model/bin/python"
if [[ ! -x "$env_python" ]] || ! "$env_python" -c "$import_check"; then
    printf 'Prepare the %s environment first: bash scripts/setup_environment.sh %s\n' "$model" "$model" >&2
    exit 1
fi

export MPLBACKEND="${MPLBACKEND:-Agg}"
exec "$env_python" -u run_analysis.py --model "$model" --config "$config" "$@"
