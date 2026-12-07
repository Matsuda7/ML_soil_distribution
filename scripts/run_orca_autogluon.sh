#!/usr/bin/env bash
# Bootstrap the Phi AutoGluon environment once and run the checked-in profile.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

env_root="${SOIL_VENV_ROOT:-$PWD/.venvs}"
env_dir="$env_root/autogluon"
env_python="$env_dir/bin/python"
if ! "$env_python" -c 'from module.autogluon_training import predictor_class; predictor_class()' >/dev/null 2>&1; then
    base_python="${SOIL_PYTHON:-python3.12}"
    if ! "$base_python" -c 'import encodings, ensurepip, sys; assert sys.version_info[:2] == (3, 12)' >/dev/null 2>&1; then
        if ! command -v uv >/dev/null; then
            echo 'A working Python 3.12 or uv is required. Set SOIL_PYTHON to the full path of a working Python 3.12.' >&2
            exit 1
        fi
        export UV_PYTHON_INSTALL_DIR="$env_root/python-autogluon"
        uv python install 3.12
        base_python="$(uv python find --managed-python 3.12)"
        "$base_python" -c 'import encodings, ensurepip'
    fi

    if [[ -e "$env_dir" || -L "$env_dir" ]]; then
        backup="$(mktemp -d "$env_root/autogluon-backup.XXXXXX")"
        mv -- "$env_dir" "$backup/environment"
        printf 'Previous AutoGluon environment kept at %s\n' "$backup/environment" >&2
    fi
    SOIL_PYTHON="$base_python" SOIL_VENV_ROOT="$env_root" bash scripts/setup_environment.sh autogluon
    "$env_python" -c 'from module.autogluon_training import predictor_class; predictor_class()'
fi

export MPLBACKEND="${MPLBACKEND:-Agg}"
exec "$env_python" -u run_analysis.py --model autogluon --config config/pipeline.autogluon-phi.jsonc "$@"
