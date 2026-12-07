#!/usr/bin/env bash
# Build one isolated estimator environment from the checked-in requirements.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

profile="${1:-}"
case "$profile" in
    xgboost) requirements=requirements.txt ;;
    tabpfn) requirements=requirements-tabpfn.txt ;;
    autogluon) requirements=requirements-autogluon.txt ;;
    *) echo "Usage: bash scripts/setup_environment.sh {xgboost|tabpfn|autogluon} [cpu|default]" >&2; exit 2 ;;
esac
build="${2:-cpu}"
case "$build" in
    cpu|default) ;;
    *) echo 'PyTorch build must be cpu or default' >&2; exit 2 ;;
esac

env_dir="${SOIL_VENV_ROOT:-$PWD/.venvs}/$profile"
env_python="$env_dir/bin/python"
base_python="${SOIL_PYTHON:-python3.12}"
if ! "$env_python" -m pip --version >/dev/null 2>&1; then
    if [[ -e "$env_dir" || -L "$env_dir" ]]; then
        backup="$(mktemp -d "$(dirname "$env_dir")/$profile-backup.XXXXXX")"
        mv -- "$env_dir" "$backup/environment"
        printf 'Previous %s environment kept at %s\n' "$profile" "$backup/environment" >&2
    fi
    if command -v uv >/dev/null; then
        # Seed pip through uv. Some managed Pythons cannot run ensurepip from a venv.
        uv venv --seed --python "$base_python" "$env_dir"
    else
        "$base_python" -m venv --without-pip "$env_dir"
        # Run explicitly so Python's startup diagnostics reach the PBS log.
        "$env_python" -m ensurepip --upgrade --default-pip
    fi
fi
"$env_python" -m pip --version
constraints=()
if [[ "$profile" == autogluon && "$build" == cpu && "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]; then
    constraints=(-c config/environments/autogluon-linux-x86_64-py312-cpu.txt)
fi
if [[ "$profile" != xgboost && "$build" == cpu ]]; then
    "$env_python" -m pip install "${constraints[@]}" 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
fi
"$env_python" -m pip install "${constraints[@]}" -r "$requirements"
"$env_python" -m pip check
echo "Python: $env_python"
