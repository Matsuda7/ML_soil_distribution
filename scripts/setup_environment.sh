#!/usr/bin/env bash
# Build one isolated estimator environment from the checked-in requirements.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -d "${HOME}/.local/bin" ]]; then
    export PATH="$PATH:${HOME}/.local/bin"
fi

base_python="${SOIL_PYTHON:-python3.12}"
if ! "$base_python" -c 'import encodings, sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo 'Set SOIL_PYTHON to the full path of a working Python 3.12.' >&2
    exit 1
fi

profile="${1:-auto}"
if [[ "$profile" == auto ]]; then
    profile="$("$base_python" -c 'from module.model_backend import selected_model; print(selected_model())')"
fi
case "$profile" in
    xgboost) requirements=requirements.txt ;;
    tabpfn) requirements=requirements-tabpfn.txt ;;
    autogluon) requirements=requirements-autogluon.txt ;;
    *) echo "Usage: bash scripts/setup_environment.sh [auto|xgboost|tabpfn|autogluon] [cpu|default]" >&2; exit 2 ;;
esac
build="${2:-}"
if [[ -z "$build" ]]; then
    build=cpu
    if [[ "$profile" == tabpfn ]]; then
        build="$("$base_python" -c '
from module.configuration import load_model_settings
device = load_model_settings().get("tabpfn", {}).get("device", "cpu")
print("cpu" if device == "cpu" else "default")
')"
    fi
fi
case "$build" in
    cpu|default) ;;
    *) echo 'PyTorch build must be cpu or default' >&2; exit 2 ;;
esac

env_root="${SOIL_VENV_ROOT:-$PWD/.venvs}"
env_dir="$env_root/$profile"
env_python="$env_dir/bin/python"
wheelhouse="${SOIL_WHEELHOUSE:-$env_root/wheelhouse/$profile}"
pip_sources=()
uv_sources=()
torch_source=(--index-url https://download.pytorch.org/whl/cpu)
if [[ -d "$wheelhouse" ]]; then
    pip_sources=(--no-index --find-links "$wheelhouse")
    uv_sources=(--offline "${pip_sources[@]}")
    torch_source=()
    printf 'Installing %s from local wheels in %s\n' "$profile" "$wheelhouse"
elif [[ -n "${SOIL_WHEELHOUSE:-}" ]]; then
    printf 'Wheelhouse directory not found: %s\n' "$wheelhouse" >&2
    exit 1
fi
if ! "$env_python" -m pip --version >/dev/null 2>&1; then
    if [[ -e "$env_dir" || -L "$env_dir" ]]; then
        backup="$(mktemp -d "$(dirname "$env_dir")/$profile-backup.XXXXXX")"
        mv -- "$env_dir" "$backup/environment"
        printf 'Previous %s environment kept at %s\n' "$profile" "$backup/environment" >&2
    fi
    if command -v uv >/dev/null; then
        # Seed pip through uv. Some managed Pythons cannot run ensurepip from a venv.
        uv venv --seed "${uv_sources[@]}" --python "$base_python" "$env_dir"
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
    "$env_python" -m pip install "${pip_sources[@]}" "${constraints[@]}" "${torch_source[@]}" 'torch==2.7.1'
fi
"$env_python" -m pip install "${pip_sources[@]}" "${constraints[@]}" -r "$requirements"
"$env_python" -m pip check
echo "Python: $env_python"
