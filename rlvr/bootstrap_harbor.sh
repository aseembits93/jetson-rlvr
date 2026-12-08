#!/usr/bin/env bash
set -euo pipefail
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/' >&2; exit 1; }
harbor_env="${1:-$HOME/harbor-venv}"
if [[ -e "$harbor_env" ]]; then
  echo "Preserving existing environment: $harbor_env. Choose a new path." >&2
  exit 1
fi
uv venv --python 3.12 "$harbor_env"
uv pip install --python "$harbor_env/bin/python" 'harbor==0.27.0'
printf 'Created Harbor environment: %s\n' "$harbor_env"
