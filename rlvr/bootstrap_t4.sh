#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -m) != x86_64 ]]; then
  echo 'This bootstrap targets an x86_64 NVIDIA T4 host.' >&2
  exit 1
fi
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/' >&2; exit 1; }
training_env="${1:-$HOME/rlvr-t4-venv}"
if [[ -e "$training_env" ]]; then
  echo "Preserving existing environment: $training_env. Choose a new path." >&2
  exit 1
fi
uv venv --python 3.12 "$training_env"
uv pip install --python "$training_env/bin/python" 'torch==2.8.0+cu128' \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$training_env/bin/python" -r "$(dirname "$0")/requirements-t4.txt"
printf 'Created T4 training environment: %s\n' "$training_env"
