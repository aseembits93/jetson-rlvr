#!/usr/bin/env bash
set -euo pipefail
# Install the pinned ARM64 CUDA stack in a fresh environment only.
if [[ $(uname -m) != aarch64 ]] || [[ ! -d /usr/local/cuda-12.6 ]]; then
  echo 'This bootstrap targets ARM64 JetPack 6 with CUDA 12.6.' >&2
  exit 1
fi
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/' >&2; exit 1; }
training_env="${1:-$HOME/rlvr-venv}"
if [[ -e "$training_env" ]]; then
  echo "Preserving existing environment: $training_env. Choose a new path." >&2
  exit 1
fi
uv venv --python 3.10 "$training_env"
uv pip install --python "$training_env/bin/python" \
  'https://pypi.jetson-ai-lab.io/jp6/cu126/+f/62a/1beee9f2f1470/torch-2.8.0-cp310-cp310-linux_aarch64.whl#sha256=62a1beee9f2f147076a974d2942c90060c12771c94740830327cae705b2595fc' \
  -r "$(dirname "$0")/requirements-jetson.txt"
printf 'Created training environment: %s\n' "$training_env"
