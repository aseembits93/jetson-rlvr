#!/bin/bash
set -euo pipefail
export PYTHONPATH=/tests
export PYTHONDONTWRITEBYTECODE=1
exec python3 -m rlvr.repair.verifier --seed "${RLVR_EVALUATION_SEED:?}"
