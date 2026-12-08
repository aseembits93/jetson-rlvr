#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier
chmod 700 /logs/verifier
umask 077
printf '0\n' > /logs/verifier/reward.txt
export PYTHONPATH="/tests${PYTHONPATH:+:$PYTHONPATH}"
seed=$(python3 -c 'import secrets; print(secrets.randbelow(2**31))')
if python3 -m deepselect_bench.cli run /app/submission.py \
    --name "Harbor submission" --require-performance --seed "$seed" \
    --timeout 1700 --output /logs/verifier/result.json; then
    printf '1\n' > /logs/verifier/reward.txt
fi
chmod 644 /logs/verifier/reward.txt
