# Harbor CUDA repair tasks

These are three complete Harbor packages for ARM64 Jetson Orin (CUDA 12.6,
SM87). Each directory includes `task.toml`, `instruction.md`, a buildable
`environment/` with its starter and public checker, `tests/test.sh` with a
self-contained protected verifier, and an oracle `solution/solve.sh`.

| Package | Contract |
|---|---|
| [masked-row-argmax](masked-row-argmax/) | First eligible maximum index per row; −1 for an empty mask |
| [row-prefix-max](row-prefix-max/) | Inclusive prefix maximum, independently within each row |
| [masked-cumsum](masked-cumsum/) | Inclusive cumulative sum over entries with mask 1 |

Each published task is a fixed two-fault **training/development example**.
It is not an unopened held-out test. Model training runs on T4, followed by
frozen evaluation on Jetson. The [supported workflow](../experiments/duration/README.md)
uses a separate shorter generated suite; its measured gain does not establish
improvement across these three full packages.

## Run with Harbor on Jetson

Install Docker with the NVIDIA container runtime and grant your user Docker
access. Install Harbor 0.27 in Python 3.12 with `bash rlvr/bootstrap_harbor.sh`.
Run from the repository root on an idle Jetson:

```bash
PYTHONPATH=. ~/harbor-venv/bin/harbor run --path tasks --agent oracle \
  --env rlvr.harbor_environment:JetsonDockerEnvironment \
  --n-concurrent 1 --job-name repair-oracle
```

This builds the pinned ARM64 JetPack environment for each task and runs the
three canonical solutions serially. Expected oracle reward is 1.0. Select one
task with `--path tasks/masked-cumsum`, for example. Use fresh job names when
rerunning. An oracle run tests the packages; it is not a trained-model result.
Other Harbor agents can use the same packages. For the QLoRA model and
mini-swe-agent comparison, train and select the checkpoint on T4, then use the
[Jetson evaluation workflow](../experiments/duration/README.md). Jetson training
is no longer supported.

Jetson's environment adapter verifies static `network_mode: none`; it avoids
Harbor's dynamic network sidecar, whose kernel features are absent on L4T.
The agent build context contains only the starter and public examples. Tests
and solutions are outside that context. Verification runs as root in a separate
container, while candidate compilation and execution use an unprivileged UID.

The reward is the mean pass fraction across three equally weighted families,
eight cases each. `reward.txt` is written only after a complete valid verifier
report. Infrastructure errors leave reward absent. The fixed smoke input seed
is declared in `task.toml`; override it with
`--verifier-env RLVR_EVALUATION_SEED=12345` when running a separate development
check. This does not create an independent held-out model comparison.

## Regenerate or verify

The published packages are deterministic exports of the canonical task code:

```bash
python -m rlvr.repair.packages --check
python -m rlvr.repair.packages --output artifacts/exported-tasks
```

Export requires fresh task directories and never overwrites existing ones.
CI checks every published file against the generator, parses the packages with
Harbor, verifies the script syntax, and checks native reference behavior.
