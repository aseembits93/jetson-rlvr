# Three-task CUDA repair experiment

The default suite contains `masked-row-argmax`, `row-prefix-max`, and
`masked-cumsum`. These contracts were selected using base-only difficulty and
verifier checks. Qualification is a feasibility result; improvement across this
full three-task workflow has not been established. The completed
[smaller duration study](../../experiments/duration/README.md) is a separate
protocol. A fresh installation repeats qualification instead of trusting an
unverified success flag.

## Task contracts

| Task | Semantics | Edge cases |
|---|---|---|
| `masked-row-argmax` | For each row, return the smallest column index maximizing `x` where `y > 0`; return −1 if none qualify. | Negative values, tied maxima, empty masks, row boundaries |
| `row-prefix-max` | At every column, return the maximum from column zero through the current column in the same row. | All-negative rows, inclusive endpoints, new maxima, independent rows |
| `masked-cumsum` | At every column, sum values through that column whose matching mask is 1. Masks contain only 0 or 1; excluded positions still receive the accumulated sum. | Empty masks, fractional and negative values, inclusive endpoints, independent rows |

The implementation modules contain independent Python oracles, explicit public
examples, two faulty calibration programs, and five semantic fault types.
`environments.py` builds eight training, four development, and eight held-out
programs per contract. Fault combinations are disjoint across these splits.
Training uses forward grid-stride traversal, development uses striped traversal,
and held-out programs use reverse traversal. This measures repair generalization
within three shared contracts, not general CUDA programming ability.

The agent may edit only the marked kernel body. The fixed scaffold supplies
memory allocation, launch code, and I/O. Scalar arithmetic, indexing, control
flow, casts, and explicitly listed scalar math functions are allowed. Additional
kernels, pointers, headers, and host operations are outside the editing language.

## Install on Jetson

The reference device is an Orin Nano with 8 GB shared RAM, JetPack 6.2 / L4T
R36.4.7, CUDA 12.6, and SM87. Allow approximately 40 GB of free disk space.
Install Docker with the NVIDIA container runtime, grant your account Docker
access, and install [uv](https://docs.astral.sh/uv/getting-started/installation/).
Initial downloads require networking; agent and verifier containers have none.

Run from the repository root on an idle Jetson:

```bash
bash rlvr/bootstrap_jetson.sh
bash rlvr/bootstrap_harbor.sh
source ~/rlvr-venv/bin/activate
source rlvr/env.sh

docker build -f rlvr/Dockerfile.jetson -t rlvr-grader:jetson rlvr
python -m rlvr.run doctor --output artifacts/doctor.json
python -m rlvr.configure --output artifacts/repair-config.json
```

The bootstrap scripts create fresh environments and refuse to overwrite existing
ones. Policy training uses CUDA-enabled Python 3.10; Harbor uses Python 3.12.
For custom paths, pass each bootstrap its environment directory and use
`configure --policy-python PATH --harbor-python PATH`. Configuration resolves
the local image to its immutable ID and records interpreter paths and a shared
GPU lock. Keep the prepared configuration unchanged throughout qualification.
Model weights are downloaded and the quantized base is cached on the first
policy episode. No private registry or external model API is required.

## Qualify, train, compare

Use a persistent terminal such as `tmux`, with one GPU experiment at a time:

```bash
python -m rlvr.repair.search \
  --config artifacts/repair-config.json \
  --output artifacts/qualification

python -m rlvr.repair.experiment \
  --search artifacts/qualification \
  --output artifacts/experiment
```

The first command starts directly from the three released contracts; no historical
search directory is required. Each contract receives four independent generation
attempts on the same faulty program and private input deck. A qualifying group
has 1–3 fully correct attempts, mean reward between 0.10 and 0.90, and at least
0.125 reward range among policy-valid, compiling artifacts. A second faulty
program must independently pass those criteria.

At least six of eight artifacts must be edited, valid, and compiling. Regrading
the original inputs must reproduce every case outcome. Fresh development inputs
must preserve the qualification gate. All attempts remain recorded. A rejected
contract prevents the default three-task experiment from starting; an
infrastructure failure stops execution for inspection. Neither is silently
converted into training evidence.

The experiment reaudits saved trajectories and verifier ledgers, freezes model,
code, programs, seeds, and checkpoint rules, then checks every correct and faulty
program on CUDA. Actual Harbor trials must also verify correct, partial, and
invalid reward-file results before optimization starts.

Training uses rank-8 adapters on `q_proj` and `v_proj`, NF4 double quantization,
BF16 computation, FP32 adapters, and a group-relative clipped policy loss.
Twelve groups per contract, interleaved across the three tasks, allow at most
144 trajectories. Combined faults come first. Constant-reward groups cause no
update; six consecutive such groups stop training. The checkpoint is the last
verified update within the 36-group budget. Synthetic optimizer diagnostics
never initialize an RL adapter.

Both policies use mini-swe-agent 2.4.6, four actions, 4,096 prompt tokens, 1,024
new tokens per action, temperature 0.8, and the same immutable image. The
coordinator releases model memory before executing shell actions and grading.
Chunked prefill, MLP computation, and vocabulary projections bound memory use.

## Reward and Harbor evaluation

The sole training reward is the average pass fraction across three equal input
families: small shapes, irregular shapes, and value edge cases, eight cases each.
Policy violations score zero. Every case contributes; there is no speed gate or
binary bonus. The protected root supervisor retains expected answers and grades
candidate execution under an unprivileged UID. Harbor's `tests/test.sh` invokes
the same verifier and publishes `reward.txt` only after a complete valid report.

The final checkpoint first receives 24 paired base/RL development episodes:
four programs per task, one repeat, two policies. The gate requires at least
0.05 macro graded gain and no task regression exceeding 0.05. Failure preserves
the final holdout for a later training revision.

Passing development opens 144 held-out episodes: eight programs per task,
three paired repeats, two policies. Policy order alternates. Input and generation
seeds are paired between policies and disjoint from calibration and training.
Report task and aggregate graded gains, family diagnostics, and paired
program-cluster bootstrap intervals. Per-task benefit requires gain ≥0.05 and
a positive lower bound of a 98.33% interval, adjusted across three tasks.
Intervals are approximate; degenerate samples remain unresolved. Aggregate gain
alone does not establish improvement on every task.

Do not reuse final held-out results to tune the tasks or select a favorable
checkpoint. References and verifier code are public, but excluded from the
agent workspace. Held-out refers to the experiment split, not repository secrecy.

## Artifacts and development

| Path | Contents |
|---|---|
| `artifacts/qualification/registry.json` | Every calibration and robustness outcome |
| `artifacts/experiment/plan.json` | Frozen programs, seeds, policy, and qualification evidence |
| `artifacts/experiment/state.json` | Current phase, terminal status, or infrastructure error |
| `artifacts/experiment/training/state.json` | Completed groups, updates, and adapter path |
| `artifacts/experiment/training/step-*/episode-*/trajectory.json` | Actual mini-swe-agent trajectories |
| `artifacts/experiment/development/report.md` | Development diagnostic |
| `artifacts/experiment/evaluation/report.md` | Completed held-out comparison |

Use new output directories for new experiments; preserve incomplete runs for
inspection. A successful process exit does not itself establish an RL gain.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m unittest discover -s rlvr/tests -v
.venv/bin/ruff check rlvr
.venv/bin/ruff format --check rlvr
python -m rlvr.tests.validate_contracts --output artifacts/native-controls.json
```

The native validator requires a C++ compiler. Add `--torch` in a CPU PyTorch
environment for independent tensor-operator comparisons. These CPU checks do not
replace the mandatory Jetson CUDA controls. The previous simple repair pilot is
available with `jetson-repair-legacy.json` for diagnostics only. The published
[Harbor packages](../../tasks/README.md) are fixed development examples; the
full experiment keeps its independently generated training and held-out splits.
