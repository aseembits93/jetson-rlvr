# Jetson RLVR

Train a local coding model with **reinforcement learning from verifiable rewards
(RLVR)** on an **8 GB NVIDIA Jetson Orin Nano**. The default experiment uses
Qwen2.5-Coder-3B-Instruct, NF4 QLoRA, real mini-swe-agent episodes, and a protected
CUDA verifier connected to Harbor.

**Experimental release:** the training and evaluation pipeline is included; a
completed base-versus-RL improvement result is not claimed. Model weights and
experiment artifacts are generated locally.

## The experiment

The agent repairs short CUDA kernels in a working build scaffold:

| Task | Contract |
|---|---|
| Vector addition | Add two float32 input arrays element by element |
| Row sum | Sum every element in each row |
| Row argmax | Return the first column index attaining the row maximum |

Each episode has four shell actions and a 30-minute deadline. The reward is
**graded correctness only**: the mean pass fraction across small shapes,
irregular shapes, and value edge cases, with eight checks per family. Policy
violations score zero; infrastructure failures stop the run. There is no speed
requirement or binary training bonus.

The pipeline runs a six-episode base-model pilot, verifies the grader, freezes
the experiment, trains up to twelve groups of four episodes, and compares base
and RL through 72 actual Harbor trials. Held-out programs change loop traversal
structure; generation and input seeds are also held out. Both policies receive
identical harness, action, token, and sampling budgets.

See the [experiment protocol](rlvr/repair/README.md) for the feasibility gate,
checkpoint rule, paired uncertainty estimates, and limits of the comparison.
The original [full TopK and contour tasks](docs/full-tasks.md) remain available
as optional, harder benchmarks.

## Requirements

- ARM64 Jetson Orin with 8 GB shared RAM; the reference environment is JetPack
  6.2 / L4T R36.4.7, CUDA 12.6, and SM87.
- Ubuntu's Python 3.10 for the Jetson CUDA wheels; Python 3.12 for Harbor.
- Docker with the NVIDIA container runtime, Docker access for your account,
  [uv](https://docs.astral.sh/uv/getting-started/installation/), and about 40 GB
  free disk space.
- Internet access for initial package, image, and model downloads. Agent and
  verifier containers run with networking disabled.

Run all commands below from the repository root on the Jetson. Use one GPU
experiment at a time. The coordinator releases model memory before executing an
agent command or a verifier.

## Setup

```bash
git clone https://github.com/aseembits93/jetson-rlvr.git
cd jetson-rlvr

bash rlvr/bootstrap_jetson.sh
bash rlvr/bootstrap_harbor.sh
source ~/rlvr-venv/bin/activate
source rlvr/env.sh

docker build -f rlvr/Dockerfile.jetson -t rlvr-grader:jetson rlvr
python -m rlvr.run doctor --output artifacts/doctor.json
python -m rlvr.configure --output artifacts/repair-config.json
```

The bootstrap scripts create fresh virtual environments and refuse to modify an
existing one. The grader build includes native CUDA dependencies and may take
several minutes. It is built on the Jetson; the repository does not depend on a
private container registry.

`rlvr.configure` resolves the locally built image to an immutable Docker ID and
records the active policy interpreter. It leaves the checked-in template
unchanged. For custom environment locations, pass `--policy-python` and
`--harbor-python`; the bootstrap scripts also accept an environment path as
their first argument. Keep the resulting configuration unchanged for the pilot,
training, and evaluation.

## Run

```bash
python -m rlvr.repair.pilot \
  --config artifacts/repair-config.json \
  --output artifacts/repair-pilot

python -m rlvr.repair.pipeline \
  --config artifacts/repair-config.json \
  --pilot artifacts/repair-pilot \
  --output artifacts/repair-run
```

Run these commands in a persistent terminal session such as `tmux`. The pilot
contains no optimizer updates. Training proceeds only when it shows useful
reward variation and at least one successful repair. Identical rewards within a
training group produce no update; six consecutive such groups stop training.
Harbor comparison requires at least one genuine verified-reward update.

Inspect progress and results:

| Artifact | Purpose |
|---|---|
| `artifacts/repair-pilot/summary.json` | Development pilot scores |
| `artifacts/repair-run/state.json` | Current pipeline phase or error |
| `artifacts/repair-run/training/state.json` | Completed groups and optimizer updates |
| `artifacts/repair-run/training/manifest.json` | Frozen code, programs, seeds, model, and image |
| `artifacts/repair-run/training/step-*/episode-*/trajectory.json` | Actual mini-swe-agent trajectories |
| `artifacts/repair-run/evaluation/report.md` | Completed base-versus-RL comparison |

The final report is written only after every planned comparison episode is
accounted for. Infrastructure failures preserve diagnostics and do not become
artificial zero rewards. Use fresh output directories for new experiments.

## How verification and training work

The agent sees the buggy kernel, an editing helper, and public examples. Only
the final CUDA source is collected. The verifier checks the fixed scaffold,
compiles and executes the candidate under a separate unprivileged UID, and
keeps expected answers and reward files in the protected supervisor. Harbor's
`tests/test.sh` calls the same verifier used for training and publishes
`reward.txt` only after a complete valid report.

Verifier code and reference controls are public in this repository. They are
excluded from the agent workspace; "held out" describes the experiment split,
not secrecy from repository readers. The suite measures a small set of synthetic
CUDA repair variants, so its results do not establish general CUDA capability.

QLoRA uses NF4 double quantization, BF16 computation, rank-8 adapters on `q_proj`
and `v_proj`, and a group-relative clipped policy loss on sampled assistant
tokens. Frozen quantized weights are cached locally. Chunked prefill, MLP
execution, and vocabulary projections bound memory use. The optimizer diagnostic
is separate from task training and never initializes an RL checkpoint.

## Development

CPU protocol tests require no GPU:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m unittest discover -s rlvr/tests -v
.venv/bin/ruff check rlvr
.venv/bin/ruff format --check rlvr
```

CI covers the protocol, reward accounting, configuration preparation, and Harbor
agent handoff. CUDA compilation, NF4 training, and full Harbor verifier trials
require the Jetson; the pipeline runs hardware controls before training. Run
hardware diagnostics on an idle device.

Code is licensed under [Apache-2.0](LICENSE). See [third-party notices](THIRD_PARTY.md)
for the OpenCV-derived diagnostic control and the separate model and dependency
licenses.
