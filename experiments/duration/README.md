# T4 training → frozen Jetson evaluation

**This is the only supported model workflow. Train on NVIDIA T4, select the
checkpoint using development reward, then evaluate the frozen base and RL
policies on Jetson. Jetson training is retired.**

This is the small repair study behind the v0.3.0 results. It uses the same
protected family-balanced correctness verifier as the Harbor packages, with a
separate generated program suite and a shorter mini-swe-agent action budget.
It is not an evaluation of the three full Harbor packages.

## Measured result

Training completed on T4 in 7.55 hours: 2,000 fresh rollouts in 250 groups of
eight, with two PPO epochs per informative group. There were 104 accepted
optimizer updates; 198 groups had identical rewards and therefore no learning
signal. The initial learning rate was 0.0002 and the final rate was 0.00005.
There was no supervised warm start. Synthetic numerical preflight updates were
discarded before training.

| T4 checkpoint, rollouts | Development score | Gain over base 0.325521 |
|---|---:|---:|
| 200 | 0.395833 | +21.6% |
| 504 | 0.481771 | +48.0% |
| 1,000 | 0.481771 | +48.0% |
| 2,000, selected | 0.489583 | +50.4% |

Development reward alone selected the final checkpoint; ties would select the
earliest. Most improvement arrived by 504 rollouts. Longer training largely
plateaued rather than producing more completely correct repairs.

The checkpoint was frozen before the Jetson comparison. Both policies used the
same device, budgets and paired generation/input seeds. Jetson development used
fresh seeds, so its score differs from the T4 selection score.

| Jetson split | Paired attempts | Base | RL | Relative gain | Absolute gain, paired 95% interval |
|---|---:|---:|---:|---:|---|
| Development | 16 | 0.3203125 | 0.4453125 | +39.02% | +0.125, [+0.0833, +0.1667] |
| Test | 64 | 0.3522135 | 0.4772135 | +35.49% | +0.125, [+0.0853, +0.1641] |

There were 35 wins, 19 ties and 10 losses on paired test attempts. Both models
had zero fully correct test attempts. These results demonstrate better partial
repair correctness on this fixed suite. Intervals resample paired seeds within
programs; they do not estimate variation across training runs or arbitrary CUDA
tasks. There is only one training seed and no long-duration shuffled-reward
control. Duration, hardware and group size also differ from earlier pilots, so
this study does not isolate duration as the sole cause.

The 160 final episodes took about one hour. An initial Jetson load failed before
any episodes were evaluated. Releasing only the immutable weight file's clean
cache pages allowed an unchanged retry. The released loader performs that cache
release before allocator warm-up. Model arithmetic and file bytes are unchanged.

## Inspect the evidence

```bash
python3 -m rlvr.learning.report
```

[`results/`](results/) includes all 160 episode records, every training group's
rewards, four checkpoint comparisons and the final summary. Host paths were
removed; program IDs, seeds, source/config digests and scores were preserved.
[`protocol.json`](protocol.json) records selection, split definitions, runtime
versions and the selected adapter hash. The published implementation removes
unused diagnostics and adds portable setup; release validation checks it against
the measured implementation. The historical test data is now public. Rerunning
it is a reproduction, not a new blind evaluation.

The [task generator](../../rlvr/learning/tasks.py) defines eight structural
contexts with disjoint fault pairs within each context. The study trains only on
training variants 3 and 6; development has eight programs and test has sixteen.
The [action helper](../../rlvr/learning/short_patch.py) preserves the scaffold and
applies literal replacements. Each attempt has one shell action, a 1,536-token
prompt ceiling, 128 generated tokens and temperature 0.8.

## Prepare both devices

Use the same v0.3.1 checkout at `$HOME/jetson-rlvr` on both hosts. Install `uv`,
Docker and the NVIDIA container runtime first. Jetson requires JetPack 6.2 with
CUDA 12.6; T4 requires a driver supporting CUDA 12.8. Keep the device idle and
use one GPU experiment at a time. Output directories and environments must be new.

On Jetson, prepare the evaluation environment and pinned base:

```bash
bash rlvr/bootstrap_jetson.sh "$PWD/.venv-policy"
source rlvr/env.sh
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export PYTHONNOUSERSITE=1
docker build -f rlvr/Dockerfile.jetson -t rlvr-duration:jetson rlvr
.venv-policy/bin/python -m rlvr.learning.configure --device jetson \
  --image rlvr-duration:jetson --output artifacts/duration/config.json
```

Configuration constructs or reuses the pinned Jetson NF4 cache and verifies all
11 file hashes. With an existing cache, pass `--base-cache PATH` to avoid loading
the model during configuration. The reference cache is
`$HOME/.cache/rlvr/nf4/a942bed4a336bbd5f4df`. A hash mismatch aborts; another
quantization serialization cannot silently substitute for this experiment.

Copy that directory byte-for-byte to T4, without copying credentials. On T4:

```bash
bash rlvr/bootstrap_t4.sh "$PWD/.venv-policy"
source rlvr/env.sh
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST=7.5
docker build -f rlvr/Dockerfile.t4 -t rlvr-duration:t4 rlvr
.venv-policy/bin/python -m rlvr.learning.configure --device t4 \
  --base-cache "$HOME/.cache/rlvr/nf4/a942bed4a336bbd5f4df" \
  --image rlvr-duration:t4 --output artifacts/duration/config.json
```

Each device uses its own native runtime and image. Both load exactly the same
NF4 files with FP16 compute/dequantization and FP32 rank-8 LoRA masters on
`q_proj` and `v_proj`. Runtime identity and serialized weight identity are
recorded separately. The T4 SDPA path explicitly repeats grouped K/V heads.
This workflow uses the asynchronous CUDA allocator shown above. The native
allocator in `rlvr/env.sh` is retained for historical package diagnostics; those
isolated backward checks do not establish a viable Jetson training workflow.

On **each** device, run:

```bash
.venv-policy/bin/python -m rlvr.learning.conformance \
  --config artifacts/duration/config.json --output artifacts/duration/conformance
.venv-policy/bin/python -m rlvr.learning.resident_smoke --configured \
  --config artifacts/duration/config.json --output artifacts/duration/preflight
```

Conformance checks 24 correct, partial, compile-error and policy-error fixtures
using training programs only. Numerical preflight checks generation/replay,
gradients, exact reset and checkpoint reload. Preflight artifacts are controls,
never training data. Any synthetic optimizer steps on Jetson are discarded
numerical self-tests, not model training. Copy Jetson's `conformance/result.json` to T4 as
`artifacts/duration/jetson-conformance.json`.

## Train and evaluate a new run

Run training **only on T4** (the trainer rejects Jetson configurations):

```bash
.venv-policy/bin/python -u -m rlvr.learning.long_run \
  --config artifacts/duration/config.json \
  --preflight artifacts/duration/preflight/result.json \
  --t4-conformance artifacts/duration/conformance/result.json \
  --jetson-conformance artifacts/duration/jetson-conformance.json \
  --output artifacts/duration/training
```

Use a persistent terminal or process supervisor. Training does not stop for flat
probes or zero-variance groups. Excessive sampled KL rolls back weights, Adam and
the scaler before retrying at a lower rate; infrastructure/numerical errors abort.
Inspect `state.json`, `training.json` and `checkpoints.json`. Checkpoint probes
occur at 200, 504, 1,000 and 2,000 rollouts. All rejected update attempts are kept.

After completion, copy the adapter directory named in `selected-checkpoint.json`
to Jetson's `artifacts/duration/selected-adapter`, and copy `handoff.json` to
`artifacts/duration/handoff.json`. Run the frozen evaluation **on Jetson**:

```bash
.venv-policy/bin/python -u -m rlvr.learning.long_final \
  --config artifacts/duration/config.json \
  --preflight artifacts/duration/preflight/result.json \
  --handoff artifacts/duration/handoff.json \
  --adapter artifacts/duration/selected-adapter --output artifacts/duration/final
```

The frozen handoff binds source hashes, base files, adapter bytes and evaluation
seeds. Do not change either checkout after preflight or checkpoint selection.
The final report covers 16 development and 64 test attempts per policy separately.

## Evaluate the released checkpoint

v0.3.1 corrects workflow documentation; the measured model and artifacts are
unchanged. Download `jetson-rlvr-v0.3.0-adapter.tar.gz` and `SHA256SUMS` from the
[release](https://github.com/aseembits93/jetson-rlvr/releases/tag/v0.3.0), verify
its checksum, and extract it. With the prepared Jetson configuration and preflight:

```bash
.venv-policy/bin/python -m rlvr.learning.evaluate_release \
  --config artifacts/duration/config.json \
  --preflight artifacts/duration/preflight/result.json \
  --adapter released-adapter --output artifacts/duration/reproduction
```

This checks the exact published adapter/base hashes and records a reproduction
handoff for the current validated source. It does not pretend that the now-public
evaluation programs are newly held out. See the adapter's model card for scope
and limitations. Only adapter weights are distributed; base weights retain
their upstream license and are downloaded separately.
