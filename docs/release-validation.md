# Validate T4 training → Jetson evaluation

The only supported model workflow trains on NVIDIA T4 and evaluates the frozen
base and selected RL checkpoint on Jetson Orin Nano. Jetson training is retired.
Use the [workflow guide](../experiments/duration/README.md) to prepare the same
checkout, pinned NF4 base and native image on both devices. Reserve idle GPUs;
preserve existing experiments and use fresh output directories.

## Model workflow

Run the guide's 24-fixture verifier conformance and configured numerical preflight
on each device. Compare case identities and outcomes across T4 and Jetson.
Preflight checks generation/replay, gradient direction, reset and checkpoint
reload on training-only fixtures. Any synthetic optimizer updates performed on
Jetson are discarded diagnostic controls, not a supported training pathway.
Use the documented `backend:cudaMallocAsync` allocator for this workflow.

Run `rlvr.learning.long_run` only on T4. Checkpoint selection uses development
reward, then freezes adapter bytes, base identity, source hashes and evaluation
seeds. Transfer the selected adapter and handoff to Jetson and run
`rlvr.learning.long_final`. To evaluate the published adapter, use
`rlvr.learning.evaluate_release` as documented in the workflow guide.

Validate released adapter bytes against their recorded digest. Check an
explicitly labeled bounded integration control against archived generations,
candidate hashes and rewards. Reproduction of public tests is not a new blind
evaluation; keep those controls separate from the measured results.

## Standalone Harbor packages on Jetson

Install Docker with the NVIDIA container runtime and `uv`. From an isolated
checkout on Jetson:

```bash
bash rlvr/bootstrap_harbor.sh "$PWD/.venv-harbor"
.venv-harbor/bin/python -m rlvr.release_check packages \
  --output artifacts/release-packages
```

This builds the actual published packages and runs oracle, starter, partial and
invalid controls through Harbor. All oracle rewards must equal 1.0; starters
must score below 1.0; partial repairs must score strictly between 0 and 1;
policy violations must score zero. An injected verifier configuration error
must remain an infrastructure exception and produce no reward file.

For direct oracle evaluation:

```bash
PYTHONPATH=. .venv-harbor/bin/harbor run --path tasks --agent oracle \
  --env rlvr.harbor_environment:JetsonDockerEnvironment \
  --n-concurrent 1 --job-name published-oracle
```

The v0.3.0 evidence also includes isolated full-budget Jetson optimizer
diagnostics. Those historical installation checks do not establish viable
Jetson training and are not a second supported workflow.

## Release evidence

Run CPU CI, package-generation checks and
`python3 -m rlvr.learning.report`. Attach exact source versions, dependency
freezes, validation summaries, checksums and supported device information.
State whether environments are fresh and which immutable download or Docker
caches were reused. Preserve failure evidence and use new paths for retries.

For documentation-only corrections, verify that model, harness, training,
evaluation, verifier code, dependencies and frozen artifacts are unchanged;
link the original hardware evidence instead of presenting it as a new GPU run.
Never change weights or silently relabel historical tests as newly held out.
