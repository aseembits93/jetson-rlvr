# Jetson CUDA kernel repair experiment

This is the default experiment in Jetson RLVR. Each run starts from the pinned
public base model with a fresh LoRA adapter. See the [setup guide](../../README.md)
for the required training environment, Harbor environment, and grader image.

The policy is pinned Qwen2.5-Coder-3B-Instruct, NF4 QLoRA, with a memory-bounded
Jetson allocator path. Both training and evaluation use actual mini-swe-agent
2.4.6, four shell actions, 4,096 prompt tokens, 1,024 generated tokens per action,
temperature 0.8, and a shared 1,800-second episode deadline. The agent edits only
the marked kernel body in a working CUDA executable scaffold. Public examples
can be run with `python3 check.py`; no Python binding implementation is required.

Tasks are vector addition, row sum, and row argmax (first index wins ties).
The reward is **only** graded correctness: the mean of the pass fractions in
small-shape, irregular-shape, and value-edge families. Each family has eight
checks. A policy-invalid artifact scores zero. Compilation errors, timeouts, and
incorrect outputs are candidate failures; every check remains in the denominator.
Infrastructure failures abort and never publish a Harbor reward. There is no
performance gate, speed bonus, or separate binary training reward.

The fixed scaffold is checked byte-for-byte. Only a small arithmetic/control-flow
kernel language is permitted. CUDA compilation and execution run under a separate
unprivileged UID in a network-disabled GPU container. The CPU oracle and hidden
test files remain root-private; only inputs are sent to the candidate process.
Each input runs in a fresh process, so one CUDA failure does not truncate the deck.
Harbor's `tests/test.sh` calls this same verifier, which writes `reward.txt` last.

The development pilot contains six base-model episodes and no optimizer steps.
It must show score variation, at least one edited artifact, at least one fully
correct repair, and an aggregate graded score strictly between 0.05 and 0.95.
This is a feasibility check, not evidence that RL works. A failed gate
stops for task difficulty revision. All pilot artifacts remain separate.

After the pilot and verifier controls pass, `training/manifest.json` freezes:

- All code, public program instances, model/cache/runtime/image identities.
- Twelve training groups, four trajectories of the same program per group.
- Generation/input seeds and the final checkpoint rule: last real update after
  the fixed budget, or after six consecutive groups with identical rewards.
- Twelve held-out programs, three paired generation/input repeats each, yielding
  72 actual Harbor episodes across base and RL.

The held-out kernels use grid-stride vector loops or backward row traversals;
training/pilot kernels use single-element or forward traversals. Program structure
as well as input and generation seeds is held out. These are still synthetic
variants of three shared operation contracts, not unrelated CUDA tasks.

The primary metric is mean graded score with equal task weights. Paired bootstrap
intervals resample program variants within task, keeping all three repeats together.
Failed attempts count; unresolved infrastructure errors prevent a final claim.
The report also includes full correctness, policy validity, input-family scores,
and trajectory lengths. A degenerate or zero-crossing interval is inconclusive.
The design permits an honest negative result; improvement is not guaranteed.

Run on the Jetson (one GPU pipeline at a time):

```bash
source ~/rlvr-venv/bin/activate
source rlvr/env.sh
python -m rlvr.configure --output artifacts/repair-config.json
python -m rlvr.repair.pilot \
  --config artifacts/repair-config.json --output artifacts/repair-pilot
python -m rlvr.repair.pipeline \
  --config artifacts/repair-config.json --pilot artifacts/repair-pilot \
  --output artifacts/repair-run
```

The pipeline can start while the pilot is running; it waits before using the GPU.
Status is stored in each run's `state.json`. Use a new output directory for each
experiment; interrupted artifacts are preserved for inspection.
