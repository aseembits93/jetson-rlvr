# Full-task QLoRA RLVR on Jetson

The recommended entry point is the [CUDA repair experiment](repair/README.md).
This document describes the optional full TopK and contour tasks.

This experiment uses **mini-swe-agent 2.4.6** to train only on the full `deepselect-topk` and `opencv-contours` tasks. The task instructions now name mini-swe-agent as their harness. Each episode uses the actual `minisweagent.agents.default.DefaultAgent` loop: inspect files, edit `/app/submission.py`, execute shell commands, observe results, revise, and submit. The supplied solutions and hidden tests are never exposed to the agent or used as training examples.

The selected policy is **Qwen/Qwen2.5-Coder-3B-Instruct**, pinned to revision `488639f1ff808d1d3d0ba301aef8c11461451ec5`, with NF4 QLoRA. The pipeline validates full-context memory use before task training. Training uses the graded verifiable reward below. Reward 1 still requires complete correctness, CUDA policy acceptance, and the original benchmark speed gates. Identical rewards within a group give no GRPO learning signal; the run stops after four consecutive groups without reward variance.

## Agent and training loop

1. Run four independent mini-swe-agent episodes on one full task, with a fixed adapter. Alternate tasks between groups.
2. Each assistant turn is generated in a separate local Transformers process. It exits before the shell action runs, freeing GPU memory. No external LLM API or vLLM server is used.
3. Mini executes commands in network-disabled ARM64 GPU containers. Only the episode's `/app` workspace is mounted. The container is destroyed after every command, including background descendants; files persist between actions. Hidden tests, adapters, user home, and Docker socket are not mounted.
4. Collect the final Python file without executing it on the host. Run it through the protected full-task grader, under a separate unprivileged UID from the supervisor. Agent self-tests and printed claims never determine reward.
5. Standardize terminal graded rewards within the group. Optimize the sampled assistant tokens from every turn, including malformed responses. Prompt and tool-observation tokens receive no loss. Each trajectory has equal weight, with its turns weighted by assistant-token count.

The GRPO-style objective uses a clipped token surrogate, one optimizer step per group, and no reference-model KL (`beta=0`). Sampling and replay log probabilities both include temperature 0.8, with no top-k/top-p truncation. Replay checks behavior-policy agreement before updating. All-zero groups are recorded without an optimizer step.

Training uses Transformers, PEFT, Jetson bitsandbytes, NF4 double quantization, BF16 base weights/compute, and FP32 rank-8 LoRA on `q_proj` and `v_proj`. Learning rate is 5e-6. Gradient checkpointing, small checkpointed vocabulary projections, and Flash/memory-efficient SDPA keep memory bounded. Math and cuDNN SDPA fallbacks are disabled.

The loader saves the frozen NF4 base once under `~/.cache/rlvr/nf4/`, keyed by model revision and runtime versions. Later turns reload these quantized tensors directly, avoiding repeated model conversion and CPU staging allocations on shared Jetson RAM. Generation prefills 512 tokens at a time; the token-independent Qwen feed-forward operation runs in chunks of 256 tokens. The loader returns freed CPU heap pages, and generation releases its cached allocations before log-probability replay. These changes preserve the task/context budgets and reward arithmetic.

The default episode allows six commands, 180 seconds per command, and one hour total. Generation and shell subprocesses share that hard one-hour deadline; hitting it preserves the final artifact as an ordinary budget-limited episode. Harbor permits an additional five minutes for interpreter/container startup, cleanup and artifact transfer, which cannot extend the mini agent's action budget. Each turn has a 5,120-token prompt budget and 2,048 new tokens. The complete initial task contract is always retained. If history grows too large, whole oldest action/observation exchanges are omitted with an explicit notice. Exact prompt IDs, completion IDs, old log probabilities, truncation, and omissions are saved for replay. Long command output is bounded.

## Jetson installation

Run from the repository root on JetPack 6 / CUDA 12.6:

```bash
bash rlvr/bootstrap_jetson.sh
source ~/rlvr-venv/bin/activate
source rlvr/env.sh
python -m rlvr.run doctor --output artifacts/jetson-doctor.json
python -m rlvr.verifier build --profile jetson
python -m rlvr.verifier preflight --profile jetson
```

Docker group access and the NVIDIA container runtime are required. The standard PyPI bitsandbytes 0.48.2 ARM wheel failed on this Orin; bootstrap pins the working Jetson wheel. The training PyTorch 2.8 wheel uses NumPy 1.26.4. The separate grader image uses PyTorch 2.10, OpenCV 4.12.0.88, and FlashInfer 0.7.6.

The synthetic optimizer diagnostic is optional and is never used to initialize task training:

```bash
python -m rlvr.worker smoke --config rlvr/configs/jetson-3b.json \
  --tokens 7168 --output artifacts/qlora-context-smoke
```

On this Orin Nano (JetPack R36.4.7), the pinned 3B model passed that 7,168-token test with 1,843,200 trainable parameters, 72 updated LoRA tensors, and 3.92 GiB peak PyTorch GPU allocation (4.00 GiB reserved). This is allocator usage, not total shared RAM, and establishes no task reward. Use a fresh diagnostic output directory.

## ARM64 grading port

The image precompiles the unmodified FlashInfer TopK module for SM87 into FlashInfer’s native AOT directory, avoiding repeated first-call builds. The original AMD64/CUDA 12.8 image cannot run natively here. `Dockerfile.jetson` uses ARM64/JetPack CUDA 12.6 and retains the task's library versions, case decks, policy checks, exact output comparisons, and reward thresholds.

Jetson cannot import the original cross-process CUDA IPC allocation. The port instead maps shared CPU input pages as genuine CUDA tensor aliases in the isolated worker with `cudaHostRegister`/`cudaHostGetDevicePointer`. The root supervisor retains its own view of those same pages and its private oracle, so it can check input mutation directly. No untrusted copy-back is used to establish input integrity. Original tests stay untouched in the repository; `jetson_transport.stage_tests` creates a temporary, count-checked transport adaptation at execution time.

The port labels its isolation and timer versions explicitly. Hardware, input delivery, and timing differ from the original platform; report **Jetson-port results**, not an AMD64 benchmark reproduction.

Preflight runs trusted baselines over the entire correctness decks and full-sized timing cases (one warmup and one measured call; no training reward). Candidate grading retains the original binary success as `reward` / **B** and adds `rlvr_reward` for training. Full timing still uses 10 warmups and 30 measured calls. Original binary success requires all **196 TopK** or **1,156 contour** correctness checks, policy acceptance, and the performance gate. Infrastructure failures, missing reports, stale hashes, and detected OOMs abort rather than becoming negative training examples.

## Graded verifiable reward

Only the two full tasks are used. With **C** equal to the complete-deck correctness fraction:

- Policy violation or unestablished policy eligibility: **R = 0**.
- Any correctness failure: **R = 0.80 C**.
- All correctness checks pass: **R = 0.80 + 0.15 S + 0.05 B**.

**S** is the minimum of 1, geometric-mean speedup divided by its original threshold (1.10 for TopK, 1.20 for contours), worst scored-case speedup divided by 0.50, and each normalized family floor (TopK sampler floor 1.0). **B** is the unchanged original binary-success gate. Speed credit is zero without complete validated timing evidence. Trusted-baseline failures and infrastructure errors abort grading.

The grader records a result for every correctness case and input seed, continuing after wrong outputs and recoverable runtime errors. Wrong-shape payloads are drained before the next case so the IPC stream stays aligned. It checks input mutation even when a candidate raises an exception. A wrong answer does not by itself fail the policy check. Static policy rejection and failure to load a callable artifact are explicitly ineligible, with unassessed correctness marked incomplete; their prefix counts never earn partial credit. Unrecoverable worker failures trigger a fresh isolated worker; an incomplete or timed-out grading run is never assigned a partial reward.

The host independently recomputes the reward from the protected report and checks its per-case ledger and original thresholds. Policy eligibility refers to the benchmark's existing automated source/runtime guards; these remain tripwires rather than a replacement for the original independent source/device audit.

`reward_mode: graded-v1` is the training default. The original binary reports remain readable for archived runs.

## Base-versus-RL evaluation criteria

The [family-balanced evaluation contract](EVALUATION.md) defines the primary comparison score: equal weight for three correctness families within each task, then equal weight for the two tasks. It keeps the original speed and full-success requirements. This prevents the 1,024 tiny contour checks from dominating that task's score by count.

`python -m rlvr.family_rewards --task opencv-contours --report protected-result.json --output family-score.json` validates and scores a protected complete-deck report. The training reward remains `graded-v1`. The comparison protocol fixes matched mini-swe-agent budgets, paired seeds and checkpoint selection before final results.

`rlvr.harbor_tasks` creates a separate ARM64 Harbor task package. Its protected `tests/test.sh` runs the complete-deck grader and writes the family-balanced scalar into Harbor's `reward.txt`; it preserves the full report and `family-score.json`. Infrastructure errors leave reward absent. The original binary task packages remain available under `tasks/`.

Harbor 0.27.0 runs in `~/harbor-venv` (Python 3.12), separately from the Python 3.10 training environment. `MiniQLoRAAgent` invokes the same real mini-swe-agent episode code used in training, then transfers its final artifact into Harbor's separate verifier environment. GPU phases are sequential. `JetsonDockerEnvironment` validates Docker's static `network_mode: none`; this avoids relying on Harbor's dynamic nftables sidecar, which the L4T kernel cannot support.

After training finishes with a real RL checkpoint:

```bash
source rlvr/env.sh
grader_image=$(docker image inspect rlvr-grader:jetson --format '{{.Id}}')
python3 -m rlvr.harbor_tasks --output artifacts/harbor-family-new --image "$grader_image"
~/harbor-venv/bin/python -m rlvr.harbor_eval init \
  --training-run artifacts/mini-rlvr-3b-new \
  --tasks artifacts/harbor-family-new --output artifacts/harbor-comparison-new
~/harbor-venv/bin/python -m rlvr.harbor_eval run --output artifacts/harbor-comparison-new
```

Initialization requires an immutable image ID matching the training tool image, verifies the checkpoint's actual training rewards, rejects synthetic/no-update checkpoints, and freezes model weights, task/runtime files, budgets and seed pairs. Both policies' shell actions use that immutable image. Model workers reject a changed quantization runtime, and resumed comparisons reject a changed Harbor version. The run performs four pilot pairs and 20 final pairs per task, alternates policy order, and uses a fixed two-attempt infrastructure retry limit. Interrupted trials remain preserved. Inspect `manifest.json`, `state.json`, `trials/`, `summary.json` and `report.md`. A positive result is not guaranteed; uncertainty and regressions are reported explicitly.

`rlvr.pipeline` can attach to the repaired running experiment and carry it through evaluation. If the 1.5B training attempt stops without reward variance or any optimizer update, it validates and trains the pinned 3B configuration in `configs/jetson-3b.json`. That decision uses training evidence only. It then compares the selected base with its own trained adapter; it never compares different model sizes or substitutes a synthetic adapter. If the larger policy also produces no learning signal, it records that limitation and does not fabricate an RL comparison.

The 3B configuration uses `cuda-ready-v2`, a system prompt that explicitly states that dependencies are installed, networking is unavailable, and the agent must edit the unfinished implementation. It supplies no kernel solution or hidden test information. Training and both evaluation policies use that same prompt version.

## Run and inspect

```bash
source ~/rlvr-venv/bin/activate
source rlvr/env.sh
python -m rlvr.run train --config rlvr/configs/jetson-3b.json --output artifacts/mini-rlvr-3b-new
```

Training first runs protected baseline preflight. Each `step-*` directory holds:

- `episode-*/trajectory.json`: standard mini-swe-agent trajectory (`mini-swe-agent-1.1`).
- `episode-*/workspace/`: the agent's persistent files.
- `episode-*/turn-*.json`: sampled tokens and behavior log probabilities.
- `rollouts.json`, `candidate-*.py`, `verifier-*.json` and `.log`: complete episodes and authoritative rewards.
- `adapter/`: LoRA weights, optimizer state, and update metadata, only when reward variance permits an update.

`state.json` and `metrics.jsonl` summarize the run. Reusing the same command resumes completed groups; config and task hashes must match. Interrupted episodes move to a uniquely named `interrupted/` directory before retrying the same seed. A checkpoint is not evidence of task improvement. `updates=0` means no policy update occurred. Scores on these two training tasks do not establish generalization to other kernels.

## Checks

```bash
python -m unittest discover -s rlvr/tests -v
RLVR_DOCKER_TEST=1 python -m unittest discover -s rlvr/tests -v
```

The graded CUDA controls run on both complete decks and include late policy violations and mutation followed by an exception. They are diagnostic artifacts and never enter RL training:

```bash
python3 -m rlvr.tests.validate_graded_jetson --output artifacts/graded-controls-new
```

The opt-in test runs real mini-swe-agent through edit/observe/revise/submit steps in Docker and verifies workspace persistence, hidden-test isolation, trajectory serialization, and synchronous cleanup. Its scripted policy is solely a harness diagnostic and never enters RL data.
