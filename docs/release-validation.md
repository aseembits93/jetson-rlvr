# Validate a Jetson release

Use an idle Orin Nano with JetPack 6.2, CUDA 12.6, Docker/NVIDIA runtime access,
and `uv`. These checks require exclusive GPU access. Preserve running experiments;
finish their current episode and reserve a separate validation window.

Clone the release into a new directory. The bootstrap scripts refuse to overwrite
existing environments. The policy and Harbor interpreters must remain separate.

```bash
git clone https://github.com/aseembits93/jetson-rlvr.git jetson-rlvr-check
cd jetson-rlvr-check
bash rlvr/bootstrap_jetson.sh "$PWD/.venv-policy"
bash rlvr/bootstrap_harbor.sh "$PWD/.venv-harbor"
source rlvr/env.sh
export PYTHONNOUSERSITE=1

docker build -f rlvr/Dockerfile.jetson -t rlvr-release-check:jetson rlvr
.venv-policy/bin/python -m rlvr.configure \
  --image rlvr-release-check:jetson --output artifacts/release-config.json \
  --policy-python "$PWD/.venv-policy/bin/python" \
  --harbor-python "$PWD/.venv-harbor/bin/python"

.venv-harbor/bin/python -m rlvr.release_check packages \
  --output artifacts/release-packages
.venv-policy/bin/python -m rlvr.release_check policy \
  --config artifacts/release-config.json --output artifacts/release-policy
```

The package check builds the actual published directories and runs each oracle
solution through Harbor. All three must score 1.0. It also grades untouched
starters, controlled partial solutions, and invalid submissions. Starters must
score below 1.0; partial solutions must score strictly between 0 and 1; policy
violations must score 0. An injected verifier configuration error must remain an
infrastructure exception and produce no reward file.

The policy check loads the pinned 3B model, verifies CUDA/NF4 backward computation,
performs a synthetic optimizer update at the full 4,096 + 1,024 token budget,
and runs one real mini-swe-agent episode through the protected grader. The
synthetic adapter is never supplied to that episode or an RL experiment. The
agent's score is a recorded observation, not an installation pass threshold.
These checks do not establish RL improvement.
The episode uses a separate diagnostic configuration for the fixed public
package; the supplied qualification configuration remains unchanged.

Inspect each output directory's `state.json`, `summary.json`, and detailed logs.
Use fresh output paths for retries; failures are preserved. Virtual environments
are new, while immutable model downloads and Docker layers may use local caches.
Published release evidence should state that distinction.

For the Harbor executable directly, include the checkout on Python's import
path so Harbor can load the Jetson environment adapter:

```bash
PYTHONPATH=. .venv-harbor/bin/harbor run --path tasks --agent oracle \
  --env rlvr.harbor_environment:JetsonDockerEnvironment \
  --n-concurrent 1 --job-name published-oracle
```

Release only the validated commit after CPU CI also passes. Attach the package
and policy summaries, dependency versions, checksums, and supported device
information to the versioned release. Keep model-comparison claims tied to the
separate frozen training and held-out evaluation reports.

For releases that include the duration study, also run its 24-fixture conformance
and configured numerical preflight on both Jetson and T4 using the same pinned
NF4 files. Check cold/resident sampling, gradient direction, reset and saved
checkpoint reload. Compare the published generator, prompts and input decks with
the recorded implementation. Recompute every published score from the paired
episode records with `python3 -m rlvr.learning.report`.
Use the study guide's explicit `backend:cudaMallocAsync` allocator override for
these short controls; retain `expandable_segments:True` for the full Harbor
policy check. Record the allocator used alongside each validation result.

Validate the released adapter bytes against the recorded weight digest. Record
any publication-only changes to paths or metadata separately; never change
weights or silently relabel old tests as newly held out. Include the loader's
cache-management recovery and preserved failure in the study evidence.
