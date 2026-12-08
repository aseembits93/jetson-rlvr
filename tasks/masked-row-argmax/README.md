# masked-row-argmax

A self-contained Harbor task for ARM64 Jetson Orin, CUDA 12.6, SM87.
The Docker build installs the starter and public checks under `/app`.
Only the final `submission.cu` is graded in a separate verifier container.

This is training example 5, with faults 0 and 1. It is a public
smoke/development example, not an unopened evaluation program. The full
RL protocol uses separately generated, frozen program splits.

The default verifier seed is 20261208; Harbor can override
`RLVR_EVALUATION_SEED`. Reward is graded correctness across 24 checks
in three equally weighted families. Infrastructure errors leave reward absent.

`solution/solve.sh` is an oracle control; normal agents do not receive it.
`tests/` contains its own verifier code and has no dependency on the host
repository. Build context is restricted to `environment/`.

From the repository root on Jetson:

```bash
PYTHONPATH=. ~/harbor-venv/bin/harbor run --path tasks/masked-row-argmax --agent oracle \
  --env rlvr.harbor_environment:JetsonDockerEnvironment \
  --n-concurrent 1 --job-name masked-row-argmax-oracle
```

Use a fresh job name on subsequent runs. The repository's environment
adapter enforces static network isolation on Jetson; on a compatible
Docker host the task otherwise follows Harbor's standard package layout.
