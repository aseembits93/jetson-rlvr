# Jetson RLVR

Train a coding model with reinforcement learning from verifiable rewards on an
**8 GB NVIDIA Jetson Orin Nano**. Everything runs locally: Qwen2.5-Coder-3B-Instruct
with NF4 QLoRA, the mini-swe-agent coding harness, CUDA verification, and Harbor
evaluation.

The agent repairs CUDA kernels in a working scaffold. The three [Harbor packages](tasks/README.md) are:

| Task | Required behavior |
|---|---|
| [Masked row argmax](tasks/masked-row-argmax/) | Select the first eligible maximum; return −1 for empty masks |
| [Row-prefix maximum](tasks/row-prefix-max/) | Compute inclusive prefix maxima independently within each row |
| [Masked cumulative sum](tasks/masked-cumsum/) | Accumulate eligible values, including the current column |

Each episode permits four shell actions, 4,096 prompt tokens, and 1,024 generated
tokens per action. The agent can inspect, edit, and test kernels.
Only the final source reaches the protected verifier.

The **graded correctness reward** averages three equally weighted families:
small shapes, irregular shapes, and value edge cases. Each family contains eight
checks. Policy violations score zero; infrastructure errors abort. Speed and
binary success provide no training bonus.

On a prepared Jetson:

```bash
python -m rlvr.configure --output artifacts/repair-config.json
python -m rlvr.repair.search \
  --config artifacts/repair-config.json --output artifacts/qualification
python -m rlvr.repair.experiment \
  --search artifacts/qualification --output artifacts/experiment
```

For direct Harbor runs, see [package instructions](tasks/README.md). Follow the
[setup and experiment protocol](rlvr/repair/README.md) for training. It covers
JetPack, separate policy and Harbor environments, the ARM64 Docker image, and
reproducible commands. See also the [release validation procedure](docs/release-validation.md).

Qualification checks repeated base attempts and fresh-input verifier consistency.
Training then allows 36 groups of four trajectories. Harbor compares base and
adapter on 24 development episodes; a passing development gate opens 144 held-out
episodes. Both policies receive identical budgets and paired seeds. Program
splits, checkpoint selection, and evaluation seeds are frozen before training.

**Experimental:** qualification establishes learning potential, not demonstrated
RL improvement. Reports retain failures, regressions, and uncertainty. Track `artifacts/experiment/state.json`. Model weights and run artifacts
are generated locally.

[Apache-2.0](LICENSE) · [Third-party notices](THIRD_PARTY.md)
