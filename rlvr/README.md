# T4 training → Jetson evaluation

The only supported workflow is QLoRA RL training on NVIDIA T4, development-based
checkpoint selection, then frozen base-versus-RL evaluation on Jetson Orin Nano.
Jetson training is retired.

Follow the [workflow guide](../experiments/duration/README.md) for installation,
the task generator, training, adapter transfer and evaluation commands. Both
hosts load the same pinned NF4 base. The generated short-action study uses
mini-swe-agent and protected family-balanced rewards.

The [three Harbor packages](../tasks/README.md) remain available for independent
Jetson verifier and agent evaluation. Their [package guide](repair/README.md)
explains the task contracts and evaluation setup. The older Jetson qualification,
36-group training and 144-episode experiment recipe is no longer supported.
Historical helpers and frozen evidence remain for inspection and reproduction.

Recompute the published study statistics without a GPU:

```bash
python3 -m rlvr.learning.report
```
