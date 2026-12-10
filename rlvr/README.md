# Jetson repair training

See the [three-task experiment protocol](repair/README.md) for installation,
qualification, QLoRA training, and paired Harbor evaluation. The checked-in
[Harbor tasks](../tasks/README.md) provide standalone development examples.

The [duration study](../experiments/duration/README.md) provides the measured
T4-to-Jetson experiment, generated short-action tasks, portable pinned weights,
guarded resident QLoRA updates and frozen checkpoint evaluation. Recompute its
public episode statistics with `python3 -m rlvr.learning.report`.
