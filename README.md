# Jetson RLVR

**Built with Qwen.** Train and evaluate CUDA repair agents with **Qwen2.5-Coder-3B-Instruct**, NF4 QLoRA,
mini-swe-agent, and protected verifiable rewards. The repository supports an
**8 GB Jetson Orin Nano** and optional T4 training with final evaluation on Jetson.

Three standalone [Harbor packages](tasks/README.md) provide runnable CUDA environments:

| Package | Behavior |
|---|---|
| [Masked row argmax](tasks/masked-row-argmax/) | First eligible maximum; −1 for an empty mask |
| [Row-prefix maximum](tasks/row-prefix-max/) | Inclusive prefix maxima within each row |
| [Masked cumulative sum](tasks/masked-cumsum/) | Inclusive accumulation of eligible values |

Their agent budget is four shell actions, 4,096 prompt tokens, and 1,024 generated
tokens per action. The protected verifier checks every case and averages three
equally weighted families. Policy violations score zero; infrastructure failures
abort. There is no speed or binary-success training bonus.

A separate [duration study](experiments/duration/README.md) trained on two shorter
masked-argmax repair programs for 2,000 rollouts on T4. Each attempt used one action
and at most 128 generated tokens. The frozen checkpoint was evaluated on Jetson:

| Graded score | Base | RL | Relative gain |
|---|---:|---:|---:|
| Development | 0.320 | 0.445 | +39.0% |
| Previously untouched test | 0.352 | 0.477 | **+35.5%** |

This is improved partial correctness: **neither model fully solved any of the 64
test attempts**. The test gain was +0.125, with a paired 95% interval of
[+0.085, +0.164] conditional on the fixed suite. One training run does not establish
training-seed robustness or improvement across the three full Harbor tasks.

Recompute the published results without a GPU:

```bash
git clone https://github.com/aseembits93/jetson-rlvr.git
cd jetson-rlvr
python3 -m rlvr.learning.report
```

Follow the [setup guide](rlvr/repair/README.md) for Harbor training, or the
[study instructions](experiments/duration/README.md) to inspect the generator,
retrain, or evaluate the released adapter. Release assets include the three
packages, adapter, validation evidence, and checksums. Historical test programs
are now public; future claims require fresh evaluation splits.

[Code: Apache-2.0](LICENSE) · [Adapter: Qwen Research, non-commercial](licenses/Qwen-Research.txt) · [Notices](THIRD_PARTY.md)
