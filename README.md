# Jetson RLVR

**Built with Qwen.** **Train on NVIDIA T4; evaluate on an 8 GB Jetson Orin Nano.**
This is the only supported workflow. It uses **Qwen2.5-Coder-3B-Instruct**, NF4
QLoRA, mini-swe-agent, and protected verifiable rewards. Jetson training is retired.

The [workflow guide](experiments/duration/README.md) covers T4 training and
development-based checkpoint selection, then frozen adapter transfer to Jetson
for equal-budget base-versus-RL evaluation. Jetson also runs CUDA verifiers
and standalone Harbor checks.

Three [Harbor packages](tasks/README.md) provide runnable evaluation environments:

| Package | Behavior |
|---|---|
| [Masked row argmax](tasks/masked-row-argmax/) | First eligible maximum; −1 for an empty mask |
| [Row-prefix maximum](tasks/row-prefix-max/) | Inclusive prefix maxima within each row |
| [Masked cumulative sum](tasks/masked-cumsum/) | Inclusive accumulation of eligible values |

Their agent budget is four shell actions, 4,096 prompt tokens, and 1,024 generated
tokens per action. The protected verifier checks every case and averages three
equally weighted families. Policy violations score zero; infrastructure failures
abort. There is no speed or binary-success training bonus.

The completed study trained on two shorter masked-argmax repair programs for
2,000 rollouts on T4, with one action and at most 128 generated tokens per attempt.
The frozen checkpoint was evaluated on Jetson:

| Graded score | Base | RL | Relative gain |
|---|---:|---:|---:|
| Development | 0.320 | 0.445 | +39.0% |
| Previously untouched test | 0.352 | 0.477 | **+35.5%** |

This is improved partial correctness: **both models fully solved 0/64 test
attempts**. The absolute test gain was +0.125, with a paired 95% interval of
[+0.085, +0.164] conditional on this fixed suite. One training run does not establish
training-seed robustness or improvement across the three full Harbor tasks.

Recompute the published results without a GPU:

```bash
git clone https://github.com/aseembits93/jetson-rlvr.git
cd jetson-rlvr
python3 -m rlvr.learning.report
```

Release assets include the packages, adapter, validation evidence and checksums.
Historical test programs are now public; future claims require fresh splits.

[Code: Apache-2.0](LICENSE) · [Adapter: Qwen Research, non-commercial](licenses/Qwen-Research.txt) · [Notices](THIRD_PARTY.md)
