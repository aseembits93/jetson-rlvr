# Third-party notices

The repository code is distributed under the [Apache License 2.0](LICENSE).
External software and downloaded model weights retain their own license terms.

## Runtime dependencies and model

The setup downloads dependencies separately. See their upstream distributions
for applicable licenses and notices:

- [Qwen2.5-Coder-3B-Instruct model card and license](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct)
- [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)
- [Harbor](https://github.com/harbor-framework/harbor)
- [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers),
  [PEFT](https://github.com/huggingface/peft), and [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)
- NVIDIA CUDA / JetPack and the NVIDIA L4T container image, under NVIDIA's terms.

The pinned Qwen2.5-Coder-3B-Instruct model uses the
[Qwen Research License](licenses/Qwen-Research.txt), which permits research and
evaluation use and requires a separate license for commercial use. The released
LoRA adapter is **Built with Qwen** and carries that agreement and the required
attribution notice. The Apache-2.0 code license does not grant commercial model rights.

Base model weights, CUDA binaries, and dependency source distributions are not
vendored in this repository. Adapter weights are a separate release asset. The repository's code license does not replace
their separate terms.

## Arithmetic operator reference notice

The masked cumulative-sum contract uses independently written CUDA repair
programs and Python test oracles. The copyright and permission notice supplied
with an arithmetic reference consulted during development is retained in
[`licenses/Operator-reference-MIT.txt`](licenses/Operator-reference-MIT.txt):
Anne Ouyang, Simon Guo, Azalia Mirhoseini; Scaling Intelligence Lab, Stanford
University (2023). No downloaded dataset or reference source distribution is
vendored here.
