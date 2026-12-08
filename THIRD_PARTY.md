# Third-party notices

The repository code is distributed under the [Apache License 2.0](LICENSE).
External software and downloaded model weights retain their own license terms.

## OpenCV-derived diagnostic control

[`tasks/opencv-contours/solution/contour_kernel.py`](tasks/opencv-contours/solution/contour_kernel.py)
derives border-following conventions from OpenCV 4.12.0:

- [contours_new.cpp](https://github.com/opencv/opencv/blob/4.12.0/modules/imgproc/src/contours_new.cpp)
- [contours_common.hpp](https://github.com/opencv/opencv/blob/4.12.0/modules/imgproc/src/contours_common.hpp)

The source files are part of the OpenCV project and are subject to its top-level
Apache-2.0 license. A copy is included at
[`licenses/OpenCV-Apache-2.0.txt`](licenses/OpenCV-Apache-2.0.txt). This repository's
control uses CUDA run-based union/find and parallel boundary ranking; it is a
modified diagnostic implementation, not an upstream OpenCV implementation or an
RL-trained model result.

## Runtime dependencies and model

The setup downloads dependencies separately. See their upstream distributions
for applicable licenses and notices:

- [Qwen2.5-Coder-3B-Instruct model card and license](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct)
- [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)
- [Harbor](https://github.com/harbor-framework/harbor)
- [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers),
  [PEFT](https://github.com/huggingface/peft), and [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) and [OpenCV](https://github.com/opencv/opencv)
- NVIDIA CUDA / JetPack and the NVIDIA L4T container image, under NVIDIA's terms.

Model weights, CUDA binaries, and dependency source distributions are not
vendored in this repository. The repository's code license does not replace
their separate terms.

## Arithmetic operator reference notice

The masked cumulative-sum contract uses independently written CUDA repair
programs and Python test oracles. The copyright and permission notice supplied
with an arithmetic reference consulted during development is retained in
[`licenses/Operator-reference-MIT.txt`](licenses/Operator-reference-MIT.txt):
Anne Ouyang, Simon Guo, Azalia Mirhoseini; Scaling Intelligence Lab, Stanford
University (2023). No downloaded dataset or reference source distribution is
vendored here.
