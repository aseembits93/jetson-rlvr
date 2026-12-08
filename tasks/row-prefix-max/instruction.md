Repair the CUDA kernel in /app/submission.cu (row-prefix-max).

For each position (r,c), write the largest x value among
columns 0 through c INCLUSIVE in the same row. Negative values are valid, and
each row starts a new prefix. The array y is unused. Example: [-4,-7,-2,-2,3]
produces [-4,-4,-2,-2,3].
Inputs are finite integer-valued float32 arrays; rows and cols are positive, and rows*cols <= 100000. The launcher and I/O already work. The kernel has logic bugs.

Change ONLY the code between // BEGIN REPAIR and // END REPAIR. Preserve everything else exactly. Use scalar numeric variables, array indexing, arithmetic, comparisons, if/else, and for/while loops. Scalar casts and these scalar math calls are allowed: abs, fabs, fabsf, min, max, fmin, fminf, fmax, fmaxf. The constants FLT_MAX and INFINITY are available. No other calls, preprocessor directives, strings, assembly, new pointers, external libraries, or additional kernels. CUDA builtins blockIdx.x, blockDim.x, threadIdx.x and gridDim.x are available. Performance is not scored.

Inspect the existing source, repair it, and optionally run `python3 check.py` to compile with nvcc and check public examples. The public examples are not exhaustive. Only submission.cu is graded. The reward is the mean correctness across three equally weighted hidden input families: small shapes, irregular shapes, and value edge cases. Every case contributes; there is no speed gate.

The current buggy kernel body is:
```cpp
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    int r = i / cols;
    int c = i % cols;
    float best = 0.0f;
    for (int k = 0; k < c; ++k) {
      float value = x[r * cols + k];
      if (value > best) best = value;
    }
    out[i] = best;
  }
```
The enclosing signature is `__global__ void kernel(const float* x, const float* y, float* out, int n, int rows, int cols)`.

An editing helper preserves the scaffold for you. Use a bash command in this form, placing your repaired CUDA body inside the here-document:
```bash
python3 apply_kernel.py <<'CUDA'
<your repaired kernel body goes here>
CUDA
python3 check.py
```
`apply_kernel.py` writes the supplied text between the repair markers in submission.cu. Supply only the function body; the signature and outer braces already exist. Submit after editing with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
