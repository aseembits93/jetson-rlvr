Repair the CUDA kernel in /app/submission.cu (masked-cumsum).

For every position (r,c), sum x[r*cols+k] over
columns 0 through c INCLUSIVE whose matching y[r*cols+k] is 1. Every y entry
is exactly 0 or 1. Each row has its own prefix, and a masked-out position still
receives the accumulated sum. Example: x=[2,-3,5,4], y=[1,0,1,0] gives
[2,2,7,7]. Write all rows*cols outputs.
Inputs are finite float32 arrays, including fractional values; rows and cols are positive, and rows*cols <= 100000. The launcher and I/O already work. The kernel has logic bugs.

Change ONLY the code between // BEGIN REPAIR and // END REPAIR. Preserve everything else exactly. Use scalar numeric variables, array indexing, arithmetic, comparisons, if/else, and for/while loops. Scalar casts and these scalar math calls are allowed: abs, fabs, fabsf, min, max, fmin, fminf, fmax, fmaxf. The constants FLT_MAX and INFINITY are available. No other calls, preprocessor directives, strings, assembly, new pointers, external libraries, or additional kernels. CUDA builtins blockIdx.x, blockDim.x, threadIdx.x and gridDim.x are available. Performance is not scored.

Inspect the existing source, repair it, and optionally run `python3 check.py` to compile with nvcc and check public examples. The public examples are not exhaustive. Only submission.cu is graded. The reward is the mean correctness across three equally weighted hidden input families: small shapes, irregular shapes, and value edge cases. Every case contributes; there is no speed gate.

The current buggy kernel body is:
```cpp
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    int r = i / cols;
    int c = i % cols;
    float total = 0.0f;
    for (int k = 0; k < c; ++k) {
      if (y[r * cols + k] >= 0) total += x[r * cols + k];
    }
    out[i] = total;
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
