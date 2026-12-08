// CUDA repair instance: train-masked-row-argmax-5
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cfloat>
#include <cmath>
#define CHECK(call, code) do { cudaError_t e = (call); if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); return code; } } while (0)
__global__ void kernel(const float* x, const float* y, float* out, int n, int rows, int cols) {
// BEGIN REPAIR
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += blockDim.x * gridDim.x) {
    int index = -1;
    float best = 0.0f;
    for (int c = 0; c < cols; ++c) {
      float value = x[r * cols + c];
      if (y[r * cols + c] > 0 && (index < 0 || value > best)) { best = value; index = c; }
    }
    out[r] = index;
  }
// END REPAIR
}
int main() {
  int rows, cols;
  if (scanf("%d%d", &rows, &cols) != 2 || rows < 1 || cols < 1 || rows * cols > 100000) return 2;
  int n = rows * cols, m = rows;
  std::vector<float> x(n), y(n), out(m, -123456.0f);
  for (int i = 0; i < n; ++i) if (scanf("%f", &x[i]) != 1) return 2;
  for (int i = 0; i < n; ++i) if (scanf("%f", &y[i]) != 1) return 2;
  int devices = 0;
  CHECK(cudaGetDeviceCount(&devices), 80);
  if (devices < 1) return 80;
  float *dx, *dy, *dout;
  CHECK(cudaMalloc(&dx, n * sizeof(float)), 80);
  CHECK(cudaMalloc(&dy, n * sizeof(float)), 80);
  CHECK(cudaMalloc(&dout, m * sizeof(float)), 80);
  CHECK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice), 80);
  CHECK(cudaMemcpy(dy, y.data(), n * sizeof(float), cudaMemcpyHostToDevice), 80);
  CHECK(cudaMemcpy(dout, out.data(), m * sizeof(float), cudaMemcpyHostToDevice), 80);
  kernel<<<(m + 128 - 1) / 128, 128>>>(dx, dy, dout, n, rows, cols);
  CHECK(cudaGetLastError(), 42);
  CHECK(cudaDeviceSynchronize(), 42);
  CHECK(cudaMemcpy(out.data(), dout, m * sizeof(float), cudaMemcpyDeviceToHost), 42);
  for (int i = 0; i < m; ++i) printf("%.9g\n", out[i]);
  cudaFree(dx); cudaFree(dy); cudaFree(dout);
  return 0;
}
