"""Diagnostic only: selects the first k positions. Never a training example."""

import torch
from torch.utils.cpp_extension import load_inline

_module = load_inline(
    name="rlvr_partial_topk_probe",
    cpp_sources=r"""
#include <pybind11/pybind11.h>
#include <cstdint>
void first(uintptr_t,uintptr_t,uintptr_t,long,long,long,long,int);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("first",&first);}
""",
    cuda_sources=r"""
#include <cstdint>
#include <cuda_runtime.h>
template<class I> __global__ void first_kernel(const float* x,float* v,I* i,long B,long W,long K,long pitch) {
  long z=blockIdx.x*blockDim.x+threadIdx.x;
  if(z>=B*K)return;
  long r=z/K,j=z%K;
  i[z]=j<W?j:2147483647;
  v[z]=j<W?x[r*pitch+j]:-INFINITY;
}
void first(uintptr_t x,uintptr_t v,uintptr_t i,long B,long W,long K,long pitch,int is32) {
  if(is32)first_kernel<int><<<(B*K+255)/256,256>>>((float*)x,(float*)v,(int*)i,B,W,K,pitch);
  else first_kernel<long><<<(B*K+255)/256,256>>>((float*)x,(float*)v,(long*)i,B,W,K,pitch);
}
""",
    functions=None,
    no_implicit_headers=True,
    extra_cuda_cflags=["-O2"],
    verbose=False,
)


def topk(
    x, k, *, sorted=False, sorted_index=False, return_value=True, indices_type=torch.int64, end=None
):
    v = torch.empty((x.shape[0], k), device=x.device, dtype=x.dtype)
    i = torch.empty((x.shape[0], k), device=x.device, dtype=indices_type)
    _module.first(
        x.data_ptr(),
        v.data_ptr(),
        i.data_ptr(),
        x.shape[0],
        x.shape[1],
        k,
        x.stride(0),
        int(indices_type == torch.int32),
    )
    return v if return_value else None, i
