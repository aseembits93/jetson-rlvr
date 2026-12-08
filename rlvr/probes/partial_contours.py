"""Diagnostic only: returns the first foreground pixel, not full contours. Never training data."""

import torch
from torch.utils.cpp_extension import load_inline

_module = load_inline(
    name="rlvr_partial_contours_probe",
    cpp_sources=r"""
#include <pybind11/pybind11.h>
#include <cstdint>
void first(uintptr_t,int,int,long,uintptr_t,uintptr_t,uintptr_t,uintptr_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("first",&first);}
""",
    cuda_sources=r"""
#include <cstdint>
#include <cuda_runtime.h>
__global__ void first_kernel(const unsigned char* x, int H, int W, long pitch,
                             int* p, int* o, int* h, int* c) {
  o[0]=0; o[1]=0; c[0]=0; c[1]=0;
  for(int j=0;j<4;j++)h[j]=-1;
  for(int y=0;y<H;y++)for(int z=0;z<W;z++)if(x[y*pitch+z]) {
    p[0]=z; p[1]=y; o[1]=1; c[0]=1; c[1]=1; return;
  }
}
void first(uintptr_t x,int H,int W,long pitch,uintptr_t p,uintptr_t o,uintptr_t h,uintptr_t c) {
  first_kernel<<<1,1>>>((unsigned char*)x,H,W,pitch,(int*)p,(int*)o,(int*)h,(int*)c);
}
""",
    functions=None,
    no_implicit_headers=True,
    extra_cuda_cflags=["-O2"],
    verbose=False,
)


def find_contours(mask):
    p = torch.empty((1, 2), device=mask.device, dtype=torch.int32)
    o = torch.empty(2, device=mask.device, dtype=torch.int32)
    h = torch.empty((1, 4), device=mask.device, dtype=torch.int32)
    c = torch.empty(2, device=mask.device, dtype=torch.int32)
    _module.first(
        mask.data_ptr(),
        mask.shape[0],
        mask.shape[1],
        mask.stride(0),
        p.data_ptr(),
        o.data_ptr(),
        h.data_ptr(),
        c.data_ptr(),
    )
    return p, o, h, c
