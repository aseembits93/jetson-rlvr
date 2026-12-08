"""Authored CUDA control: run-based union/find and parallel boundary list ranking.

Border-following conventions are derived from OpenCV 4.12.0 contours_new.cpp
and contours_common.hpp (Apache-2.0). See licenses/OpenCV-Apache-2.0.txt.
This is an evaluator control, not an AI-agent result.
"""

from torch.utils.cpp_extension import load_inline

CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <vector>

__device__ __forceinline__ int root(volatile int* parent, int p) {
    int next = parent[p];
    while (next != p) { p = next; next = parent[p]; }
    return p;
}
__device__ __forceinline__ void unite(int* parent, int a, int b) {
    while (true) {
        a = root(parent, a); b = root(parent, b);
        if (a == b) return;
        int hi = max(a,b), lo = min(a,b);
        if (atomicCAS(parent + hi, hi, lo) == hi) return;
    }
}
__device__ __forceinline__ unsigned char pixel(const unsigned char* x, int y, int col,
                                               int h, int w, int stride) {
    return (y >= 1 && y <= h && col >= 1 && col <= w) ? (x[(y-1)*stride+col-1] != 0) : 0;
}
__global__ void initialize(const unsigned char* x, unsigned char* m, int* parent,
                          int h, int w, int stride, int pitch, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int y = p / pitch, col = p % pitch;
    unsigned char v = p < n ? pixel(x,y,col,h,w,stride) : 0;
    bool change = col == 0 || v != pixel(x,y,col-1,h,w,stride);
    unsigned changes = __ballot_sync(0xffffffffu, change);
    if (p >= n) return;
    unsigned prior = changes & (0xffffffffu >> (31-(p&31)));
    // The padded frame is a single known exterior-background component.
    // Seed it directly to avoid serial union chains down the image border.
    parent[p] = (y==0 || y==h+1 || col==0 || col>w) ? 0 :
                (prior ? (p&~31) + 31 - __clz(prior) : (p&~31)-1);
    m[p] = v;
}
__global__ void flatten(int* parent, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n) atomicMin(parent+p, root(parent,p));
}
__global__ void join_rows(const unsigned char* m, int* parent, int pitch, int n, int width) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < pitch || p >= n) return;
    int col = p % pitch;
    unsigned char v = m[p], above = m[p-pitch];
    // Seeding the right padding to root zero cuts its original leftward run
    // link. Reconnect any in-image background run that touches that padding.
    if (col == width && !v) unite(parent,p,0);
    // One edge per overlap of two horizontal runs suffices for vertical connectivity.
    if (v == above && (col == 0 || m[p-1] != v || m[p-pitch-1] != v))
        unite(parent,p,p-pitch);
    // Foreground is 8-connected; its complementary background is 4-connected.
    if (v && !above) {
        if (col > 0 && m[p-pitch-1]) unite(parent,p,p-pitch-1);
        if (col+1 < pitch && m[p-pitch+1]) unite(parent,p,p-pitch+1);
    }
}
__device__ __forceinline__ int step_x(int d) { return int((0x901au>>(2*d))&3u)-1; }
__device__ __forceinline__ int step_y(int d) { return int((0xa901u>>(2*d))&3u)-1; }
__device__ __forceinline__ int delta(int d,int pitch) { return step_x(d)+step_y(d)*pitch; }
__device__ __forceinline__ unsigned backs(unsigned b) {
    return b ? (b & ~((b>>1)|(b<<7)) & 255u) : 1u;
}
__global__ void neighbors(const unsigned char* m, unsigned char* masks, int* sizes,
                          int pitch, int n) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n) return;
    unsigned b=0;
    if(m[p]) {
        #pragma unroll
        for(int d=0;d<8;++d) b |= unsigned(m[p+delta(d,pitch)]!=0)<<d;
    }
    masks[p]=b;
    if(sizes) sizes[p]=m[p] ? __popc(backs(b)) : 0;
}
__device__ __forceinline__ int state_id(int p, int e, unsigned b, const int* prefix) {
    return (p ? prefix[p-1] : 0)+__popc(backs(b)&((1u<<e)-1));
}
__global__ void build_links(const unsigned char* m, const unsigned char* masks,
                            const int* parent, const int* prefix, int* links, int* ranks,
                            int* owners, int* starts, int* tails, int pitch, int n) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n) return;
    starts[p]=-1; tails[p]=-1;
    if(!m[p]) return;
    unsigned b=masks[p], valid=backs(b);
    bool outer=parent[p]==p && parent[p-1]==0;
    int initial=0;
    if(outer && b) {
        initial=4;
        do {initial=(initial+7)&7;} while(!(b&(1u<<initial)));
    }
    while(valid) {
        int e=__ffs(valid)-1; valid &= valid-1;
        int id=state_id(p,e,b,prefix), pred=id;
        if(b) {
            int q=p+delta(e,pitch), previous=(e+4)&7;
            unsigned qb=masks[q];
            do {previous=(previous+7)&7;} while(!(qb&(1u<<previous)));
            // Interior triangular faces can leave the boundary-state subset.
            // Keep such states unrooted; only the selected external cycle emits.
            if(backs(qb)&(1u<<previous)) pred=state_id(q,previous,qb,prefix);
        }
        owners[id]=p;
        bool start=outer && e==initial;
        links[id]=start ? id : pred;
        ranks[id]=start ? 0 : 1;
        if(start) {starts[p]=id; tails[p]=pred;}
    }
}
__global__ void jump_links(const int* old_links, const int* old_ranks,
                           int* links, int* ranks, const int* prefix, int n) {
    int total=prefix[n-1];
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<total;i+=gridDim.x*blockDim.x) {
        int prev=old_links[i];
        links[i]=old_links[prev];
        ranks[i]=old_ranks[i]+old_ranks[prev];
    }
}
__global__ void lengths(const int* starts, const int* tails, const int* ranks,
                        uint64_t* pairs,int n) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p<n) pairs[n-1-p]=starts[p]>=0 ? (uint64_t(ranks[tails[p]]+1)<<32)|1 : 0;
}
__global__ void emit_headers(const int* starts, const uint64_t* pairs, const uint64_t* sums,
                            int* offsets,int* hierarchy,int* counts,int n) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n) return;
    int c=int(sums[n-1]&0xffffffffu), np=int(sums[n-1]>>32);
    if(p==0) {counts[0]=c;counts[1]=np;offsets[c]=np;}
    if(starts[p]<0) return;
    int i=n-1-p, index=int(sums[i]&0xffffffffu)-1;
    offsets[index]=int((sums[i]-pairs[i])>>32);
    hierarchy[4*index]=index+1<c ? index+1 : -1;
    hierarchy[4*index+1]=index ? index-1 : -1;
    hierarchy[4*index+2]=hierarchy[4*index+3]=-1;
}
__global__ void emit_points(const int* links,const int* ranks,const int* owners,const int* starts,
                           const int* prefix,const uint64_t* pairs,const uint64_t* sums,
                           int* points,int pitch,int n) {
    int total=prefix[n-1];
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<total;i+=gridDim.x*blockDim.x) {
        int head=links[i], p=owners[head];
        if(starts[p]!=head) continue;
        int rev=n-1-p, begin=int((sums[rev]-pairs[rev])>>32);
        int out=begin+ranks[i], pixel=owners[i];
        points[2*out]=pixel%pitch-1; points[2*out+1]=pixel/pitch-1;
    }
}
// Small images amortize fewer launches with serial tracing per component.
// Neighbor bits replace dependent byte loads in the eight-direction search.
__device__ int trace_bits(const unsigned char* masks,int start,int pitch,int limit,int* points,int offset) {
    unsigned b=__ldg(masks+start);
    if(!b) {
        if(points) {points[2*offset]=start%pitch-1;points[2*offset+1]=start/pitch-1;}
        return 1;
    }
    int dir=4;
    do {dir=(dir+7)&7;} while(!(b&(1u<<dir)));
    int first=start+delta(dir,pitch),current=start,count=0;
    int x=start%pitch-1,y=start/pitch-1;
    do {
        unsigned bits=__ldg(masks+current);
        int base=(dir+1)&7;
        unsigned rotated=((bits>>base)|(bits<<(8-base)))&255u;
        dir=(base+__ffs(rotated)-1)&7;
        int next=current+delta(dir,pitch);
        if(points) {points[2*(offset+count)]=x;points[2*(offset+count)+1]=y;}
        ++count;
        if(next==start && current==first) return count;
        x+=step_x(dir);y+=step_y(dir);current=next;dir=(dir+4)&7;
    } while(count<limit);
    return count;
}
__global__ void small_lengths(const unsigned char* m,const unsigned char* masks,const int* parent,
                              uint64_t* pairs,int pitch,int n,int limit) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n) return;
    pairs[n-1-p]=(m[p] && parent[p]==p && parent[p-1]==0)
                 ? (uint64_t(trace_bits(masks,p,pitch,limit,nullptr,0))<<32)|1 : 0;
}
__global__ void small_emit(const unsigned char* masks,const uint64_t* pairs,const uint64_t* sums,
                          int* points,int* offsets,int* hierarchy,int* counts,int pitch,int n,int limit) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int c=int(sums[n-1]&0xffffffffu),p=int(sums[n-1]>>32);
    if(i==0) {counts[0]=c;counts[1]=p;offsets[c]=p;}
    if(!pairs[i]) return;
    int index=int(sums[i]&0xffffffffu)-1,begin=int((sums[i]-pairs[i])>>32);
    offsets[index]=begin;
    hierarchy[4*index]=index+1<c ? index+1 : -1;
    hierarchy[4*index+1]=index ? index-1 : -1;
    hierarchy[4*index+2]=hierarchy[4*index+3]=-1;
    trace_bits(masks,n-1-i,pitch,limit,points,begin);
}

std::vector<torch::Tensor> contours(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type()==torch::kUInt8 && x.dim()==2 && x.stride(1)==1,
                "expected CUDA uint8 mask with contiguous columns");
    c10::cuda::CUDAGuard guard(x.device());
    int h=x.size(0), w=x.size(1), pitch=((w+2+31)/32)*32, n=(h+2)*pitch, area=h*w;
    TORCH_CHECK(h>0 && w>0 && h<=4096 && w<=4096,"invalid mask size");
    auto stream=c10::cuda::getCurrentCUDAStream();
    auto i32=x.options().dtype(torch::kInt32), i64=x.options().dtype(torch::kInt64);
    // Reuse allocation-only scratch on the same shape/device/stream. Every
    // input-dependent workspace element is rebuilt below on every call.
    // Returned output buffers remain fresh and are never stored in this cache.
    struct Scratch {
        int h=-1,w=-1,device=-1;
        cudaStream_t stream=nullptr;
        std::vector<torch::Tensor> buffers;
    };
    static thread_local Scratch cache;
    if(cache.h!=h || cache.w!=w || cache.device!=x.get_device() || cache.stream!=stream.stream()) {
        cache.buffers.clear();
        cache.h=h;cache.w=w;cache.device=x.get_device();cache.stream=stream.stream();
    }
    size_t cursor=0;
    auto scratch=[&](int64_t size,const torch::TensorOptions& options) {
        if(cursor==cache.buffers.size()) cache.buffers.push_back(torch::empty({size},options));
        return cache.buffers[cursor++];
    };

    auto m=scratch(n,x.options()), parent=scratch(n,i32), masks=scratch(n,x.options());
    auto pairs=scratch(n,i64), sums=scratch(n,i64);
    auto points=torch::empty({8*area,2},i32), offsets=torch::empty({area+1},i32);
    auto hierarchy=torch::empty({area,4},i32), counts=torch::empty({2},i32);
    int blocks=(n+255)/256;
    initialize<<<blocks,256,0,stream>>>(x.data_ptr<unsigned char>(),m.data_ptr<unsigned char>(),parent.data_ptr<int>(),h,w,x.stride(0),pitch,n);
    // Small masks need only the final flatten: unite() follows the run roots.
    // The initial compression remains useful on large masks.
    if(area>512*512) flatten<<<blocks,256,0,stream>>>(parent.data_ptr<int>(),n);
    join_rows<<<blocks,256,0,stream>>>(m.data_ptr<unsigned char>(),parent.data_ptr<int>(),pitch,n,w);
    flatten<<<blocks,256,0,stream>>>(parent.data_ptr<int>(),n);
    if(area<=512*512) {
        neighbors<<<blocks,256,0,stream>>>(m.data_ptr<unsigned char>(),masks.data_ptr<unsigned char>(),nullptr,pitch,n);
        small_lengths<<<blocks,256,0,stream>>>(m.data_ptr<unsigned char>(),masks.data_ptr<unsigned char>(),parent.data_ptr<int>(),(uint64_t*)pairs.data_ptr<int64_t>(),pitch,n,8*area);
        size_t bytes=0;
        C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr,bytes,(uint64_t*)pairs.data_ptr<int64_t>(),(uint64_t*)sums.data_ptr<int64_t>(),n,stream));
        auto temp=scratch(int64_t(bytes),x.options());
        C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(temp.data_ptr(),bytes,(uint64_t*)pairs.data_ptr<int64_t>(),(uint64_t*)sums.data_ptr<int64_t>(),n,stream));
        small_emit<<<blocks,256,0,stream>>>(masks.data_ptr<unsigned char>(),(uint64_t*)pairs.data_ptr<int64_t>(),(uint64_t*)sums.data_ptr<int64_t>(),points.data_ptr<int>(),offsets.data_ptr<int>(),hierarchy.data_ptr<int>(),counts.data_ptr<int>(),pitch,n,8*area);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {points,offsets,hierarchy,counts};
    }
    auto sizes=scratch(n,i32), prefix=scratch(n,i32);
    auto links=scratch(4*n,i32), ranks=scratch(4*n,i32);
    auto links2=scratch(4*n,i32), ranks2=scratch(4*n,i32), owners=scratch(4*n,i32);
    auto starts=scratch(n,i32), tails=scratch(n,i32);
    neighbors<<<blocks,256,0,stream>>>(m.data_ptr<unsigned char>(),masks.data_ptr<unsigned char>(),sizes.data_ptr<int>(),pitch,n);
    size_t byte32=0,byte64=0;
    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr,byte32,sizes.data_ptr<int>(),prefix.data_ptr<int>(),n,stream));
    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr,byte64,(uint64_t*)pairs.data_ptr<int64_t>(),(uint64_t*)sums.data_ptr<int64_t>(),n,stream));
    auto workspace=scratch(int64_t(std::max(byte32,byte64)),x.options());
    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(workspace.data_ptr(),byte32,sizes.data_ptr<int>(),prefix.data_ptr<int>(),n,stream));
    build_links<<<blocks,256,0,stream>>>(m.data_ptr<unsigned char>(),masks.data_ptr<unsigned char>(),parent.data_ptr<int>(),prefix.data_ptr<int>(),links.data_ptr<int>(),ranks.data_ptr<int>(),owners.data_ptr<int>(),starts.data_ptr<int>(),tails.data_ptr<int>(),pitch,n);
    int link_blocks=std::min(320,(4*n+255)/256);
    for(int span=1;span<8*area;span*=2) {
        jump_links<<<link_blocks,256,0,stream>>>(links.data_ptr<int>(),ranks.data_ptr<int>(),links2.data_ptr<int>(),ranks2.data_ptr<int>(),prefix.data_ptr<int>(),n);
        std::swap(links,links2);std::swap(ranks,ranks2);
    }
    lengths<<<blocks,256,0,stream>>>(starts.data_ptr<int>(),tails.data_ptr<int>(),ranks.data_ptr<int>(),(uint64_t*)pairs.data_ptr<int64_t>(),n);
    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(workspace.data_ptr(),byte64,(uint64_t*)pairs.data_ptr<int64_t>(),(uint64_t*)sums.data_ptr<int64_t>(),n,stream));
    emit_headers<<<blocks,256,0,stream>>>(starts.data_ptr<int>(),(uint64_t*)pairs.data_ptr<int64_t>(),(uint64_t*)sums.data_ptr<int64_t>(),offsets.data_ptr<int>(),hierarchy.data_ptr<int>(),counts.data_ptr<int>(),n);
    emit_points<<<link_blocks,256,0,stream>>>(links.data_ptr<int>(),ranks.data_ptr<int>(),owners.data_ptr<int>(),starts.data_ptr<int>(),prefix.data_ptr<int>(),(uint64_t*)pairs.data_ptr<int64_t>(),(uint64_t*)sums.data_ptr<int64_t>(),points.data_ptr<int>(),pitch,n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {points,offsets,hierarchy,counts};
}

"""

_module = None


def find_contours(mask):
    global _module
    if _module is None:
        _module = load_inline(
            name="contour_external_none_v3",
            cpp_sources="std::vector<torch::Tensor> contours(torch::Tensor);",
            cuda_sources=CUDA,
            functions=["contours"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return tuple(_module.contours(mask))
