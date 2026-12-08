"""CUDA TopK with bounded filtering and exact radix selection as a fallback.

The benchmark reference is deepselect_bench/reference.py.
"""
import hashlib

import torch
from torch.utils.cpp_extension import load_inline


_CUDA_SOURCE = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

constexpr int THREADS = 256;
constexpr int CAPACITY = 2048;
using Key = unsigned long long;

__device__ uint32_t ordered_key(const void* x, int64_t offset) {
    uint32_t raw = static_cast<const uint32_t*>(x)[offset];
    return (raw & 0x80000000u) ? ~raw : (raw ^ 0x80000000u);
}

__device__ void block_sort(Key* items, int count, bool ascending_order) {
    for (int size = 2; size <= count; size *= 2) {
        for (int step = size / 2; step >= 32; step /= 2) {
            for (int slot = threadIdx.x; slot < count; slot += THREADS) {
                int partner = slot ^ step;
                if (partner > slot) {
                    Key a = items[slot], b = items[partner];
                    bool ascending = ((slot & size) == 0) == ascending_order;
                    if (ascending ? a > b : a < b) {
                        items[slot] = b;
                        items[partner] = a;
                    }
                }
            }
            __syncthreads();
        }
        for (int slot = threadIdx.x; slot < count; slot += THREADS) {
            Key value = items[slot];
            unsigned active = __activemask();
            for (int step = min(size / 2, 16); step; step /= 2) {
                Key other = __shfl_xor_sync(active, value, step);
                bool ascending = ((slot & size) == 0) == ascending_order;
                value = (ascending == ((slot & step) == 0)) ? min(value, other) : max(value, other);
            }
            items[slot] = value;
        }
        __syncthreads();
    }
}

__global__ void clear_counts(int* counts, int batch) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < batch) counts[row] = 0;
}

__global__ void filter_tiles(const void* x, const int* end, Key* candidates, int* counts,
                             int width, int stride, int k) {
    int row = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    int length = end ? end[row] : width;
    int take = length < k ? length : k;
    if (take == 0 || take == length) return;
    // The heuristic only chooses a pivot, never determines correctness. The
    // next kernel verifies the subset's size before using it for exact TopK.
    float pivot = length >= take * 1024 ? 3.0f : (length >= take * 128 ? 2.5f
                  : (length >= take * 40 ? 2.0f : (length >= take * 12 ? 1.5f : 1.0f)));
    uint32_t pivot_key = __float_as_uint(pivot) ^ 0x80000000u;
    int limit = min(length, int(blockIdx.x + 1) * 4096);
    for (int base = blockIdx.x * 4096; base < limit; base += THREADS) {
        int col = base + tid;
        uint32_t key = col < length ? ordered_key(x, int64_t(row) * stride + col) : 0;
        unsigned hits = __ballot_sync(0xffffffffu, col < length && key >= pivot_key);
        int first = 0;
        if (lane == 0 && hits) first = atomicAdd(counts + row, __popc(hits));
        first = __shfl_sync(0xffffffffu, first, 0);
        if ((hits >> lane) & 1u) {
            int slot = first + __popc(hits & ((1u << lane) - 1u));
            if (slot < CAPACITY)
                candidates[int64_t(row) * CAPACITY + slot] = (Key(key) << 32) | (0xffffffffu - uint32_t(col));
        }
    }
}

__global__ void select_rows(const void* x, const int* end, void* values, void* indices,
                           const Key* candidates, const int* counts,
                           int width, int stride, int k, int rounded_k,
                           bool index64, bool sorted_index, bool sorted_values) {
    extern __shared__ Key selected[];
    __shared__ int histogram[256], rank, above_written, ties_written;
    __shared__ int fast, sort_width;
    __shared__ uint32_t prefix, mask;
    int row = blockIdx.x, tid = threadIdx.x;
    int length = end ? end[row] : width;
    int take = length < k ? length : k;
    int64_t start = int64_t(row) * stride;
    for (int slot = tid; slot < CAPACITY; slot += THREADS) selected[slot] = 0;
    if (tid == 0) {
        rank = take;
        prefix = mask = 0;
        above_written = ties_written = 0;
        fast = take > 0 && take < length && counts[row] >= take && counts[row] <= CAPACITY;
        sort_width = 1;
        if (fast) while (sort_width < counts[row]) sort_width *= 2;
    }
    __syncthreads();
    if (fast) {
        for (int slot = tid; slot < counts[row]; slot += THREADS)
            selected[slot] = candidates[int64_t(row) * CAPACITY + slot];
        __syncthreads();
        block_sort(selected, sort_width, false);
    } else {
    for (int slot = tid; slot < rounded_k; slot += THREADS) selected[slot] = 0;
    __syncthreads();
    if (take > 0 && take < length) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int bin = tid; bin < 256; bin += THREADS) histogram[bin] = 0;
            __syncthreads();
            for (int base = 0; base < length; base += THREADS) {
                int col = base + tid;
                uint32_t key = col < length ? ordered_key(x, start + col) : 0;
                bool eligible = col < length && (key & mask) == prefix;
                unsigned active = __ballot_sync(0xffffffffu, eligible);
                if (eligible) {
                    unsigned bin = (key >> shift) & 255u;
                    unsigned peers = __match_any_sync(active, bin);
                    if ((tid & 31) == __ffs(peers) - 1)
                        atomicAdd(histogram + bin, __popc(peers));
                }
            }
            __syncthreads();
            if (tid == 0) {
                int above = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    if (above + histogram[bin] >= rank) {
                        prefix |= uint32_t(bin) << shift;
                        rank -= above;
                        break;
                    }
                    above += histogram[bin];
                }
                mask |= 255u << shift;
            }
            __syncthreads();
        }
    }
    for (int col = tid; col < length; col += THREADS) {
        uint32_t key = ordered_key(x, start + col);
        int slot = -1;
        if (take == length) slot = col;
        else if (take > 0 && key > prefix) slot = atomicAdd(&above_written, 1);
        else if (take > 0 && key == prefix) {
            int tie = atomicAdd(&ties_written, 1);
            if (tie < rank) slot = take - rank + tie;
        }
        if (slot >= 0 && slot < take)
            selected[slot] = (Key(key) << 32) | (0xffffffffu - uint32_t(col));
    }
    __syncthreads();
    }
    if (sorted_index) {
        for (int slot = tid; slot < rounded_k; slot += THREADS)
            selected[slot] = slot < take ? 0xffffffffu - uint32_t(selected[slot]) : 2147483647;
        __syncthreads();
    }
    if (sorted_index || (sorted_values && !fast)) block_sort(selected, rounded_k, sorted_index);
    for (int slot = tid; slot < k; slot += THREADS) {
        int index = slot < take
            ? (sorted_index ? int(selected[slot]) : int(0xffffffffu - uint32_t(selected[slot])))
            : 2147483647;
        int64_t out = int64_t(row) * k + slot;
        if (index64) static_cast<int64_t*>(indices)[out] = index;
        else static_cast<int32_t*>(indices)[out] = index;
        if (values) {
            static_cast<uint32_t*>(values)[out] = slot < take
                ? static_cast<const uint32_t*>(x)[start + index] : 0xff800000u;
        }
    }
}

void run(uint64_t x_ptr, uint64_t keys_ptr, uint64_t scratch_ptr, uint64_t end_ptr,
         uint64_t values_ptr, uint64_t indices_ptr, int batch, int width, int stride,
         int padded, int k, int rounded_k, bool index64, bool sorted_index,
         bool sorted_values, uint64_t stream_ptr) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    clear_counts<<<(batch + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
        reinterpret_cast<int*>(scratch_ptr), batch);
    filter_tiles<<<dim3((width + 4095) / 4096, batch), THREADS, 0, stream>>>(
        reinterpret_cast<const void*>(x_ptr), reinterpret_cast<const int*>(end_ptr),
        reinterpret_cast<Key*>(keys_ptr), reinterpret_cast<int*>(scratch_ptr), width, stride, k);
    select_rows<<<batch, THREADS, max(CAPACITY, rounded_k) * sizeof(Key), stream>>>(
        reinterpret_cast<const void*>(x_ptr), reinterpret_cast<const int*>(end_ptr),
        reinterpret_cast<void*>(values_ptr), reinterpret_cast<void*>(indices_ptr),
        reinterpret_cast<const Key*>(keys_ptr), reinterpret_cast<const int*>(scratch_ptr),
        width, stride, k, rounded_k, index64, sorted_index, sorted_values);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
"""

_CPP_SOURCE = """
#include <cstdint>
void run(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
         int, int, int, int, int, int, bool, bool, bool, uint64_t);
"""
_extension = None
_workspace = None


def topk(x, k, *, sorted=False, sorted_index=False, return_value=True,
         indices_type=torch.int64, end=None):
    if x.dtype != torch.float32:
        raise TypeError("only float32 input is supported")
    global _extension, _workspace
    if _extension is None:
        _extension = load_inline(
            name="dsbench_cuda_" + hashlib.sha256(_CUDA_SOURCE.encode()).hexdigest()[:12],
            cpp_sources=_CPP_SOURCE, cuda_sources=_CUDA_SOURCE, functions=["run"],
            extra_cflags=["-O2"], extra_cuda_cflags=["-O3"], with_cuda=True,
        )
    batch, width = x.shape
    padded = max(256, 1 << (width - 1).bit_length())
    rounded_k = 1 << (k - 1).bit_length()
    key = (batch, width, k, x.dtype, x.device, indices_type, return_value)
    if _workspace is None or _workspace[0] != key:
        indices = torch.empty((batch, k), dtype=indices_type, device=x.device)
        values = torch.empty((batch, k), dtype=x.dtype, device=x.device) if return_value else None
        candidates = torch.empty((batch, 2048), dtype=torch.int64, device=x.device)
        counts = torch.empty((batch,), dtype=torch.int32, device=x.device)
        _workspace = key, indices, values, candidates, counts
    _, indices, values, candidates, counts = _workspace
    end_ptr = end.data_ptr() if end is not None else 0
    with torch.cuda.device(x.device):
        _extension.run(
            x.data_ptr(), candidates.data_ptr(), counts.data_ptr(), end_ptr,
            values.data_ptr() if return_value else 0, indices.data_ptr(),
            batch, width, x.stride(0), padded, k, rounded_k,
            indices_type == torch.int64, sorted_index, sorted,
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    return values, indices
