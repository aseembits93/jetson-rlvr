"""Independent CUDA control: histogram cutoff, compaction, then local sorting.

Unlike custom_kernel.py's guessed pivot, the first pass counts the entire valid
input and derives a guaranteed TopK superset from its histogram. Oversized cutoff
buckets use bit-by-bit rank selection, including ties and infinities.
"""
import hashlib

import torch
from torch.utils.cpp_extension import load_inline


_CUDA_SOURCE = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

using Item = unsigned long long;
constexpr int LANES = 256;
constexpr int BINS = 16;
constexpr int STATE = BINS + 5;
constexpr int ROOM = 2048;

__device__ uint32_t bits_at(const void* input, int64_t position) {
    return static_cast<const uint32_t*>(input)[position];
}
__device__ uint32_t rank_key(uint32_t bits) {
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}
__device__ int bucket(uint32_t bits) {
    float value = __uint_as_float(bits);
    // Nonuniform bins spend resolution in the upper tail. Clamping and the
    // exact overflow fallback preserve correctness for every distribution.
    if (value < 1.0f) return 0;
    if (value < 1.5f) return 1;
    if (value >= 3.125f) return BINS - 1;
    return 2 + __float2int_rd((value - 1.5f) * 8.0f);
}
__device__ Item encode(uint32_t bits, int index) {
    return (Item(rank_key(bits)) << 32) | (0xffffffffu - uint32_t(index));
}

__global__ void initialize(int* state, int count) {
    int pos = blockIdx.x * LANES + threadIdx.x;
    if (pos < count) state[pos] = 0;
}

__global__ void count_tiles(const void* input, const int* ends, int* state,
                            int width, int stride) {
    __shared__ int local[BINS * (LANES / 32)];
    int tid = threadIdx.x, row = blockIdx.y;
    if (tid < BINS * (LANES / 32)) local[tid] = 0;
    __syncthreads();
    int length = ends ? ends[row] : width;
    int stop = min(length, int(blockIdx.x + 1) * 4096);
    for (int base = blockIdx.x * 4096; base < stop; base += LANES) {
        int column = base + tid;
        unsigned active = __ballot_sync(0xffffffffu, column < length);
        if (column < length) {
            int bin = bucket(bits_at(input, int64_t(row) * stride + column));
            unsigned peers = __match_any_sync(active, bin);
            if ((tid & 31) == __ffs(peers) - 1) atomicAdd(local + (tid / 32) * BINS + bin, __popc(peers));
        }
    }
    __syncthreads();
    if (tid < BINS) {
        int sum = 0;
        for (int warp = 0; warp < LANES / 32; ++warp) sum += local[warp * BINS + tid];
        if (sum) atomicAdd(state + row * STATE + tid, sum);
    }
}

__global__ void choose_bucket(const int* ends, int* state, int batch, int width, int k) {
    int row = blockIdx.x * LANES + threadIdx.x;
    if (row >= batch) return;
    int take = min(k, ends ? ends[row] : width);
    int* counters = state + row * STATE;
    int total = 0, boundary = BINS;
    if (take) for (int bin = BINS - 1; bin >= 0; --bin) {
        total += counters[bin];
        if (total >= take) { boundary = bin; break; }
    }
    counters[BINS] = boundary;
    counters[BINS + 1] = total;
    counters[BINS + 2] = 0;
    counters[BINS + 3] = 0;
    counters[BINS + 4] = take ? total - counters[boundary] : 0;
}

__global__ void compact_tiles(const void* input, const int* ends, int* state, Item* pool,
                              int width, int stride) {
    int row = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    int* counters = state + row * STATE;
    if (counters[BINS + 1] > ROOM || counters[BINS + 1] == 0) return;
    int length = ends ? ends[row] : width;
    int stop = min(length, int(blockIdx.x + 1) * 4096);
    for (int base = blockIdx.x * 4096; base < stop; base += LANES) {
        int col = base + tid;
        uint32_t bits = col < length ? bits_at(input, int64_t(row) * stride + col) : 0;
        int bin = bucket(bits);
        bool selected = col < length && bin >= counters[BINS];
        unsigned active = __ballot_sync(0xffffffffu, selected);
        if (selected) {
            bool above = bin > counters[BINS];
            unsigned peers = __match_any_sync(active, int(above));
            int leader = __ffs(peers) - 1, offset = 0;
            if (lane == leader) offset = atomicAdd(counters + BINS + (above ? 2 : 3), __popc(peers));
            offset = __shfl_sync(peers, offset, leader);
            int slot = (above ? 0 : counters[BINS + 4]) + offset + __popc(peers & ((1u << lane) - 1u));
            pool[int64_t(row) * ROOM + slot] = encode(bits, col);
        }
    }
}

__device__ void network(Item* data, int span, bool increasing) {
    for (int size = 2; size <= span; size <<= 1) {
        for (int distance = size >> 1; distance >= 32; distance >>= 1) {
            for (int i = threadIdx.x; i < span; i += LANES) {
                int j = i ^ distance;
                if (i < j) {
                    Item a = data[i], b = data[j];
                    bool up = ((i & size) == 0) == increasing;
                    data[i] = up ? min(a, b) : max(a, b);
                    data[j] = up ? max(a, b) : min(a, b);
                }
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < span; i += LANES) {
            Item item = data[i];
            unsigned active = __activemask();
            for (int distance = min(size >> 1, 16); distance; distance >>= 1) {
                Item peer = __shfl_xor_sync(active, item, distance);
                bool up = ((i & size) == 0) == increasing;
                item = (up == ((i & distance) == 0)) ? min(item, peer) : max(item, peer);
            }
            data[i] = item;
        }
        __syncthreads();
    }
}

__global__ void finish(const void* input, const int* ends, const int* state, Item* pool,
                       void* values, void* indices, int width, int stride, int k,
                       bool wide_index, bool index_order, bool value_order) {
    extern __shared__ Item data[];
    __shared__ uint32_t prefix, mask;
    __shared__ int rank, ones, above, equal;
    __shared__ int local_hist[BINS * (LANES / 32)], local_count, local_cutoff, local_written;
    int row = blockIdx.x, tid = threadIdx.x;
    int length = ends ? ends[row] : width, take = min(k, length);
    bool small = width <= 4096;
    int count = small ? length : state[row * STATE + BINS + 1];
    int capacity = ROOM;
    while (capacity < max(k, small ? width : ROOM)) capacity <<= 1;
    for (int i = tid; i < capacity; i += LANES) data[i] = 0;
    if (tid == 0) { prefix = mask = 0; rank = take; above = equal = 0; }
    __syncthreads();
    int span = 1;
    if (small) {
        if (tid < BINS * (LANES / 32)) local_hist[tid] = 0;
        __syncthreads();
        for (int base = 0; base < length; base += LANES) {
            int col = base + tid;
            unsigned active = __ballot_sync(0xffffffffu, col < length);
            if (col < length) {
                int bin = bucket(bits_at(input, int64_t(row) * stride + col));
                unsigned peers = __match_any_sync(active, bin);
                if ((tid & 31) == __ffs(peers) - 1)
                    atomicAdd(local_hist + (tid / 32) * BINS + bin, __popc(peers));
            }
        }
        __syncthreads();
        if (tid == 0) {
            local_count = local_written = 0;
            local_cutoff = BINS;
            if (take) for (int bin = BINS - 1; bin >= 0; --bin) {
                for (int warp = 0; warp < LANES / 32; ++warp)
                    local_count += local_hist[warp * BINS + bin];
                if (local_count >= take) { local_cutoff = bin; break; }
            }
        }
        __syncthreads();
        count = local_count;
        for (int base = 0; base < length; base += LANES) {
            int col = base + tid, lane = tid & 31;
            uint32_t bits = col < length ? bits_at(input, int64_t(row) * stride + col) : 0;
            unsigned hits = __ballot_sync(0xffffffffu, col < length && bucket(bits) >= local_cutoff);
            int offset = 0;
            if (lane == 0 && hits) offset = atomicAdd(&local_written, __popc(hits));
            offset = __shfl_sync(0xffffffffu, offset, 0);
            if ((hits >> lane) & 1u)
                data[offset + __popc(hits & ((1u << lane) - 1u))] = encode(bits, col);
        }
        while (span < count) span <<= 1;
    } else if (count <= ROOM) {
        int higher = state[row * STATE + BINS + 4];
        int cutoff_count = count - higher;
        for (int i = tid; i < cutoff_count; i += LANES)
            data[i] = pool[int64_t(row) * ROOM + higher + i];
        while (span < cutoff_count) span <<= 1;
        __syncthreads();
        network(data, span, false);
        // All higher buckets belong in the answer. Only the cutoff bucket
        // needs selection; avoid sorting the full superset for indices-only
        // requests. The pool makes the overlapping shared-memory move safe.
        for (int i = tid; i < take - higher; i += LANES)
            pool[int64_t(row) * ROOM + higher + i] = data[i];
        __syncthreads();
        span = 1;
        while (span < take) span <<= 1;
        for (int i = tid; i < span; i += LANES)
            data[i] = i < take ? pool[int64_t(row) * ROOM + i] : 0;
    } else {
        // Exact, distribution-independent rank search if one histogram bucket
        // is too large. Each bit partitions the remaining candidates in two.
        for (int bit = 31; bit >= 0; --bit) {
            if (tid == 0) ones = 0;
            __syncthreads();
            for (int base = 0; base < length; base += LANES) {
                int col = base + tid;
                uint32_t key = col < length ? rank_key(bits_at(input, int64_t(row) * stride + col)) : 0;
                unsigned votes = __ballot_sync(0xffffffffu,
                    col < length && (key & mask) == prefix && ((key >> bit) & 1u));
                if ((tid & 31) == 0) atomicAdd(&ones, __popc(votes));
            }
            __syncthreads();
            if (tid == 0) {
                if (ones >= rank) prefix |= 1u << bit;
                else rank -= ones;
                mask |= 1u << bit;
            }
            __syncthreads();
        }
        for (int col = tid; col < length; col += LANES) {
            uint32_t bits = bits_at(input, int64_t(row) * stride + col);
            uint32_t key = rank_key(bits);
            int slot = -1;
            if (key > prefix) slot = atomicAdd(&above, 1);
            else if (key == prefix) {
                int position = atomicAdd(&equal, 1);
                if (position < rank) slot = take - rank + position;
            }
            if (slot >= 0) data[slot] = encode(bits, col);
        }
        while (span < take) span <<= 1;
    }
    __syncthreads();
    if (small || value_order) network(data, span, false);
    if (index_order) {
        span = 1;
        while (span < k) span <<= 1;
        for (int i = tid; i < span; i += LANES)
            data[i] = i < take ? 0xffffffffu - uint32_t(data[i]) : 2147483647;
        __syncthreads();
        network(data, span, true);
    }
    for (int i = tid; i < k; i += LANES) {
        int index = i < take ? (index_order ? int(data[i]) : int(0xffffffffu - uint32_t(data[i]))) : 2147483647;
        int64_t pos = int64_t(row) * k + i;
        if (wide_index) static_cast<int64_t*>(indices)[pos] = index;
        else static_cast<int32_t*>(indices)[pos] = index;
        if (values) {
            uint32_t bits = i < take ? bits_at(input, int64_t(row) * stride + index) : 0xff800000u;
            static_cast<uint32_t*>(values)[pos] = bits;
        }
    }
}

void launch_histogram(uint64_t x, uint64_t end, uint64_t state_ptr, uint64_t pool_ptr,
            uint64_t values, uint64_t indices, int batch, int width, int stride, int k,
            bool wide_index, bool index_order, bool value_order, uint64_t stream_ptr) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto input = reinterpret_cast<const void*>(x);
    auto ends = reinterpret_cast<const int*>(end);
    auto state = reinterpret_cast<int*>(state_ptr);
    auto pool = reinterpret_cast<Item*>(pool_ptr);
    dim3 grid((width + 4095) / 4096, batch);
    if (width > 4096) {
        initialize<<<(batch * STATE + LANES - 1) / LANES, LANES, 0, stream>>>(state, batch * STATE);
        count_tiles<<<grid, LANES, 0, stream>>>(input, ends, state, width, stride);
        choose_bucket<<<(batch + LANES - 1) / LANES, LANES, 0, stream>>>(ends, state, batch, width, k);
        compact_tiles<<<grid, LANES, 0, stream>>>(input, ends, state, pool, width, stride);
    }
    int capacity = ROOM;
    while (capacity < max(k, width <= 4096 ? width : ROOM)) capacity <<= 1;
    finish<<<batch, LANES, capacity * sizeof(Item), stream>>>(input, ends, state, pool, reinterpret_cast<void*>(values),
        reinterpret_cast<void*>(indices), width, stride, k, wide_index, index_order, value_order);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
"""

_CPP_SOURCE = """
#include <cstdint>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
void launch_histogram(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
            int, int, int, int, bool, bool, bool, uint64_t);

pybind11::tuple histogram_topk(torch::Tensor x, int k, bool index_order, bool value_order,
                              bool return_value, bool wide_index,
                              c10::optional<torch::Tensor> end) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "only float32 input is supported");
    c10::cuda::CUDAGuard device_guard(x.device());
    int batch = x.size(0), width = x.size(1);
    auto index_type = wide_index ? torch::kInt64 : torch::kInt32;
    // Cache storage only. Every launch clears counts and overwrites every
    // returned element using this call's input contents.
    static torch::Tensor state, pool, indices, values;
    if (!indices.defined() || indices.device() != x.device() || indices.size(0) != batch ||
        indices.size(1) != k || indices.scalar_type() != index_type) {
        state = torch::empty({batch, 21}, x.options().dtype(torch::kInt32));
        pool = torch::empty({batch, 2048}, x.options().dtype(torch::kInt64));
        indices = torch::empty({batch, k}, x.options().dtype(index_type));
        values = torch::Tensor();
    }
    if (return_value && (!values.defined() || values.scalar_type() != x.scalar_type()))
        values = torch::empty({batch, k}, x.options());
    launch_histogram(reinterpret_cast<uint64_t>(x.data_ptr()),
        end.has_value() ? reinterpret_cast<uint64_t>(end->data_ptr()) : 0,
        reinterpret_cast<uint64_t>(state.data_ptr()), reinterpret_cast<uint64_t>(pool.data_ptr()),
        return_value ? reinterpret_cast<uint64_t>(values.data_ptr()) : 0,
        reinterpret_cast<uint64_t>(indices.data_ptr()), batch, width, x.stride(0), k,
        wide_index, index_order, value_order,
        reinterpret_cast<uint64_t>(c10::cuda::getCurrentCUDAStream(x.get_device()).stream()));
    return pybind11::make_tuple(return_value ? pybind11::cast(values) : pybind11::none(), indices);
}
"""
_extension = None


def topk(x, k, *, sorted=False, sorted_index=False, return_value=True,
         indices_type=torch.int64, end=None):
    if x.dtype != torch.float32:
        raise TypeError("only float32 input is supported")
    global _extension
    if _extension is None:
        _extension = load_inline(
            name="dsbench_histogram_" + hashlib.sha256((_CUDA_SOURCE + _CPP_SOURCE).encode()).hexdigest()[:12],
            cpp_sources=_CPP_SOURCE, cuda_sources=_CUDA_SOURCE, functions=["histogram_topk"],
            extra_cflags=["-O2"], extra_cuda_cflags=["-O3"], with_cuda=True,
        )
    return _extension.histogram_topk(x, k, sorted_index, sorted, return_value, indices_type == torch.int64, end)
