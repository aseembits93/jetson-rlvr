#include <torch/extension.h>
#include <cuda_runtime_api.h>
#include <unistd.h>
#include <cstdint>

// Only the explicitly shared input storage is mapped into the isolated worker.
// The supervisor retains an authoritative CPU view of the very same pages.
torch::Tensor map_input(torch::Tensor host) {
    TORCH_CHECK(!host.is_cuda() && host.scalar_type() == torch::kUInt8 && host.is_contiguous());
    auto* pointer = host.data_ptr();
    auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    TORCH_CHECK(reinterpret_cast<uintptr_t>(pointer) % page == 0, "shared storage is not page-aligned");
    auto size = ((static_cast<size_t>(host.numel()) + page - 1) / page) * page;
    auto status = cudaHostRegister(pointer, size, cudaHostRegisterMapped);
    TORCH_CHECK(status == cudaSuccess, "cudaHostRegister: ", cudaGetErrorString(status));
    void* device = nullptr;
    status = cudaHostGetDevicePointer(&device, pointer, 0);
    if (status != cudaSuccess) {
        cudaHostUnregister(pointer);
        TORCH_CHECK(false, "cudaHostGetDevicePointer: ", cudaGetErrorString(status));
    }
    return torch::from_blob(device, {host.numel()},
        [host, pointer](void*) mutable { cudaHostUnregister(pointer); },
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, 0));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("map_input", &map_input); }
