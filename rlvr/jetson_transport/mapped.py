"""CUDA aliases of shared CPU input pages on coherent Jetson Orin hardware."""

import torch
import _jetson_hostmap
from .tensors import tensor_from_description as cpu_tensor_from_description


def tensor_from_description(description, descriptors, cuda_mapped=True):
    host = cpu_tensor_from_description(description, descriptors)
    if host is None or not cuda_mapped:
        return host
    if host.is_cuda:
        raise ValueError("Jetson transport requires shared CPU storage")
    storage = host.untyped_storage()
    raw = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
    mapped = _jetson_hostmap.map_input(raw)
    return torch.empty(0, dtype=host.dtype, device="cuda").set_(
        mapped.untyped_storage(), host.storage_offset(), tuple(host.shape), tuple(host.stride())
    )
