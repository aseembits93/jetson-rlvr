"""Jetson diagnostic: a different UID mutates a mapped CUDA view; parent sees it.

Run as root inside rlvr-grader:jetson with the NVIDIA runtime. No reward data.
"""

import ctypes
import os
import traceback

import torch

torch.set_num_threads(1)
backing = torch.zeros((8, 16), dtype=torch.int32).share_memory_()
view = backing[:, 3:10]
child = os.fork()
if child == 0:
    try:
        os.setgroups([])
        os.setgid(23456)
        os.setuid(23456)
        assert ctypes.CDLL("libcudart.so.12").cudaSetDeviceFlags(8) == 0
        import _jetson_hostmap

        storage = view.untyped_storage()
        raw = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
        mapped = _jetson_hostmap.map_input(raw)
        alias = torch.empty(0, device="cuda", dtype=view.dtype).set_(
            mapped.untyped_storage(), view.storage_offset(), view.shape, view.stride()
        )
        assert alias.is_cuda and tuple(alias.stride()) == (16, 1)
        alias.fill_(42)
        torch.cuda.synchronize()
        del alias, mapped
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
_, status = os.waitpid(child, 0)
assert status == 0, status
assert torch.all(view == 42), backing
assert torch.all(backing[:, :3] == 0) and torch.all(backing[:, 10:] == 0), backing
print(
    "Mapped CUDA tensor: cross-UID writes, strides, offsets, and parent mutation visibility passed."
)
