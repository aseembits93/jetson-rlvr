"""Runtime-only transport adaptation; correctness, policy and reward logic stay intact."""

import shutil
from pathlib import Path


def replace(path, before, after, count=1):
    text = path.read_text()
    if text.count(before) != count:
        raise ValueError(f"Upstream transport changed in {path}; refusing an ambiguous patch")
    path.write_text(text.replace(before, after))


def stage_tests(source, destination, task):
    source, destination = Path(source), Path(destination)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__"))
    common = destination / "bench_common"
    shutil.copyfile(Path(__file__).with_name("mapped.py"), common / "jetson_mapped.py")
    replace(
        common / "isolation.py",
        'ISOLATION_VERSION = "uid-supervisor-v1"',
        'ISOLATION_VERSION = "uid-supervisor-jetson-host-mapped-v1"',
    )
    replace(
        common / "launcher.py",
        "    from importlib import import_module",
        "    # Configure mapped-host CUDA before importing any candidate or PyTorch.\n"
        '    runtime = ctypes.CDLL("libcudart.so.12")\n'
        "    if runtime.cudaSetDeviceFlags(8):\n"
        '        raise RuntimeError("cannot enable CUDA mapped-host inputs")\n'
        "    from importlib import import_module",
    )
    if task == "deepselect-topk":
        package = destination / "deepselect_bench"
        replace(
            package / "executor.py",
            "from bench_common.tensors import tensor_from_description",
            "from bench_common.jetson_mapped import tensor_from_description",
        )
        replace(package / "isolation.py", "self.device = x.device.type", 'self.device = "cuda"')
        replace(
            package / "worker.py",
            "make_input(case, args.seed + i, args.device)",
            'make_input(case, args.seed + i, "cpu")',
        )
        replace(
            package / "worker.py",
            "make_input(case, seeds[0] + i, args.device)",
            'make_input(case, seeds[0] + i, "cpu")',
        )
        replace(
            package / "worker.py",
            'private_pool = torch.cuda.MemPool() if args.device == "cuda" else None',
            "private_pool = None  # private CPU oracles are never shared",
        )
        replace(
            package / "worker.py",
            '"inputs": "fresh-private-staging-v1"',
            '"inputs": "fresh-private-cpu-host-mapped-v1"',
        )
        replace(
            package / "reward.py",
            'TIMER = "isolated-request-wall-v1"',
            'TIMER = "jetson-topk-host-mapped-request-v1"',
        )
    elif task == "opencv-contours":
        package = destination / "contour_bench"
        replace(
            package / "executor.py",
            "from bench_common.tensors import tensor_from_description",
            "from bench_common.jetson_mapped import tensor_from_description",
        )
        replace(
            package / "executor.py",
            'tensor_from_description(request["x"], descriptors)',
            'tensor_from_description(request["x"], descriptors, cuda_mapped=kind != "baseline")',
        )
        replace(
            package / "isolation.py",
            "        super().__init__(implementation, kind,",
            "        self.kind = kind\n        super().__init__(implementation, kind,",
        )
        replace(
            package / "isolation.py",
            "self.device = mask.device.type",
            'self.device = "cpu" if self.kind == "baseline" else "cuda"',
        )
        replace(
            package / "worker.py",
            """    if kind == "baseline":
        exposed = cpu
    else:
        exposed = torch.full((case.height, stride), 255, dtype=torch.uint8, device="cuda")[
            :, : case.width
        ]""",
            "    exposed = cpu  # CUDA worker maps the same shared pages; supervisor checks mutations",
        )
        replace(
            package / "reward.py",
            'TIMER = "contours-cpu-roundtrip-v1"',
            'TIMER = "jetson-contours-host-mapped-request-v1"',
        )
    else:
        raise ValueError(task)
    return destination
