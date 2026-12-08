"""GPU trace parsing and hardware diagnostics shared by the benchmark suites."""
import ctypes
import hashlib
import math
import sqlite3
from pathlib import Path


def memory_spec():
    """CUDA driver attributes, using the selected logical CUDA device."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        if driver.cuInit(0):
            raise RuntimeError("cuInit failed")
        device = ctypes.c_int()
        if driver.cuDeviceGet(ctypes.byref(device), 0):
            raise RuntimeError("cuDeviceGet failed")
        attrs = {}
        for name, code in (("memory_clock_khz", 36), ("bus_width_bits", 37), ("l2_bytes", 38)):
            value = ctypes.c_int()
            if driver.cuDeviceGetAttribute(ctypes.byref(value), code, device):
                raise RuntimeError(f"missing CUDA attribute {code}")
            attrs[name] = value.value
        attrs["peak_dram_gbps"] = 2 * attrs["memory_clock_khz"] * 1000 * attrs["bus_width_bits"] / 8 / 1e9
        return {**attrs, "source": "CUDA driver memory clock, bus width and L2 attributes"}
    except (OSError, RuntimeError) as exc:
        return {"source": "unavailable", "error": str(exc)}


def bandwidth_check(input_bytes, gpu_span_us, spec):
    """Conditional dense-read bound. Warm resident input is allowed up to L2 size.

    Do not charge output writes (may stay cached), padded columns, intermediates,
    or tensor-core FLOPs. Compression/other caches remain review caveats. A flag
    means investigate, not proof of cheating or an automatic correctness failure.
    """
    peak, cache = spec.get("peak_dram_gbps"), spec.get("l2_bytes")
    result = {"input_bytes": input_bytes, "cache_regime": "fresh input; potentially warm L2",
              "assumptions": "full logical input read; up to L2 bytes resident; uncompressed DRAM; output writes excluded"}
    if (not isinstance(peak, (int, float)) or not math.isfinite(peak) or peak <= 0
            or not isinstance(cache, int) or cache < 0):
        return {**result, "status": "unknown-hardware"}
    if not math.isfinite(gpu_span_us) or gpu_span_us <= 0 or input_bytes < 0:
        raise ValueError("invalid hardware-bound input")
    dram_bytes = max(0, input_bytes - cache)
    lower = dram_bytes / (peak * 1000)
    # Deliberately large slack: specifications, compression and cache assumptions
    # cannot establish a universal hard bound for arbitrary generated kernels.
    return {**result, "minimum_dram_bytes": dram_bytes, "conditional_lower_bound_us": lower,
            "status": "cache-resident" if not dram_bytes else
                      "review-required" if gpu_span_us < lower * .5 else "plausible",
            "flag_below_fraction": .5}


def union_ns(intervals):
    total, right = 0, -1
    for start, end in sorted(intervals):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def parse_trace(path, expected_labels):
    """Use GPU activity on every stream in each drained NVTX interval.

    CUDA activity is measured on the GPU clock mapped by Nsight. The enclosing
    CPU interval is not reported as kernel time. Missing/duplicate ranges or GPU
    work crossing a boundary fail closed; no CPU/event-time fallback.
    """
    with sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_KERNEL", "StringIds"} <= tables:
            raise ValueError("trace is missing NVTX or CUDA kernels")
        strings = dict(db.execute("SELECT id,value FROM StringIds"))
        ranges = {}
        for start, end, tid, text, text_id in db.execute("SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS"):
            label = text or strings.get(text_id)
            if label in expected_labels:
                if label in ranges or end is None or end <= start:
                    raise ValueError("duplicate or incomplete profile range")
                ranges[label] = (start, end, tid & ~0xffffff)
        if set(ranges) != set(expected_labels):
            raise ValueError("trace does not contain every requested sample")
        activities = []
        for start, end, pid, stream, name in db.execute(
                "SELECT start,end,globalPid,streamId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL"):
            activities.append((start, end, pid, stream, strings.get(name, str(name)), "kernel"))
        for table, kind in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
            if table in tables:
                activities.extend((*r, kind, kind) for r in db.execute(f"SELECT start,end,globalPid,streamId FROM {table}"))
        samples = {}
        for label, (start, end, pid) in ranges.items():
            work = [a for a in activities if a[2] == pid and a[0] < end and a[1] > start]
            kernels = [a for a in work if a[5] == "kernel"]
            if not kernels or any(a[0] < start or a[1] > end for a in work):
                raise ValueError(f"missing or undrained GPU work: {label}")
            samples[label] = {
                "gpu_span_us": (max(a[1] for a in work) - min(a[0] for a in work)) / 1000,
                "gpu_active_us": union_ns((a[0], a[1]) for a in work) / 1000,
                "kernel_active_us": union_ns((a[0], a[1]) for a in kernels) / 1000,
                "kernel_count": len(kernels), "streams": sorted({a[3] for a in work}),
                "kernel_names": sorted({a[4] for a in kernels}),
                "memcpy_count": sum(a[5] == "memcpy" for a in work),
            }
        return samples


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
