"""Base-only calibration programs for the three released repair contracts."""

from . import argmax, prefix_max, masked_cumsum

SUITE = "repair-calibration-v4"
MODULES = {task: module for module in (argmax, prefix_max, masked_cumsum) for task in module.TASKS}
TASKS = tuple(MODULES)
ELEMENTWISE = prefix_max.ELEMENTWISE + masked_cumsum.ELEMENTWISE
SEMANTICS = {task: module.SEMANTICS[task] for task, module in MODULES.items()}


def instances(tasks=TASKS, variants=(0, 1), language_version=None):
    if not tasks or any(t not in TASKS for t in tasks) or any(v not in (0, 1) for v in variants):
        raise ValueError("Unknown calibration contract or variant")
    return [
        dict(
            task=task,
            split="calibration",
            variant=v,
            suite=SUITE,
            language_version=language_version or "cuda-scalar-v2",
            id=f"calibration-{task}-{v}",
        )
        for task in tasks
        for v in variants
    ]


def body(spec, correct=False):
    return MODULES[spec["task"]].body(spec, correct)


def oracle(task, rows, cols, x, y):
    return MODULES[task].oracle(task, rows, cols, x, y)


def public_cases(task):
    return MODULES[task].public_cases(task)


def cases(task, seed):
    return MODULES[task].cases(task, seed)


PUBLIC_CHECK = """import pathlib, subprocess
subprocess.run([\"nvcc\", \"-O2\", \"-arch=sm_87\", \"submission.cu\", \"-o\", \"/app/check-kernel\"], check=True)
for case in __EXAMPLES__:
    rows, cols = case[\"rows\"], case[\"cols\"]
    data = f\"{rows} {cols}\\n\" + \" \".join(map(str, case[\"x\"] + case[\"y\"])) + \"\\n\"
    result = subprocess.run([\"/app/check-kernel\"], input=data, text=True, capture_output=True, timeout=10)
    if result.returncode: raise RuntimeError(result.stderr)
    actual = list(map(float, result.stdout.split()))
    print({\"shape\": [rows, cols], \"passed\": actual == case[\"expected\"], \"actual\": actual, \"expected\": case[\"expected\"]})
"""
