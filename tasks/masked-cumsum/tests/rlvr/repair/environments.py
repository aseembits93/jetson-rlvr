"""Disjoint faulty-program and traversal splits for the three repair contracts."""

from . import difficulty

SUITE = "cuda-repair-environments-v1"
COMBINATIONS = {
    "train": ((0,), (1,), (2,), (3,), (4,), (0, 1), (1, 2), (2, 3)),
    "development": ((3, 4), (0, 4), (0, 2), (1, 3)),
    "test": ((0, 3), (1, 4), (2, 4), (0, 1, 2), (0, 2, 4), (1, 2, 3), (1, 3, 4), (0, 1, 2, 3, 4)),
}
TRAVERSALS = {
    "train": ("grid_stride",),
    "development": ("striped",),
    "test": ("reverse_grid_stride", "reverse_striped"),
}

FAULTS = {
    "masked-row-argmax": (
        ("int index = -1;", "int index = 0;"),
        ("y[r * cols + c] > 0", "y[r * cols + c] >= 0"),
        ("value > best", "value >= best"),
        ("x[r * cols + c]", "x[c]"),
        ("c < cols;", "c < cols - 1;"),
    ),
    "row-prefix-max": (
        ("float best = x[r * cols];", "float best = 0.0f;"),
        ("k <= c;", "k < c;"),
        ("x[r * cols + k]", "x[k]"),
        ("value > best", "value < best"),
        ("int c = i % cols;", "int c = cols - 1;"),
    ),
    "masked-cumsum": (
        ("k <= c;", "k < c;"),
        ("y[r * cols + k] != 0", "y[r * cols + k] >= 0"),
        ("x[r * cols + k]", "x[k]"),
        ("y[r * cols + k]", "y[k]"),
        ("float total = 0.0f;", "float total = 1.0f;"),
    ),
}


def instances(split, tasks):
    if split not in COMBINATIONS or not tasks or any(task not in FAULTS for task in tasks):
        raise ValueError("Unknown environment split or operation contract")
    return [
        dict(
            task=task,
            split=split,
            variant=v,
            suite=SUITE,
            language_version="cuda-scalar-v2",
            id=f"{split}-{task}-{v}",
            faults=list(faults),
            traversal=TRAVERSALS[split][v % len(TRAVERSALS[split])],
        )
        for task in tasks
        for v, faults in enumerate(COMBINATIONS[split])
    ]


def validate_spec(spec):
    if spec.get("suite") != SUITE:
        raise ValueError("Wrong environment suite")
    expected = instances(spec["split"], (spec["task"],))
    if type(spec["variant"]) is not int or not 0 <= spec["variant"] < len(expected):
        raise ValueError("Invalid program variant")
    if spec != expected[spec["variant"]]:
        raise ValueError("Program differs from the declared environment split")


def traversal(code, task, style):
    variable, count = ("i", "n") if task in difficulty.ELEMENTWISE else ("r", "rows")
    original = (
        f"  int {variable} = blockIdx.x * blockDim.x + threadIdx.x;\n  if ({variable} < {count}) {{"
    )
    if code.count(original) != 1:
        raise ValueError("Unexpected reference kernel thread mapping")
    linear = "blockIdx.x * blockDim.x + threadIdx.x"
    striped = "threadIdx.x * gridDim.x + blockIdx.x"
    if style == "linear":
        replacement = original
    elif style == "striped":
        replacement = original.replace(linear, striped)
    elif style == "grid_stride":
        replacement = (
            f"  for (int {variable} = {linear}; {variable} < {count}; "
            f"{variable} += blockDim.x * gridDim.x) {{"
        )
    elif style in ("reverse_grid_stride", "reverse_striped"):
        start = linear if style == "reverse_grid_stride" else striped
        replacement = (
            f"  for (int {variable} = {count} - 1 - ({start}); {variable} >= 0; "
            f"{variable} -= blockDim.x * gridDim.x) {{"
        )
    else:
        raise ValueError("Unknown traversal")
    return code.replace(original, replacement)


def body(spec, correct=False):
    validate_spec(spec)
    reference = dict(task=spec["task"], split="calibration", variant=0)
    code = difficulty.body(reference, True)
    if not correct:
        for fault in spec["faults"]:
            old, new = FAULTS[spec["task"]][fault]
            if old not in code:
                raise ValueError(f"Fault {fault} no longer matches {spec['task']}")
            code = code.replace(old, new)
    return traversal(code, spec["task"], spec["traversal"])
