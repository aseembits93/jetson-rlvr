"""Matched-distribution masked-argmax repair programs for a learning diagnostic.

Eight structural contexts occur equally in every split. Fault combinations are
disjoint within each context. This measures one-contract repair, not arbitrary
CUDA programming. The old experiment's test set is not a new final holdout.
"""

from itertools import combinations, product
import random

SUITE = "cuda-learning-v1"


def instances(split):
    if split not in ("train", "development", "test"):
        raise ValueError("Unknown learning split")
    result = []
    for context, (guard, columns, rows) in enumerate(
        product(("nested", "continue"), ("forward", "reverse"), ("forward", "reverse"))
    ):
        faults = list(combinations(range(5), 2))
        random.Random(20261209 + context * 1009).shuffle(faults)
        selected = {"train": faults[:1], "development": faults[1:2], "test": faults[2:4]}[split]
        for chosen in selected:
            index = len(result)
            result.append(
                dict(
                    suite=SUITE,
                    task="masked-row-argmax",
                    split=split,
                    variant=index,
                    id=f"learning-{split}-masked-row-argmax-{index}",
                    language_version="cuda-scalar-v2",
                    guard=guard,
                    column_order=columns,
                    row_order=rows,
                    faults=list(chosen),
                )
            )
    return result


def validate_spec(spec):
    expected = instances(spec["split"])
    v = spec["variant"]
    if type(v) is not int or not 0 <= v < len(expected) or spec != expected[v]:
        raise ValueError("Learning program differs from its frozen split")


def body(spec, correct=False):
    validate_spec(spec)
    return render(spec, correct)


def render(spec, correct=False):
    """Shared renderer; callers must validate their own frozen instance spec."""
    faults = [] if correct else spec["faults"]
    linear = "blockIdx.x * blockDim.x + threadIdx.x"
    row_loop = (
        f"int r = {linear}; r < rows; r += blockDim.x * gridDim.x"
        if spec["row_order"] == "forward"
        else f"int r = rows - 1 - ({linear}); r >= 0; r -= blockDim.x * gridDim.x"
    )
    limit = "cols - 1" if 4 in faults else "cols"
    col_loop = (
        f"int c = 0; c < {limit}; ++c"
        if spec["column_order"] == "forward"
        else f"int c = {limit} - 1; c >= 0; --c"
    )
    index = 0 if 0 in faults else -1
    tie = ">" if 2 in faults else "<"
    address = "c" if 3 in faults else "r * cols + c"
    update = (
        f"float value = x[{address}];\n"
        f"      if (index < 0 || value > best || (value == best && c {tie} index)) {{\n"
        "        index = c; best = value;\n      }"
    )
    if spec["guard"] == "nested":
        condition = ">=" if 1 in faults else ">"
        inner = f"if (y[r * cols + c] {condition} 0) {{\n      {update}\n    }}"
    else:
        condition = "<" if 1 in faults else "<="
        inner = f"if (y[r * cols + c] {condition} 0) continue;\n    {update}"
    return (
        f"  for ({row_loop}) {{\n    int index = {index};\n    float best = -FLT_MAX;\n"
        f"    for ({col_loop}) {{\n      {inner}\n    }}\n    out[r] = index;\n  }}\n"
    )
