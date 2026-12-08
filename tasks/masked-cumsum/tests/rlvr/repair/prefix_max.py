"""row-prefix-max: CUDA repairs, independent Python oracle, and input families."""

from itertools import accumulate
import random

TASKS = ("row-prefix-max",)
ELEMENTWISE = ("row-prefix-max",)
SEMANTICS = {
    "row-prefix-max": """For each position (r,c), write the largest x value among
columns 0 through c INCLUSIVE in the same row. Negative values are valid, and
each row starts a new prefix. The array y is unused. Example: [-4,-7,-2,-2,3]
produces [-4,-4,-2,-2,3]."""
}
FAULTS = {
    "row-prefix-max": (
        ("float best = x[r * cols];", "float best = 0.0f;"),
        ("k <= c;", "k < c;"),
        ("x[r * cols + k]", "x[k]"),
        ("value > best", "value < best"),
        ("int c = i % cols;", "int c = cols - 1;"),
    )
}


def body(spec, correct=False):
    task = spec["task"]
    if spec["variant"] not in (0, 1):
        raise ValueError("Only two declared calibration variants exist")
    head = """  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int r = i / cols;
    int c = i % cols;
"""
    operation = """    float best = x[r * cols];
    for (int k = 0; k <= c; ++k) {
      float value = x[r * cols + k];
      if (value > best) best = value;
    }
    out[i] = best;
"""
    code = head + operation + "  }\n"
    if not correct:
        for fault in (0, 1) if spec["variant"] == 0 else (2, 3):
            old, new = FAULTS[task][fault]
            if old not in code:
                raise ValueError("Calibration fault no longer matches the reference")
            code = code.replace(old, new)
    return code


def oracle(task, rows, cols, x, y):
    expected = []
    for r in range(rows):
        values = x[r * cols : (r + 1) * cols]
        expected.extend(accumulate(values, max))
    return expected


def public_cases(task):
    raw = [
        (1, 5, [3, -4, 3, 2, -4], [-1, 0, 2, 8, 1]),
        (2, 3, [-2, -2, -4, 1, 3, 1], [1, 1, 1, 0, -1, 2]),
    ]
    return [dict(rows=r, cols=c, x=x, y=y, expected=oracle(task, r, c, x, y)) for r, c, x, y in raw]


def cases(task, seed):
    rng = random.Random(seed)
    result = []
    for family in ("small", "irregular", "values"):
        for i in range(8):
            if family == "small":
                rows, cols = (1 + i % 3, (1, 2, 3, 4, 5, 7, 8, 9)[i])
            elif family == "irregular":
                rows = (1, 2, 7, 17, 65, 129, 257, 513)[i]
                cols = (31, 33, 65, 127, 129, 17, 3, 2)[i]
            else:
                rows, cols = (1 + i % 4, (1, 2, 3, 7, 9, 17, 33, 65)[i])
            x = [rng.randint(-9, 9) for _ in range(rows * cols)]
            y = [rng.choice((-1, 0, 1, 2)) for _ in x]
            if family == "values":
                if i == 0:
                    y = [0] * len(x)
                elif i == 1:
                    x = [-rng.randint(1, 9) for _ in x]
                    y = [1] * len(x)
                elif i == 2:
                    x = [-3] * len(x)
                    y = [1] * len(x)
                elif i == 3:
                    y = [-1] * len(x)
                elif i == 4:
                    x = [c - 4 for r in range(rows) for c in range(cols)]
                    y = [1] * len(x)
                elif i == 5:
                    x = [cols - c + r for r in range(rows) for c in range(cols)]
                    y = [int(c == cols - 1) for r in range(rows) for c in range(cols)]
                elif i == 6:
                    x = [c % 4 - 2 + r for r in range(rows) for c in range(cols)]
                    y = [c % 3 - 1 for r in range(rows) for c in range(cols)]
                else:
                    y = [int(c == 0) for r in range(rows) for c in range(cols)]
                    for r in range(rows):
                        x[r * cols + cols - 1] = 30
            result.append(
                dict(
                    id=f"{family}-{i}",
                    family=family,
                    rows=rows,
                    cols=cols,
                    input=f"{rows} {cols}\n" + " ".join(map(str, x + y)) + "\n",
                    expected=oracle(task, rows, cols, x, y),
                )
            )
    return result
