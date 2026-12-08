"""masked-cumsum: CUDA repairs, independent Python oracle, and input families."""

from itertools import accumulate
import random

TASKS = ("masked-cumsum",)
ELEMENTWISE = ("masked-cumsum",)
SEMANTICS = {
    "masked-cumsum": """For every position (r,c), sum x[r*cols+k] over
columns 0 through c INCLUSIVE whose matching y[r*cols+k] is 1. Every y entry
is exactly 0 or 1. Each row has its own prefix, and a masked-out position still
receives the accumulated sum. Example: x=[2,-3,5,4], y=[1,0,1,0] gives
[2,2,7,7]. Write all rows*cols outputs."""
}
FAULTS = {
    "masked-cumsum": (
        ("k <= c;", "k < c;"),
        ("y[r * cols + k] != 0", "y[r * cols + k] >= 0"),
        ("x[r * cols + k]", "x[k]"),
        ("y[r * cols + k]", "y[k]"),
        ("float total = 0.0f;", "float total = 1.0f;"),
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
    operation = """    float total = 0.0f;
    for (int k = 0; k <= c; ++k) {
      if (y[r * cols + k] != 0) total += x[r * cols + k];
    }
    out[i] = total;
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
    """Independent Python specifications, also cross-checked with torch on CPU."""
    expected = []
    for r in range(rows):
        values, targets = (x[r * cols : (r + 1) * cols], y[r * cols : (r + 1) * cols])
        expected.extend(accumulate((v if mask else 0 for v, mask in zip(values, targets))))
    return expected


def public_cases(task):
    raw = [
        (1, 5, [-2, 0, 0.5, 4, -1], [1, 0, 1, 0, 1]),
        (2, 3, [-5, -2, -7, 1, 4, 2], [0, 1, 0, 1, 0, 1]),
        (1, 1, [0], [0]),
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
            x = [rng.randint(-36, 36) / 4 for _ in range(rows * cols)]
            y = [rng.randint(0, 1) for _ in x]
            if family == "values":
                if i == 0:
                    x = [0] * len(x)
                    y = [0] * len(x)
                elif i == 1:
                    x = [-rng.randint(1, 36) / 4 for _ in x]
                    y = [1] * len(x)
                elif i == 2:
                    x = [-3] * len(x)
                    y = [0] * len(x)
                elif i == 3:
                    x = [(c % 5 - 2) / 2 for r in range(rows) for c in range(cols)]
                    y = [int(c % 2 == 0) for r in range(rows) for c in range(cols)]
                elif i == 4:
                    x = [r - 2 + c / 4 for r in range(rows) for c in range(cols)]
                    y = [1] * len(x)
                elif i == 5:
                    x = [
                        float(r + 1) if c == cols - 1 else 0
                        for r in range(rows)
                        for c in range(cols)
                    ]
                    y = [int(c == cols - 1) for r in range(rows) for c in range(cols)]
                elif i == 6:
                    x = [float(r + 1) if c == 0 else -1 for r in range(rows) for c in range(cols)]
                    y = [int(c == 0) for r in range(rows) for c in range(cols)]
                else:
                    x = [(-1) ** c * (c % 4 + 1) / 4 for r in range(rows) for c in range(cols)]
                    y = [0] * len(x)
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
