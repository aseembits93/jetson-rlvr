"""masked-row-argmax: CUDA repairs, independent Python oracle, and input families."""

import random

TASKS = ("masked-row-argmax",)
ELEMENTWISE = ()
SEMANTICS = {
    "masked-row-argmax": """For each row r, write out[r] = the COLUMN index of the
largest x[r*cols+c] among columns where y[r*cols+c] > 0. Equal maxima choose the
smallest column index. If no column is eligible, write -1. Negative x values are
valid. Example: x=[-4,-2,-2,9], y=[1,1,1,0] returns 1."""
}
FAULTS = {
    "masked-row-argmax": (
        ("int index = -1;", "int index = 0;"),
        ("y[r * cols + c] > 0", "y[r * cols + c] >= 0"),
        ("value > best", "value >= best"),
        ("x[r * cols + c]", "x[c]"),
        ("c < cols;", "c < cols - 1;"),
    )
}


def body(spec, correct=False):
    variant = spec["variant"]
    if variant not in (0, 1):
        raise ValueError("Only the two declared development variants exist")
    initial = "-1" if correct else "0"
    condition = (
        "y[r * cols + c] > 0 && (index < 0 || value > best)"
        if correct
        else "value >= best"
        if variant == 0
        else "y[r * cols + c] >= 0 && value > best"
    )
    return f"""  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < rows) {{
    int index = {initial};
    float best = 0.0f;
    for (int c = 0; c < cols; ++c) {{
      float value = x[r * cols + c];
      if ({condition}) {{ best = value; index = c; }}
    }}
    out[r] = index;
  }}
"""


def oracle(task, rows, cols, x, y):
    expected = []
    for r in range(rows):
        values, queries = (x[r * cols : (r + 1) * cols], y[r * cols : (r + 1) * cols])
        eligible = [j for j in range(cols) if queries[j] > 0]
        expected.append(min(eligible, key=lambda j: (-values[j], j)) if eligible else -1)
    return expected


def public_cases(task):
    raw = [(1, 4, [3, 1, 3, 2], [1, 0, 1, -1]), (2, 3, [-2, -2, -4, 1, 1, 1], [1, 1, 1, 0, 0, 0])]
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
                    x = [0] * len(x)
                elif i == 4:
                    for r in range(rows):
                        x[r * cols : (r + 1) * cols] = [7, 7, 4, 4, 7, -2, -2, -2, 7]
                    y = [1] * len(x)
                elif i == 5:
                    y = [0] * len(x)
                    for r in range(rows):
                        y[r * cols + cols - 1] = 1
                elif i == 6:
                    y = [c % 3 - 1 for r in range(rows) for c in range(cols)]
                    x = [c // 3 - 4 for r in range(rows) for c in range(cols)]
                else:
                    for r in range(rows):
                        x[r * cols + cols - 1] = 30
                        x[r * cols] = x[r * cols + cols - 2] = 20
                    y = [1] * len(x)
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
