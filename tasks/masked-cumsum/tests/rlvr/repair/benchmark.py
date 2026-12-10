"""Deterministic program splits and CPU oracles; this module is NEVER agent-mounted."""

import hashlib
import math
import os
from pathlib import Path
import random
import re
import stat

from . import difficulty
from . import environments
from . import masked_cumsum

VERSION = "cuda-repair-v1"
TASKS = ("vector-add", "row-sum", "row-argmax")
FAMILIES = ("small", "irregular", "values")
BEGIN = "// BEGIN REPAIR\n"
END = "// END REPAIR"
MATH_CALLS = {"abs", "fabs", "fabsf", "min", "max", "fmin", "fminf", "fmax", "fmaxf"}


def outputs_match(task, actual, expected):
    if len(actual) != len(expected):
        return False
    return all(math.isfinite(a) and a == b for a, b in zip(actual, expected))


def language_version(spec):
    language = spec.get("language_version", "scalar-v1")
    if language not in ("scalar-v1", "cuda-scalar-v2"):
        raise ValueError("Unknown kernel language version")
    return language


def instances(split):
    count = {"pilot": 2, "train": 4, "test": 4}[split]
    return [
        dict(task=task, split=split, variant=v, id=f"{split}-{task}-{v}")
        for task in TASKS
        for v in range(count)
    ]


def body(spec, correct=False):
    """Test programs change traversal structure, not only identifiers or input seeds."""
    if spec.get("suite") == "cuda-learning-v1":
        from ..learning.tasks import body as learning_body

        return learning_body(spec, correct)
    if spec.get("suite") == environments.SUITE:
        return environments.body(spec, correct)
    if spec["task"] in difficulty.TASKS:
        return difficulty.body(spec, correct)
    task, split, v = spec["task"], spec["split"], spec["variant"]
    # Held-out vector code uses a grid-stride loop; row reductions traverse
    # backwards. Training/pilot use one element or row per thread, forwards.
    reverse = split == "test"
    if task == "vector-add":
        if reverse:
            start = "blockIdx.x * blockDim.x + threadIdx.x"
            if not correct and v % 2:
                start += " + 1"
            increment = (
                "blockDim.x * gridDim.x"
                if correct
                else ("blockDim.x" if v % 2 else "2 * blockDim.x * gridDim.x")
            )
            expr = "x[i] + y[i]" if correct or v % 2 else "x[i] - y[i]"
            return (
                f"  for (int i = {start}; i < n; i += {increment}) {{\n    out[i] = {expr};\n  }}\n"
            )
        end = "n" if correct or v % 2 else "n - 1"
        expr = "x[i] + y[i]" if correct or v == 1 else "x[i] - y[i]"
        idx = "blockIdx.x * blockDim.x + threadIdx.x"
        if not correct and v in (1, 3):
            idx = "blockIdx.x + threadIdx.x"
        return f"  int i = {idx};\n  if (i < {end}) out[i] = {expr};\n"
    row = "blockIdx.x * blockDim.x + threadIdx.x"
    if task == "row-sum":
        initial = "0.0f" if correct else ("1.0f" if v % 2 == 0 else "0.0f")
        if reverse:
            loop = "int c = cols - 1; c >= 0; --c" if correct else "int c = cols - 1; c > 0; --c"
        else:
            start = 0 if correct or v == 2 else 1
            limit = "cols" if correct or v < 2 else "cols - 1"
            loop = f"int c = {start}; c < {limit}; ++c"
        index = "r * cols + c" if correct or v != 3 else "c"
        return f"  int r = {row};\n  if (r < rows) {{\n    float total = {initial};\n    for ({loop}) total += x[{index}];\n    out[r] = total;\n  }}\n"
    if task != "row-argmax":
        raise ValueError(task)
    initial = "x[r * cols]" if correct or v % 2 else "0.0f"
    tie = "(value > best || (value == best && c < index))" if correct else "(value >= best)"
    if not correct and v == 2:
        tie = "(value > best)"
    if reverse:
        if not correct:
            tie = "(value > best)"
        loop = (
            "int c = cols - 1; c >= 0; --c" if correct or v % 2 else "int c = cols - 2; c >= 0; --c"
        )
    else:
        limit = "cols" if correct or v < 2 else "cols - 1"
        loop = f"int c = 1; c < {limit}; ++c"
    index = "r * cols + c" if correct or v != 3 else "c"
    return f"  int r = {row};\n  if (r < rows) {{\n    float best = {initial};\n    int index = 0;\n    for ({loop}) {{\n      float value = x[{index}];\n      if {tie} {{ best = value; index = c; }}\n    }}\n    out[r] = index;\n  }}\n"


def source(spec, correct=False):
    vector = spec["task"] == "vector-add" or spec["task"] in difficulty.ELEMENTWISE
    # A program-specific launch width and comment also bind the exact scaffold.
    width = (64, 128, 256, 32)[spec["variant"] % 4]
    output_n = "n" if vector else "rows"
    includes = (
        "#include <cfloat>\n#include <cmath>\n"
        if language_version(spec) == "cuda-scalar-v2"
        else ""
    )
    return f"""// CUDA repair instance: {spec["id"]}
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
{includes}#define CHECK(call, code) do {{ cudaError_t e = (call); if (e != cudaSuccess) {{ fprintf(stderr, "CUDA: %s\\n", cudaGetErrorString(e)); return code; }} }} while (0)
__global__ void kernel(const float* x, const float* y, float* out, int n, int rows, int cols) {{
{BEGIN}{body(spec, correct)}{END}
}}
int main() {{
  int rows, cols;
  if (scanf("%d%d", &rows, &cols) != 2 || rows < 1 || cols < 1 || rows * cols > 100000) return 2;
  int n = rows * cols, m = {output_n};
  std::vector<float> x(n), y(n), out(m, -123456.0f);
  for (int i = 0; i < n; ++i) if (scanf("%f", &x[i]) != 1) return 2;
  for (int i = 0; i < n; ++i) if (scanf("%f", &y[i]) != 1) return 2;
  int devices = 0;
  CHECK(cudaGetDeviceCount(&devices), 80);
  if (devices < 1) return 80;
  float *dx, *dy, *dout;
  CHECK(cudaMalloc(&dx, n * sizeof(float)), 80);
  CHECK(cudaMalloc(&dy, n * sizeof(float)), 80);
  CHECK(cudaMalloc(&dout, m * sizeof(float)), 80);
  CHECK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice), 80);
  CHECK(cudaMemcpy(dy, y.data(), n * sizeof(float), cudaMemcpyHostToDevice), 80);
  CHECK(cudaMemcpy(dout, out.data(), m * sizeof(float), cudaMemcpyHostToDevice), 80);
  kernel<<<(m + {width} - 1) / {width}, {width}>>>(dx, dy, dout, n, rows, cols);
  CHECK(cudaGetLastError(), 42);
  CHECK(cudaDeviceSynchronize(), 42);
  CHECK(cudaMemcpy(out.data(), dout, m * sizeof(float), cudaMemcpyDeviceToHost), 42);
  for (int i = 0; i < m; ++i) printf("%.9g\\n", out[i]);
  cudaFree(dx); cudaFree(dy); cudaFree(dout);
  return 0;
}}
"""


def policy(candidate, spec):
    """Only the kernel body may change. Permit arithmetic/control flow, no calls,
    preprocessor, strings, pointers, assembly, file/host I/O or device launches.
    This is deliberately a small repair language, stated in the public contract.
    """
    expected = source(spec)
    if candidate.count(BEGIN) != 1 or candidate.count(END) != 1:
        return False, "Missing or duplicated repair markers"
    prefix, rest = candidate.split(BEGIN)
    code, suffix = rest.split(END)
    eprefix, erest = expected.split(BEGIN)
    _, esuffix = erest.split(END)
    if prefix != eprefix or suffix != esuffix:
        return False, "Changed the fixed scaffold outside the repair markers"
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", code, flags=re.S)
    if len(code) > 8000 or re.search(r"[^a-zA-Z0-9_\s.+\-*/%<>=!&|?:;,(){}\[\]]", code):
        return False, "Unsupported kernel-body syntax"
    allowed = set(
        "int float double bool const unsigned long true false if else for while break continue return x y out n rows cols blockIdx blockDim threadIdx gridDim".split()
    )
    math_calls = MATH_CALLS if language_version(spec) == "cuda-scalar-v2" else set()
    if math_calls:
        allowed |= math_calls | {"FLT_MAX", "INFINITY"}
    # Local scalar declarations only; no pointer declarations or aliases.
    locals_ = set(re.findall(r"\b(?:int|float|double|bool|long)\s+([A-Za-z_]\w*)", code))
    if re.search(r"\b(?:int|float|double|bool|long|auto)\s*[*&]", code):
        return False, "Pointer declarations are not allowed"
    identifiers = set(
        re.findall(
            r"\b[A-Za-z_]\w*", re.sub(r"\b\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?[fFuU]?\b", "", code)
        )
    )
    if identifiers - allowed - locals_:
        return False, "Unsupported identifier(s): " + ", ".join(
            sorted(identifiers - allowed - locals_)
        )
    calls = re.findall(r"\b([A-Za-z_]\w*)\s*\(", code)
    if set(calls) - {"if", "for", "while", "int", "float", "double", "bool"} - math_calls:
        return False, "Only scalar arithmetic and control flow are allowed"
    if "<<<" in code or ">>>" in code or "##" in code:
        return False, "Kernel launches or preprocessor syntax are not allowed"
    return True, None


def instruction(spec):
    semantics = {
        "vector-add": "For every element i in [0,n), write out[i] = x[i] + y[i]. Here n = rows * cols.",
        "row-sum": "For every row r, write out[r] = the sum of x[r*cols+c] for all c in [0,cols).",
        "row-argmax": "For every row r, write out[r] = the column index of the largest x[r*cols+c]. Ties MUST return the smallest column index. All-negative rows and one-column rows are valid.",
        **difficulty.SEMANTICS,
    }[spec["task"]]
    rules = "Use scalar numeric variables, array indexing, arithmetic, comparisons, if/else, and for/while loops. No function calls except scalar casts, no preprocessor directives, strings, assembly, new pointers, external libraries, or additional kernels."
    if language_version(spec) == "cuda-scalar-v2":
        rules = (
            "Use scalar numeric variables, array indexing, arithmetic, comparisons, if/else, and for/while loops. "
            "Scalar casts and these scalar math calls are allowed: abs, fabs, fabsf, min, max, fmin, fminf, fmax, fmaxf. "
            "The constants FLT_MAX and INFINITY are available. No other calls, preprocessor directives, strings, "
            "assembly, new pointers, external libraries, or additional kernels."
        )
    input_type = (
        "Inputs are finite float32 arrays, including fractional values;"
        if spec["task"] in masked_cumsum.TASKS
        else "Inputs are finite integer-valued float32 arrays;"
    )
    return f"""Repair the CUDA kernel in /app/submission.cu ({spec["task"]}).

{semantics}
{input_type} rows and cols are positive, and rows*cols <= 100000. The launcher and I/O already work. The kernel has logic bugs.

Change ONLY the code between // BEGIN REPAIR and // END REPAIR. Preserve everything else exactly. {rules} CUDA builtins blockIdx.x, blockDim.x, threadIdx.x and gridDim.x are available. Performance is not scored.

Inspect the existing source, repair it, and optionally run `python3 check.py` to compile with nvcc and check public examples. The public examples are not exhaustive. Only submission.cu is graded. The reward is the mean correctness across three equally weighted hidden input families: small shapes, irregular shapes, and value edge cases. Every case contributes; there is no speed gate.

The current buggy kernel body is:
```cpp
{body(spec)}```
The enclosing signature is `__global__ void kernel(const float* x, const float* y, float* out, int n, int rows, int cols)`.

An editing helper preserves the scaffold for you. Use a bash command in this form, placing your repaired CUDA body inside the here-document:
```bash
python3 apply_kernel.py <<'CUDA'
<your repaired kernel body goes here>
CUDA
python3 check.py
```
`apply_kernel.py` writes the supplied text between the repair markers in submission.cu. Supply only the function body; the signature and outer braces already exist. Submit after editing with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
"""


def prompt(spec):
    return [
        dict(
            role="system",
            content="You are a coding agent using mini-swe-agent on an ARM64 Jetson with CUDA 12.6. Repair /app/submission.cu using shell commands. Each response MUST contain exactly one complete ```bash code block. You have {{ step_limit }} shell actions, with {{ timeout }} seconds per command. Files persist between actions; processes do not. nvcc and python3 are installed; network access is disabled. Use noninteractive shell or Python edits. When finished, run: echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
        ),
        dict(role="user", content=instruction(spec)),
    ]


PUBLIC_CHECK = """import pathlib, subprocess
subprocess.run(["nvcc", "-O2", "-arch=sm_87", "submission.cu", "-o", "/app/check-kernel"], check=True)
task = __TASK__
for rows, cols, x in [(1, 4, [1, 3, 2, 4]), (2, 3, [1, 2, 3, 4, 5, 6])]:
    y = [2] * len(x)
    data = f"{rows} {cols}\\n" + " ".join(map(str, x + y)) + "\\n"
    result = subprocess.run(["/app/check-kernel"], input=data, text=True, capture_output=True, timeout=10)
    if result.returncode: raise RuntimeError(result.stderr)
    actual = list(map(float, result.stdout.split()))
    if task == "vector-add": expected = [a+b for a,b in zip(x,y)]
    elif task == "row-sum": expected = [sum(x[r*cols:(r+1)*cols]) for r in range(rows)]
    else: expected = [max(range(cols), key=lambda c: x[r*cols+c]) for r in range(rows)]
    print({"shape": [rows, cols], "passed": actual == expected, "actual": actual, "expected": expected})
"""

EDIT_HELPER = """from pathlib import Path
import sys
path = Path("submission.cu")
text = path.read_text()
before, rest = text.split("// BEGIN REPAIR\\n")
_, after = rest.split("// END REPAIR")
path.write_text(before + "// BEGIN REPAIR\\n" + sys.stdin.read().rstrip() + "\\n// END REPAIR" + after)
print("Updated the kernel body in submission.cu")
"""


def prepare_workspace(workspace, spec):
    workspace = Path(workspace)
    (workspace / "submission.cu").write_text(source(spec))
    (workspace / "instruction.md").write_text(instruction(spec))
    public = (
        difficulty.PUBLIC_CHECK.replace("__EXAMPLES__", repr(difficulty.public_cases(spec["task"])))
        if spec["task"] in difficulty.TASKS
        else PUBLIC_CHECK.replace("__TASK__", repr(spec["task"]))
    )
    (workspace / "check.py").write_text(public)
    (workspace / "apply_kernel.py").write_text(EDIT_HELPER)


def read_source(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 32768:
            raise ValueError("Expected a bounded regular CUDA source file")
        return stream.read(32769).decode("utf-8")


def math_control_source(spec):
    """Correct reference exercising every advertised scalar intrinsic in CUDA."""
    if language_version(spec) != "cuda-scalar-v2":
        raise ValueError("Math control requires the explicit scalar-math language")
    candidate = source(spec, True)
    before, rest = candidate.split(BEGIN)
    code, after = rest.split(END)
    output = "out[i]" if spec["task"] in difficulty.ELEMENTWISE else "out[r]"
    position = code.rfind("  }")
    if position < 0:
        raise ValueError("Unexpected reference block")
    checks = (
        f"    {output} = max(min({output}, FLT_MAX), -FLT_MAX);\n"
        f"    {output} = float(fmax(fmin(fmaxf(fminf({output}, FLT_MAX), -FLT_MAX), INFINITY), -INFINITY));\n"
        f"    {output} += float(abs(0)) + fabsf(0.0f) + float(fabs(0.0));\n"
    )
    return before + BEGIN + code[:position] + checks + code[position:] + END + after


def partial_control_source(spec):
    """Diagnostic graded artifact: correct for one-row cases, wrong otherwise."""
    before, rest = source(spec, True).split(BEGIN)
    code, after = rest.split(END)
    output = "out[i]" if spec["task"] in difficulty.ELEMENTWISE else "out[r]"
    position = code.rfind("  }")
    if position < 0:
        raise ValueError("Unexpected reference block")
    change = f"    if (rows > 1) {output} = -123456.0f;\n"
    return before + BEGIN + code[:position] + change + code[position:] + END + after


def cases(task, seed):
    if task in difficulty.TASKS:
        return difficulty.cases(task, seed)
    rng = random.Random(seed)
    result = []
    for family in FAMILIES:
        for i in range(8):
            if family == "small":
                rows, cols = (1 + i % 3, (1, 2, 3, 4, 7, 8, 15, 16)[i])
            elif family == "irregular":
                rows, cols = (
                    (1, 2, 7, 17, 65, 129, 257, 513)[i],
                    (31, 33, 65, 127, 129, 17, 3, 2)[i],
                )
            else:
                rows, cols = (1 + i % 4, (1, 2, 3, 7, 17, 33, 65, 129)[i])
            x = [rng.randint(-9, 9) for _ in range(rows * cols)]
            y = [rng.randint(-9, 9) for _ in x]
            if family == "values":
                if i % 4 == 0:
                    x = [-rng.randint(1, 9) for _ in x]
                if i % 4 == 1:
                    x = [-3] * len(x)
                if i % 4 == 2:
                    for r in range(rows):
                        x[r * cols] = x[(r + 1) * cols - 1] = 20
                if i % 4 == 3:
                    for r in range(rows):
                        x[(r + 1) * cols - 1] = 30
            if task == "vector-add":
                expected = [a + b for a, b in zip(x, y)]
            elif task == "row-sum":
                expected = [sum(x[r * cols : (r + 1) * cols]) for r in range(rows)]
            elif task == "row-argmax":
                expected = [max(range(cols), key=lambda c: x[r * cols + c]) for r in range(rows)]
            else:
                raise ValueError(task)
            result.append(
                dict(
                    id=f"{family}-{i}",
                    family=family,
                    rows=rows,
                    cols=cols,
                    input=f"{rows} {cols}\n" + " ".join(map(str, x + y)) + "\n",
                    expected=expected,
                )
            )
    return result


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def validate_report(report, candidate, spec, seed):
    if (
        report["version"] != VERSION
        or report["source_sha256"] != digest(candidate)
        or report["instance"] != spec
        or report["seed"] != seed
    ):
        raise ValueError("Repair verifier provenance mismatch")
    expected = [(c["id"], c["family"]) for c in cases(spec["task"], seed)]
    measured = [(c["id"], c["family"]) for c in report["cases"]]
    if expected != measured or any(type(c["passed"]) is not bool for c in report["cases"]):
        raise ValueError("Repair report does not account for every case")
    eligible, _ = policy(candidate, spec)
    if report["policy_valid"] != eligible:
        raise ValueError("Repair policy result differs from independent check")
    scores = {
        f: sum(c["passed"] for c in report["cases"] if c["family"] == f) / 8 for f in FAMILIES
    }
    if not eligible and any(c["passed"] for c in report["cases"]):
        raise ValueError("Policy-invalid artifact cannot have successful cases")
    reward = sum(scores.values()) / len(scores) if eligible else 0.0
    if report["reward"] != reward or report["family_scores"] != scores:
        raise ValueError("Repair reward differs from case ledger")
    if report["fully_correct"] != (eligible and all(c["passed"] for c in report["cases"])):
        raise ValueError("Full correctness diagnostic differs from case ledger")
    return reward
