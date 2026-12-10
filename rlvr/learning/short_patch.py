"""Short editing actions over the unchanged, protected CUDA repair verifier."""

import shlex
from ..repair.benchmark import body


HELPER = """from pathlib import Path
import sys
path=Path("submission.cu")
text=path.read_text()
if text.count("// BEGIN REPAIR\\n")!=1 or text.count("// END REPAIR")!=1:
    raise ValueError("Invalid repair markers")
before,rest=text.split("// BEGIN REPAIR\\n")
code,after=rest.split("// END REPAIR")
args=sys.argv[1:]
if not args or len(args)%2:
    raise ValueError("Use OLD NEW pairs")
for old,new in zip(args[::2],args[1::2]):
    if not old or code.count(old)!=1:
        raise ValueError("Each OLD string must occur exactly once in the current body")
    code=code.replace(old,new,1)
path.write_text(before+"// BEGIN REPAIR\\n"+code+"// END REPAIR"+after)
print("Updated kernel body")
"""


def prompt(spec, allow_evaluation=False):
    if spec.get("suite") != "cuda-learning-v1" or (
        spec["split"] != "train" and not allow_evaluation
    ):
        raise ValueError("Short-action diagnostic uses frozen training programs only")
    from .tasks import validate_spec

    validate_spec(spec)
    system = (
        "You are a CUDA repair agent using mini-swe-agent. You have ONE shell action. "
        "Respond with exactly one complete bash code block and no explanation. "
        "The file is graded automatically after this action; no submit command is needed."
    )
    user = f"""Repair the buggy body in /app/submission.cu.
For each row r, output the smallest column index attaining the maximum x[r*cols+c]
among columns with y[r*cols+c] > 0. If no column qualifies, output -1.
Inputs are finite integer-valued float32 arrays; rows and cols are positive,
rows*cols <= 100000. Ties, zero masks, negative values and single columns are valid.
Only change the body between the repair markers. Keep the signature and scaffold.
The body may use scalar variables, indexing, arithmetic, comparisons and loops;
no new functions, pointers, external calls or preprocessor directives.

A helper applies literal replacements only inside the body. Use:
```bash
python3 patch.py 'OLD TEXT' 'NEW TEXT' 'ANOTHER OLD TEXT' 'ANOTHER NEW TEXT'
```
Supply as many OLD NEW pairs as needed. Each OLD must occur exactly once.
Write the actual replacements, not the placeholders. All repairs belong in one
command. You may use another shell edit, provided only the body changes.
The protected score is mean correctness across small, irregular and edge-value
input families; performance is not scored.

Current body (already enclosed inside the kernel function):
```cpp
{body(spec)}```
"""
    return [dict(role="system", content=system), dict(role="user", content=user)]


def prepare(workspace, spec, allow_evaluation=False):
    (workspace / "patch.py").write_text(HELPER)
    (workspace / "instruction.md").write_text(prompt(spec, allow_evaluation)[1]["content"])


def reference_action(spec):
    """Trusted supervised-control target only; never include in agent prompts."""
    replacements = {
        0: ("int index = 0;", "int index = -1;"),
        1: (
            ("if (y[r * cols + c] >= 0)", "if (y[r * cols + c] > 0)")
            if spec["guard"] == "nested"
            else ("if (y[r * cols + c] < 0)", "if (y[r * cols + c] <= 0)")
        ),
        2: ("c > index", "c < index"),
        3: ("x[c]", "x[r * cols + c]"),
        4: (
            ("c < cols - 1", "c < cols")
            if spec["column_order"] == "forward"
            else ("int c = cols - 1 - 1", "int c = cols - 1")
        ),
    }
    code = body(spec)
    args = []
    for fault in spec["faults"]:
        old, new = replacements[fault]
        if code.count(old) != 1:
            raise ValueError("Reference replacement is not unique")
        code = code.replace(old, new, 1)
        args.extend((old, new))
    if code != body(spec, True):
        raise ValueError("Reference edit differs from the trusted oracle")
    command = "python3 patch.py " + " ".join(shlex.quote(x) for x in args)
    return dict(command=command, text="```bash\n" + command + "\n```", body=code)
