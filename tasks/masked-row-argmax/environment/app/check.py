import pathlib, subprocess
subprocess.run(["nvcc", "-O2", "-arch=sm_87", "submission.cu", "-o", "/app/check-kernel"], check=True)
for case in [{'rows': 1, 'cols': 4, 'x': [3, 1, 3, 2], 'y': [1, 0, 1, -1], 'expected': [0]}, {'rows': 2, 'cols': 3, 'x': [-2, -2, -4, 1, 1, 1], 'y': [1, 1, 1, 0, 0, 0], 'expected': [0, -1]}]:
    rows, cols = case["rows"], case["cols"]
    data = f"{rows} {cols}\n" + " ".join(map(str, case["x"] + case["y"])) + "\n"
    result = subprocess.run(["/app/check-kernel"], input=data, text=True, capture_output=True, timeout=10)
    if result.returncode: raise RuntimeError(result.stderr)
    actual = list(map(float, result.stdout.split()))
    print({"shape": [rows, cols], "passed": actual == case["expected"], "actual": actual, "expected": case["expected"]})
