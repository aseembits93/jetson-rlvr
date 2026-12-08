"""CPU oracle and native-C++ checks; on-device CUDA controls remain mandatory."""

import argparse
import ctypes
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from rlvr.repair import difficulty, environments
from rlvr.repair.benchmark import body, cases, outputs_match


def torch_controls():
    import torch

    checked = 0
    for task in difficulty.TASKS:
        for seed in (33219, 92281):
            for case in cases(task, seed):
                n = case["rows"] * case["cols"]
                data = list(map(float, case["input"].split()[2:]))
                x = torch.tensor(data[:n], dtype=torch.float32).reshape(case["rows"], case["cols"])
                y = torch.tensor(data[n:], dtype=torch.float32).reshape_as(x)
                if task == "masked-cumsum":
                    expected = (x * y).cumsum(dim=1)
                elif task == "row-prefix-max":
                    expected = x.cummax(dim=1).values
                else:
                    mask = y > 0
                    indices = x.masked_fill(~mask, -float("inf")).argmax(dim=1)
                    expected = torch.where(mask.any(dim=1), indices, -1)
                assert outputs_match(task, expected.flatten().tolist(), case["expected"]), (
                    task,
                    seed,
                    case["id"],
                )
                checked += 1
    return dict(torch_version=torch.__version__, device="cpu", cases=checked)


def native_controls():
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("A native C++ compiler is required")
    results = []
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for task in difficulty.TASKS:
            specs = difficulty.instances((task,))
            specs += [
                s
                for split in environments.COMBINATIONS
                for s in environments.instances(split, (task,))
            ]
            cpp = "#include <cfloat>\n#include <cmath>\nstruct Dim { int x; }; Dim blockIdx,blockDim,threadIdx,gridDim;\n"
            for j, spec in enumerate(specs):
                for correct in (True, False):
                    label = f"p{j}_{int(correct)}"
                    width = (64, 128, 256, 32)[spec["variant"] % 4]
                    count = "rows*cols" if task in difficulty.ELEMENTWISE else "rows"
                    cpp += f"void kernel_{label}(const float* x,const float* y,float* out,int n,int rows,int cols) {{\n"
                    cpp += body(spec, correct) + "}\n"
                    cpp += (
                        f'extern "C" void run_{label}(const float* x,const float* y,float* out,int rows,int cols) {{ '
                        f"blockDim.x={width}; gridDim.x=({count}+{width}-1)/{width}; "
                        f"for(int i=0;i<gridDim.x*blockDim.x;++i) {{blockIdx.x=i/{width};threadIdx.x=i%{width};"
                        f"kernel_{label}(x,y,out,rows*cols,rows,cols);}}}}\n"
                    )
            path = root / (task + ".cpp")
            path.write_text(cpp)
            library = path.with_suffix(".dylib" if platform.system() == "Darwin" else ".so")
            subprocess.run(
                [compiler, "-O2", "-shared", "-fPIC", str(path), "-o", str(library)],
                check=True,
                capture_output=True,
                text=True,
            )
            native_lib = ctypes.CDLL(str(library))
            for j, spec in enumerate(specs):
                entry = dict(instance=spec, correct_cases=0, broken_cases=0, broken_passed=0)
                for correct in (True, False):
                    native = getattr(native_lib, f"run_p{j}_{int(correct)}")
                    native.argtypes = [ctypes.POINTER(ctypes.c_float)] * 3 + [ctypes.c_int] * 2
                    for seed in (33219, 92281):
                        for case in cases(task, seed):
                            n = case["rows"] * case["cols"]
                            data = list(map(float, case["input"].split()[2:]))
                            x = (ctypes.c_float * n)(*data[:n])
                            y = (ctypes.c_float * n)(*data[n:])
                            output = (ctypes.c_float * len(case["expected"]))(
                                *([-123456] * len(case["expected"]))
                            )
                            native(x, y, output, case["rows"], case["cols"])
                            passed = outputs_match(task, list(output), case["expected"])
                            if correct:
                                assert passed, (
                                    spec,
                                    seed,
                                    case["id"],
                                    list(output)[:20],
                                    case["expected"][:20],
                                )
                                entry["correct_cases"] += 1
                            else:
                                entry["broken_cases"] += 1
                                entry["broken_passed"] += passed
                assert entry["broken_passed"] < entry["broken_cases"], ("Not actually faulty", spec)
                results.append(entry)
            print(
                task,
                "22 programs: all references pass; every faulty program fails cases",
                flush=True,
            )
    return dict(
        compiler=compiler,
        programs=results,
        reference_cases=sum(r["correct_cases"] for r in results),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = dict(tasks=list(difficulty.TASKS), native=native_controls())
    if args.torch:
        result["independent_torch"] = torch_controls()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Validated", result["native"]["reference_cases"], "native reference cases", flush=True)
    if args.torch:
        print("PyTorch CPU cases:", result["independent_torch"]["cases"], flush=True)


if __name__ == "__main__":
    main()
