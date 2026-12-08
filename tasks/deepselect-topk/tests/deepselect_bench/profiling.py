"""Nsight review evidence, separate from authoritative request-wall rewards.

The supervisor stays privileged; CUDA code and NVTX instrumentation run under the
isolated UID. Injection/markers are review evidence, NOT tamper-proof attestation.
"""
import shutil
import statistics
import subprocess
from pathlib import Path

from bench_common.profiling import (
    bandwidth_check, digest, memory_spec, parse_trace, union_ns as union_ns,
)
from bench_common.reporting import write_report

from .cases import INPUT_VERSION, ROBUST_DISTRIBUTIONS, distribution_cases

PROFILE_VERSION = "nsight-all-streams-v1"
PROFILE_DISTRIBUTIONS = ("normal", *ROBUST_DISTRIBUTIONS)


def collect_profile(args):
    import torch
    from .inputs import kwargs_for, make_input
    from .isolation import IsolatedSubmission
    from .policy import check_source
    from .worker import _call, hardware

    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError("choose a new profile output; existing evidence is never overwritten")
    nsys = shutil.which(args.nsys)
    if not nsys:
        raise ValueError("Nsight Systems is required for GPU profiling")
    check_source(Path(args.implementation).read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    spec = memory_spec()
    report = {"version": PROFILE_VERSION, "status": "failed", "source_sha256": digest(args.implementation),
              "hardware": hardware("cuda"), "correctness_deck": INPUT_VERSION, "memory_spec": spec,
              "seed": args.seed, "warmup": args.warmup, "repeats": args.repeats,
              "nsys_version": subprocess.check_output([nsys, "--version"], text=True).strip(),
              "diagnostic_only": True, "roles": {}, "error": None}
    cases = distribution_cases(distributions=PROFILE_DISTRIBUTIONS)
    if args.smoke:
        cases = distribution_cases(smoke=True, distributions=("normal", "shifted-positive"))
    report["profile"] = "smoke" if args.smoke else "full"
    try:
        pool = torch.cuda.MemPool()
        for role, implementation, kind in (("candidate", args.implementation, "agent"), ("reference", "reference", "baseline")):
            prefix = output.with_name(output.stem + "-" + role)
            if Path(str(prefix) + ".nsys-rep").exists() or Path(str(prefix) + ".sqlite").exists():
                raise ValueError("trace output already exists")
            labels, rows = [], []
            with torch.inference_mode(), IsolatedSubmission(implementation, kind, profile_prefix=prefix, nsys=nsys) as client:
                for i, case in enumerate(cases):
                    x, end = make_input(case, args.seed + i, "cuda")
                    client.prepare(x, case.k, kwargs_for(case, end))
                    # Check ordinary return semantics BEFORE diagnostic device sync
                    # can accidentally repair an unjoined auxiliary stream.
                    for j in range(max(1, args.warmup)):
                        _call(client, x, end, case, args.seed + i * 100003 + j, pool)
                    call_labels, walls = [], []
                    for j in range(args.repeats):
                        label = f"dsbench:{i}:{j}"
                        labels.append(label)
                        call_labels.append(label)
                        walls.append(_call(client, x, end, case, args.seed + i * 100003 + args.warmup + j, pool, label))
                    # Ragged traffic uses a safe lower bound: only forced full row
                    # is guaranteed across all fresh lengths in this sample panel.
                    input_bytes = (case.width if case.ragged else case.batch * case.width) * x.element_size()
                    rows.append({**case.to_dict(), "labels": call_labels, "request_samples_us": walls,
                                 "input_bytes_lower_bound": input_bytes})
                    print(f"profile {role} {case.id}", flush=True)
            trace = Path(str(prefix) + ".nsys-rep")
            database = Path(str(prefix) + ".sqlite")
            subprocess.run([nsys, "export", "--type", "sqlite", "--output", str(database), str(trace)],
                           check=True, stdout=subprocess.DEVNULL, timeout=120)
            samples = parse_trace(database, labels)
            for row in rows:
                row["samples"] = [samples[label] for label in row.pop("labels")]
                row["gpu_median_us"] = statistics.median(s["gpu_span_us"] for s in row["samples"])
                row["bandwidth_check"] = bandwidth_check(row["input_bytes_lower_bound"], row["gpu_median_us"], spec)
            source = Path(args.implementation) if role == "candidate" else Path(__file__).with_name("reference.py")
            report["roles"][role] = {"source_sha256": digest(source), "cases": rows,
                                     "trace": trace.name, "trace_sha256": digest(trace),
                                     "sqlite": database.name, "sqlite_sha256": digest(database)}
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    write_report(output, report)
    return report
