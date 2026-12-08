"""All-stream GPU activity diagnostics, separate from the CPU round-trip score."""

from pathlib import Path
import shutil
import statistics
import subprocess

import torch

from bench_common.profiling import parse_trace
from bench_common.reporting import write_report
from . import APPROXIMATION_MODE, INPUT_VERSION, REFERENCE_VERSION, RETRIEVAL_MODE, SUITE_VERSION
from .cases import DIAGNOSTIC_CASES, performance_cases
from .isolation import ContourClient
from .policy import check_source
from .worker import checked_request, digest, hardware, prepare


def collect_profile(args):
    output = Path(args.output).resolve()
    prefix = output.with_name(output.stem + "-candidate")
    trace, database = Path(str(prefix) + ".nsys-rep"), Path(str(prefix) + ".sqlite")
    if any(p.exists() for p in (output, trace, database)):
        raise ValueError("choose a new output; existing evidence is never overwritten")
    nsys = shutil.which(args.nsys)
    if not nsys:
        raise ValueError("Nsight Systems is required for GPU activity diagnostics")
    check_source(Path(args.implementation).read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    report = dict(
        version="contours-external-none-nsight-all-streams-v3",
        suite=SUITE_VERSION,
        reference=REFERENCE_VERSION,
        retrieval_mode=RETRIEVAL_MODE,
        approximation_mode=APPROXIMATION_MODE,
        status="failed",
        diagnostic_only=True,
        source_sha256=digest(args.implementation),
        hardware=hardware(),
        correctness_deck=INPUT_VERSION,
        seed=args.seed,
        warmup=args.warmup,
        repeats=args.repeats,
        cases=[],
        error=None,
        nsys_version=subprocess.check_output([nsys, "--version"], text=True).strip(),
        timing_scope="GPU activity with resident input and GPU output; excludes transfers, count readback and IPC. Not an OpenCV speedup.",
    )
    try:
        labels = []
        with (
            torch.inference_mode(),
            ContourClient(args.implementation, "agent", profile_prefix=prefix, nsys=nsys) as client,
        ):
            for i, case in enumerate(performance_cases() + list(DIAGNOSTIC_CASES)):
                cpu, exposed = prepare(client, case, "agent")
                for j in range(args.warmup):
                    # Ordinary semantics are checked before diagnostic synchronization.
                    checked_request(client, case, args.seed + i * 100003 + j, cpu, exposed)
                call_labels, walls = [], []
                for j in range(args.repeats):
                    label = f"contours:{i}:{j}"
                    labels.append(label)
                    call_labels.append(label)
                    walls.append(
                        checked_request(
                            client,
                            case,
                            args.seed + i * 100003 + args.warmup + j,
                            cpu,
                            exposed,
                            label,
                        )
                    )
                report["cases"].append(
                    dict(**case.to_dict(), labels=call_labels, request_samples_us=walls)
                )
                print(f"profile {case.id}", flush=True)
        subprocess.run(
            [nsys, "export", "--type", "sqlite", "--output", str(database), str(trace)],
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=120,
        )
        samples = parse_trace(database, labels)
        for row in report["cases"]:
            row["samples"] = [samples[label] for label in row.pop("labels")]
            row["gpu_median_us"] = statistics.median(s["gpu_span_us"] for s in row["samples"])
        report.update(
            status="passed",
            trace=trace.name,
            trace_sha256=digest(trace),
            sqlite=database.name,
            sqlite_sha256=digest(database),
        )
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    write_report(output, report)
    return report
