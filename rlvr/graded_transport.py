"""Stage a complete-deck evaluator without modifying the original benchmark files."""

import shutil
from pathlib import Path

from .jetson_transport import replace


def stage_graded(tests, task):
    tests = Path(tests)
    common = tests / "bench_common"
    for source, name in [
        ("graded_worker.py", "graded_worker.py"),
        ("rewards.py", "rlvr_rewards.py"),
    ]:
        shutil.copyfile(Path(__file__).with_name(source), common / name)
    isolation = common / "isolation.py"
    replace(
        isolation,
        "class IsolatedExecutor:",
        "class CandidateRequestError(ValueError):\n"
        "    def __init__(self, message, policy_violation=False):\n"
        "        super().__init__(message)\n"
        "        self.policy_violation = policy_violation\n\n\nclass IsolatedExecutor:",
    )
    replace(
        isolation,
        'raise ValueError(str(response["error"])[:2000])',
        'raise CandidateRequestError(str(response["error"])[:2000], '
        'response.get("policy_violation", "SubmissionPolicyError" in str(response["error"])))',
    )
    replace(
        isolation,
        "        except (OSError, ValueError) as exc:",
        "        except CandidateRequestError:\n            raise\n"
        "        except (OSError, ValueError) as exc:",
    )
    # Keep policy checking active even if candidate code raises/catches an error.
    replace(
        common / "policy.py",
        "        yield\n    # A submission",
        "        try:\n            yield\n        finally:\n"
        "            if guard.violation:\n                raise SubmissionPolicyError(guard.violation)\n"
        "    # A submission",
    )
    package = tests / ("deepselect_bench" if task == "deepselect-topk" else "contour_bench")
    executor = package / "executor.py"
    source = executor.read_text()
    start = source.index('            elif request["op"] == "run":\n') + len(
        '            elif request["op"] == "run":\n'
    )
    end = source.index(
        '            else:\n                raise ValueError("unknown operation")', start
    )
    body = source[start:end]
    source = (
        source[:start]
        + "                try:\n"
        + "".join(
            "    " + line if line.strip() else line for line in body.splitlines(keepends=True)
        )
        + (
            "                except Exception as exc:\n"
            "                    from bench_common.policy import SubmissionPolicyError\n"
            '                    error = f"{type(exc).__name__}: {str(exc)[:2000]}"\n'
            "                    try:\n"
            "                        if torch.cuda.is_initialized():\n"
            "                            torch.cuda.synchronize()\n"
            "                    except Exception as sync_error:\n"
            '                        error += f"; CUDA synchronization: {sync_error}"\n'
            '                    send(sock, {"error": error,\n'
            '                                "policy_violation": isinstance(exc, SubmissionPolicyError)})\n'
        )
        + source[end:]
    )
    executor.write_text(source)
    # Retain authoritative mutation checks even when the candidate returns an error.
    worker = package / "worker.py"
    if task == "deepselect-topk":
        before = "    output = client.run(profile_label=profile_label) if profile_label else client.run()"
        after = (
            "    request_error = None\n    try:\n        output = client.run(profile_label=profile_label) if profile_label else client.run()\n"
            "    except Exception as exc:\n        request_error = exc"
        )
        replace(worker, before, after)
        replace(
            worker,
            "    verify_output(expected, case.k, output, **kwargs_for(case, expected_end))",
            "    if request_error is not None:\n        raise request_error\n"
            "    verify_output(expected, case.k, output, **kwargs_for(case, expected_end))",
        )
    else:
        replace(
            worker,
            "    result = client.run([t.shape for t in expected], profile_label=profile_label)",
            "    request_error = None\n    try:\n"
            "        result = client.run([t.shape for t in expected], profile_label=profile_label)\n"
            "    except Exception as exc:\n        request_error = exc",
        )
        replace(
            worker,
            "    verify_output(result, expected)",
            "    if request_error is not None:\n        raise request_error\n    verify_output(result, expected)",
        )
    return tests
