"""Pure-Python protocol checks; never execute model-produced Python here."""

import ast
import hashlib
import json
import math
import os
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "deepselect-topk": ("topk", "deepselect_bench"),
    "opencv-contours": ("find_contours", "contour_bench"),
}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def load_config(path):
    config = read_json(path)
    repair = config.get("reward_mode") == "cuda-repair-v1"
    if repair:
        from .repair.benchmark import TASKS as repair_tasks
        from .repair.difficulty import TASKS as calibration_tasks
        from .repair.environments import SUITE as environment_suite, FAULTS

        if config.get("environment_suite"):
            if (
                config["environment_suite"] != environment_suite
                or config.get("calibration_only")
                or config.get("language_version") != "cuda-scalar-v2"
            ):
                raise ValueError("Invalid frozen environment configuration")
            allowed = tuple(FAULTS)
        else:
            allowed = repair_tasks + (calibration_tasks if config.get("calibration_only") else ())
    else:
        allowed = TASKS
    if not config["tasks"] or any(t not in allowed for t in config["tasks"]):
        raise ValueError("Tasks do not match the configured benchmark")
    if len(config["tasks"]) != len(set(config["tasks"])):
        raise ValueError("Tasks must be unique")
    if config["group_size"] < 2 or config["steps"] < 1:
        raise ValueError("Need at least two samples per group and one step")
    for key in (
        "max_prompt_tokens",
        "max_new_tokens",
        "logprob_chunk_size",
        "lora_rank",
        "zero_variance_patience",
    ):
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if not 0 < config["temperature"] or not 0 < config["learning_rate"]:
        raise ValueError("Temperature and learning rate must be positive")
    if bool(config.get("grader_host")) != bool(config.get("grader_repo")):
        raise ValueError("Set both grader_host and grader_repo, or neither")
    if config.get("grader_profile", "original") not in ("jetson", "original"):
        raise ValueError("grader_profile must be jetson or original")
    if config.get("harness") != "mini-swe-agent" or config.get("mini_swe_agent_version") != "2.4.6":
        raise ValueError("This experiment requires mini-swe-agent 2.4.6")
    for key in (
        "agent_step_limit",
        "agent_wall_time_seconds",
        "agent_command_timeout_seconds",
        "observation_char_limit",
    ):
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if config.get("reward_mode", "binary-v1") not in ("binary-v1", "graded-v1", "cuda-repair-v1"):
        raise ValueError("Unknown reward mode")
    if config.get("system_prompt_version", "v1") not in ("v1", "cuda-ready-v2", "cuda-repair-v1"):
        raise ValueError("Unknown mini system prompt version")
    if repair and config.get("system_prompt_version") != "cuda-repair-v1":
        raise ValueError("Kernel repair requires its own prompt protocol")
    return config


def messages(task, config=None):
    # No solutions, hidden tests, benchmark reports, or reward internals in prompts.
    instruction = (ROOT / "tasks" / task / "instruction.md").read_text()
    result = [
        {
            "role": "system",
            "content": (
                "You are a coding agent using mini-swe-agent. Implement the full task by editing "
                "/app/submission.py in the shell. Each response must contain exactly one shell "
                "command in a ```bash code block. You may briefly state the action's purpose. "
                "Use shell commands to inspect files, edit code and run your own tests. "
                "For large implementations, build the file through several shorter edits. "
                "The full task contract below is authoritative. Embed all CUDA source and "
                "bindings in submission.py; only that file will be graded. "
                "The environment is an ARM64 Jetson Orin, CUDA 12.6, SM87, PyTorch 2.10. "
                "The filesystem under /app persists between actions; processes do not. "
                "Keep individual commands below {{ timeout }} seconds. You have {{ step_limit }} shell actions. "
                "When finished, run: echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
            ),
        },
        {"role": "user", "content": instruction},
    ]
    if (config or {}).get("system_prompt_version") == "cuda-ready-v2":
        result[0]["content"] += (
            "\nThe environment is already ready: python3, PyTorch, nvcc, and "
            "torch.utils.cpp_extension are installed. Network access is disabled. "
            "Do not install packages, clone repositories, open interactive editors, "
            "or launch another harness; you are already the coding agent. "
            "The existing submission.py is an unfinished starter. Your job is to "
            "write the actual function implementation, embedding the CUDA code and bindings. "
            "Use noninteractive here-documents or Python file edits. "
            "Running the starter file alone does not test its function. "
            "Use your commands to implement, call your function on inputs, and fix observed errors. "
            "Each reply must contain exactly one complete bash code block, not a list of setup instructions."
        )
    return result


def collect_submission(path, task):
    """Read an untrusted artifact without following symlinks or opening devices/FIFOs."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > 262144 or info.st_nlink != 1:
            raise ValueError("Submission must be a regular file of at most 256 KiB")
        raw = file.read(262145)
    if len(raw) > 262144:
        raise ValueError("Submission too large")
    source = raw.decode("utf-8")
    tree = ast.parse(source)
    if not any(isinstance(n, ast.FunctionDef) and n.name == TASKS[task][0] for n in tree.body):
        raise ValueError(f"Missing top-level {TASKS[task][0]} function")
    return source  # Preserve exact bytes for the protected verifier hash.


def bounded_prompt(tokenizer, history, limit):
    """Keep the entire contract and discard only whole oldest assistant exchanges."""
    clean = [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if m["role"] in ("system", "user", "assistant")
    ]
    if len(clean) < 2 or [m["role"] for m in clean[:2]] != ["system", "user"]:
        raise ValueError("Missing system prompt or full task")
    encode = lambda values: tokenizer.apply_chat_template(
        values, tokenize=True, add_generation_prompt=True
    )
    if len(encode(clean[:2])) > limit:
        raise ValueError("Full task contract exceeds the context budget")
    dropped = 0
    tail = clean[2:]
    while True:
        prefix = clean[:2]
        if dropped:
            prefix = [
                prefix[0],
                {
                    **prefix[1],
                    "content": prefix[1]["content"]
                    + "\n\n[Older exchanges omitted to fit context. Files in /app persist.]",
                },
            ]
        prompt = encode(prefix + tail)
        if len(prompt) <= limit:
            return prompt, dropped
        if not tail:
            raise ValueError("Full contract and context notice exceed the budget")
        # Each exchange begins with assistant and includes its following observation.
        next_start = next(
            (i for i in range(1, len(tail)) if tail[i]["role"] == "assistant"), len(tail)
        )
        tail = tail[next_start:]
        dropped += 1


def trajectory_weights(turns):
    counts = [len(turn["completion_ids"]) for turn in turns]
    if not counts or not all(counts):
        raise ValueError("Empty assistant trajectory")
    return [count / sum(counts) for count in counts]


def advantages(rewards):
    if len(rewards) < 2 or any(
        not isinstance(r, (int, float)) or not math.isfinite(r) or not 0 <= r <= 1 for r in rewards
    ):
        raise ValueError("Need a group of finite verified rewards in [0, 1]")
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [(r - mean) / (std + 1e-4) for r in rewards] if std else [0.0] * len(rewards)


def source_hash(source):
    return hashlib.sha256(source.encode()).hexdigest()


def validate_report(report, source, task, reward_mode="binary-v1"):
    """Require a fresh, complete verifier report, including failed candidate reports."""
    if report.get("source_sha256") != source_hash(source):
        raise ValueError("Verifier report does not match this submission")
    if report.get("profile") != "full" or report.get("reward") not in (0, 1):
        raise ValueError("Need a full original-task binary reward")
    if report.get("status") not in ("passed", "failed"):
        raise ValueError("Invalid verifier status")
    reward = int(report["reward"])
    if reward:
        correctness = report.get("correctness", {})
        expected = 196 if task == "deepselect-topk" else 1156
        if (
            report["status"] != "passed"
            or report.get("submission_policy", {}).get("status") != "passed"
            or correctness.get("passed") != expected
            or correctness.get("total") != expected
            or report.get("performance_gate", {}).get("passed") is not True
        ):
            raise ValueError("Reward 1 is missing complete correctness/policy/performance evidence")
    if reward_mode == "graded-v1":
        from .rewards import VERSION, components

        if (
            report.get("grading_protocol") != "full-deck-v1"
            or report.get("reward_version") != VERSION
        ):
            raise ValueError("Graded rewards require the complete-deck evaluator")
        expected = components(report, task)
        if (
            report.get("reward_components") != expected
            or report.get("rlvr_reward") != expected["R"]
        ):
            raise ValueError("Graded reward differs from independently recomputed evidence")
        return expected["R"]
    return reward
