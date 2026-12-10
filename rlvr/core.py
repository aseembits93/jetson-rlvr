"""Pure-Python protocol checks; never execute model-produced Python here."""

import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
                config["environment_suite"] not in (environment_suite, "cuda-learning-v1")
                or config.get("calibration_only")
                or config.get("language_version") != "cuda-scalar-v2"
            ):
                raise ValueError("Invalid frozen environment configuration")
            allowed = tuple(FAULTS)
            if config["environment_suite"] == "cuda-learning-v1":
                allowed = ("masked-row-argmax",)
        else:
            allowed = repair_tasks + (calibration_tasks if config.get("calibration_only") else ())
    else:
        raise ValueError("Only the CUDA repair reward protocol is supported")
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
    if config.get("grader_profile", "original") not in ("jetson", "t4", "original"):
        raise ValueError("Unknown grader profile")
    if config.get("cuda_arch", "8.7") not in ("7.5", "8.7"):
        raise ValueError("Only T4 and Jetson CUDA architectures are supported")
    if config.get("policy_compute_dtype", "bfloat16") not in ("bfloat16", "float16"):
        raise ValueError("Unsupported policy arithmetic")
    if config.get("runtime_backend", "cold-v1") not in (
        "cold-v1",
        "persistent-v1",
        "resident-train-v1",
    ):
        raise ValueError("Unsupported policy runtime")
    if config.get("repair_action_format", "body-v1") not in (
        "body-v1",
        "short-patch-v1",
        "short-patch-eval-v1",
    ):
        raise ValueError("Unsupported repair action format")
    if "collect_logprobs" in config and type(config["collect_logprobs"]) is not bool:
        raise ValueError("collect_logprobs must be boolean")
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
    if config.get("system_prompt_version", "v1") not in ("cuda-repair-v1",):
        raise ValueError("Unknown mini system prompt version")
    if repair and config.get("system_prompt_version") != "cuda-repair-v1":
        raise ValueError("Kernel repair requires its own prompt protocol")
    return config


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
