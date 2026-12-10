"""Check actual saved mini trajectories against the declared policy and budgets."""


def verify_episode(sample, trajectory, config, generation_seed, adapter):
    info = trajectory["info"]
    saved = info["config"]
    model, agent, environment = saved["model"], saved["agent"], saved["environment"]
    expected_model = dict(
        model_name=config["model"],
        revision=config["revision"],
        adapter=adapter,
        model_class="rlvr.mini_rollout.LocalQLoRAModel",
        temperature=config["temperature"],
    )
    for field in (
        "runtime_backend",
        "collect_logprobs",
        "policy_compute_dtype",
        "repair_action_format",
    ):
        if field in config:
            expected_model[field] = config[field]
    if (
        model != expected_model
        or info["mini_version"] != config["mini_swe_agent_version"]
        or saved["agent_type"] != "minisweagent.agents.default.DefaultAgent"
        or saved["environment_type"] != "rlvr.mini_rollout.EpisodeEnvironment"
    ):
        raise ValueError("Saved episode used a different model, adapter, or harness")
    if (
        agent["step_limit"] != config["agent_step_limit"]
        or agent["wall_time_limit_seconds"] != config["agent_wall_time_seconds"]
        or environment["image"] != config["agent_image"]
        or environment["timeout"] != config["agent_command_timeout_seconds"]
    ):
        raise ValueError("Saved episode used different action, time, or image budgets")
    turns = sample["turns"]
    if len(turns) > config["agent_step_limit"] or sample["exit_status"] != info["exit_status"]:
        raise ValueError("Episode length or exit status differs from the saved trajectory")
    if not turns and sample["exit_status"] not in ("TimeExceeded", "LimitsExceeded"):
        raise ValueError("An empty episode must be a recorded budget timeout")
    for index, turn in enumerate(turns):
        if (
            turn["seed"] != generation_seed + index
            or not 0 < len(turn["prompt_ids"]) <= config["max_prompt_tokens"]
            or not 0 < len(turn["completion_ids"]) <= config["max_new_tokens"]
            or (
                config.get("collect_logprobs", True)
                and len(turn["old_logps"]) != len(turn["completion_ids"])
            )
            or (
                not config.get("collect_logprobs", True)
                and (turn.get("logprobs_collected") is not False or turn["old_logps"])
            )
        ):
            raise ValueError("Episode tokens or sampling seeds differ from the frozen budget")
    return True
