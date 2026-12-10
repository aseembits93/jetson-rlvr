"""Each worker exits to release all GPU memory before the next phase."""

import argparse
import time
from pathlib import Path

from .core import (
    ROOT,
    advantages,
    bounded_prompt,
    load_config,
    read_json,
    trajectory_weights,
    write_json,
)
from .precision import policy_dtype


def generate(model, tokenizer, request, config, *, collect_logprobs=True):
    import torch
    from .model import completion_logps, memory

    torch.cuda.reset_peak_memory_stats()
    prompt, dropped = bounded_prompt(tokenizer, request["messages"], config["max_prompt_tokens"])
    inputs = torch.tensor([prompt], device="cuda")
    torch.manual_seed(request["seed"])
    started = time.monotonic()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=policy_dtype(config)):
        output = model.generate(
            inputs,
            attention_mask=torch.ones_like(inputs),
            do_sample=True,
            temperature=config["temperature"],
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            max_new_tokens=config["max_new_tokens"],
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
            logits_to_keep=1,
            prefill_chunk_size=config.get("prefill_chunk_size", 512),
        )
        completion = output[0, len(prompt) :].tolist()
        generation_memory = memory()
        # Generation's KV cache and temporary prefill blocks must be released
        # before full-sequence behavior-logprob replay on shared-memory Jetson.
        del output, inputs
        torch.cuda.empty_cache()
        generation_seconds = time.monotonic() - started
        old_logps = (
            completion_logps(model, prompt, completion, config).cpu().tolist()
            if collect_logprobs
            else []
        )
    text = tokenizer.decode(completion, skip_special_tokens=True)
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    result = dict(
        prompt_ids=prompt,
        completion_ids=completion,
        old_logps=old_logps,
        text=text,
        truncated=completion[-1] not in eos,
        seed=request["seed"],
        seconds=time.monotonic() - started,
        omitted_exchanges=dropped,
        generation_seconds=generation_seconds,
        logprobs_collected=collect_logprobs,
        generation_memory=generation_memory,
        **memory(),
    )
    torch.cuda.empty_cache()
    return result


def turn(args, config):
    from .model import load

    started = time.monotonic()
    model, tokenizer = load(config, args.adapter)
    load_seconds = time.monotonic() - started
    result = generate(
        model,
        tokenizer,
        read_json(args.request),
        config,
        collect_logprobs=config.get("collect_logprobs", True),
    )
    result["model_load_seconds"] = load_seconds
    write_json(args.output, result)
    print(
        f"assistant: {len(result['prompt_ids'])} + {len(result['completion_ids'])} tokens, "
        f"truncated={result['truncated']}, {result['seconds']:.1f}s",
        flush=True,
    )


def update(args, config):
    if config.get("calibration_only"):
        raise ValueError("Calibration-only configurations cannot perform optimizer updates")
    if not config.get("collect_logprobs", True):
        raise ValueError("Evaluation-only samples cannot train the model")
    import torch
    from .model import clipped_loss, completion_logps, load, memory, save

    group = read_json(args.group)
    if not group["complete"] or len(group["samples"]) != config["group_size"]:
        raise ValueError("Incomplete rollout group")
    if group["adapter"] != args.adapter:
        raise ValueError("Rollouts must come from exactly the adapter being updated")
    if (
        group.get("harness") != config["harness"]
        or group.get("mini_version") != config["mini_swe_agent_version"]
    ):
        raise ValueError("Expected real mini-swe-agent trajectories")
    if group.get("reward_mode", "binary-v1") != config.get("reward_mode", "binary-v1"):
        raise ValueError("Rollout and optimizer reward protocols differ")
    scores = advantages([s["reward"] for s in group["samples"]])
    if not any(scores):
        raise ValueError("Zero reward variance: no policy update is possible")
    model, _ = load(config, args.adapter, training=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=0.0)
    if args.adapter and (Path(args.adapter) / "optimizer.pt").exists():
        optimizer.load_state_dict(
            torch.load(Path(args.adapter) / "optimizer.pt", weights_only=True)
        )
    optimizer.zero_grad(set_to_none=True)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=policy_dtype(config) == torch.float16, init_scale=1024.0
    )
    losses = []
    max_logprob_difference = 0.0
    for sample, advantage in zip(group["samples"], scores):
        if not sample["turns"]:
            if sample.get("exit_status") not in ("TimeExceeded", "LimitsExceeded"):
                raise ValueError("Missing assistant trajectory for a non-timeout sample")
            # A first-query timeout has no sampled tokens to differentiate. A
            # partially correct repair starter can still earn a verified reward.
            continue
        for turn, weight in zip(sample["turns"], trajectory_weights(sample["turns"])):
            if len(turn["old_logps"]) != len(turn["completion_ids"]):
                raise ValueError("Missing behavior policy log probabilities")
            logps = completion_logps(
                model, turn["prompt_ids"], turn["completion_ids"], config, gradient=True
            )
            old = torch.tensor(turn["old_logps"], device="cuda")
            difference = (logps.detach() - old).abs().max().item()
            max_logprob_difference = max(max_logprob_difference, difference)
            if not torch.isfinite(logps).all() or difference > 0.2:
                raise ValueError(f"On-policy log probabilities disagree: max delta {difference}")
            # Each trajectory has equal weight; only sampled assistant tokens get loss.
            loss = (
                clipped_loss(logps, old, advantage, config["clip_epsilon"]) * weight / len(scores)
            )
            scaler.scale(loss).backward()
            losses.append(loss.item())
            del logps, loss, old
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(
        parameters, config["max_grad_norm"], error_if_nonfinite=True
    )
    if norm.item() == 0:
        raise ValueError("No adapter gradients; refusing to claim a training update")
    scaler.step(optimizer)
    scaler.update()
    post_update = None
    if config.get("measure_post_update", False):
        from .learning.diagnose import comparison

        model.eval()
        before, after = [], []
        with torch.no_grad():
            for sample in group["samples"]:
                old_values, new_values = [], []
                for turn in sample["turns"]:
                    old_values += turn["old_logps"]
                    new_values += (
                        completion_logps(model, turn["prompt_ids"], turn["completion_ids"], config)
                        .cpu()
                        .tolist()
                    )
                before.append(old_values)
                after.append(new_values)
        post_update = comparison(before, after, [s["reward"] for s in group["samples"]])
    metadata = dict(
        reward_mode=config.get("reward_mode", "binary-v1"),
        step=group["step"],
        rewards=[s["reward"] for s in group["samples"]],
        loss=sum(losses),
        gradient_norm=norm.item(),
        max_logprob_difference=max_logprob_difference,
        loss_scale=scaler.get_scale(),
        **memory(),
    )
    if post_update is not None:
        metadata["post_update"] = post_update
    save(model, optimizer, args.output, metadata)
    print(metadata, flush=True)


def smoke(args, config):
    """Synthetic optimizer diagnostic only; never written into RL training data."""
    import torch
    from .model import clipped_loss, completion_logps, load, memory, save

    model, tokenizer = load(config, training=True)
    prompt = tokenizer.encode("Write a CUDA kernel to add two vectors.\n")
    completion = tokenizer.encode("__global__ void add(float* a, float* b, float* c) {")
    if args.completion_tokens:
        completion = (completion * (args.completion_tokens // len(completion) + 1))[
            : args.completion_tokens
        ]
    if args.tokens:
        if args.tokens <= len(completion):
            raise ValueError("The diagnostic needs both prompt and completion tokens")
        prompt = (prompt * ((args.tokens - len(completion)) // len(prompt) + 1))[
            : args.tokens - len(completion)
        ]
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=policy_dtype(config)):
        old = completion_logps(model, prompt, completion, config).detach()
        if not args.tokens:
            ids = torch.tensor([prompt + completion], device="cuda")
            logits = model(ids, use_cache=False).logits[0, len(prompt) - 1 : -1].float()
            expected = -torch.nn.functional.cross_entropy(
                logits / config["temperature"], ids[0, len(prompt) :], reduction="none"
            )
            torch.testing.assert_close(old, expected, atol=0.05, rtol=0.002)
            del logits, expected
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"],
        weight_decay=0.0,
    )
    before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    replay = completion_logps(model, prompt, completion, config, gradient=True)
    difference = (replay.detach() - old).abs().max().item()
    if not torch.isfinite(replay).all() or difference > 0.2:
        raise ValueError(f"Diagnostic behavior/replay log probabilities disagree: {difference}")
    loss = clipped_loss(replay, old, 1.0, config["clip_epsilon"])
    scaler = torch.amp.GradScaler(
        "cuda", enabled=policy_dtype(config) == torch.float16, init_scale=1024.0
    )
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        config["max_grad_norm"],
        error_if_nonfinite=True,
    )
    scaler.step(optimizer)
    scaler.update()
    changed = sum(not torch.equal(before[n], p) for n, p in model.named_parameters() if n in before)
    if not changed or norm.item() <= 0:
        raise RuntimeError("QLoRA smoke test did not update adapter weights")
    result = dict(
        kind="synthetic_qlora_optimizer_smoke_not_task_training",
        changed_tensors=changed,
        gradient_norm=norm.item(),
        tokens=len(prompt) + len(completion),
        completion_tokens=len(completion),
        max_logprob_difference=difference,
        **memory(),
    )
    save(model, None, args.output, result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["turn", "update", "smoke"])
    parser.add_argument("--config", default=str(ROOT / "rlvr/configs/jetson-repair.json"))
    parser.add_argument("--adapter")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--group")
    parser.add_argument("--request")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--completion-tokens", type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    globals()[args.command](args, load_config(args.config))


if __name__ == "__main__":
    main()
