"""Trusted resident QLoRA worker for bounded overfitting controls.

The agent sees neither this process nor its pipe, weights, rewards, or targets.
Fresh rollout groups can have several explicitly recorded PPO epochs; old
behavior log probabilities stay frozen throughout those epochs.
"""

import copy
import importlib.metadata
import multiprocessing
import random
import time
import traceback
from pathlib import Path

from ..core import advantages, read_json, write_json
from .runtime import ModelPool, PersistentModel


def assign_rewards(rewards, shuffle_seed=None):
    order = list(range(len(rewards)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(order)
    return [rewards[i] for i in order], order


class Engine:
    def __init__(self, config):
        import torch
        from ..model import load

        self.torch = torch
        self.config = config
        self.model, self.tokenizer = load(config, training=True)
        self.parameters = [p for p in self.model.parameters() if p.requires_grad]
        if any(p.dtype != torch.float32 for p in self.parameters):
            raise ValueError("Expected FP32 adapter masters")
        self.initial = [p.detach().cpu().clone() for p in self.parameters]
        self.reset(config["learning_rate"])

    def reset(self, learning_rate):
        torch = self.torch
        with torch.no_grad():
            for p, initial in zip(self.parameters, self.initial):
                p.copy_(initial.to(p.device))
        self.optimizer = torch.optim.AdamW(self.parameters, lr=learning_rate, weight_decay=0.0)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
        self.optimizer.zero_grad(set_to_none=True)
        self.adapter = None
        self.updates = 0
        self.model.eval()
        self.model.config.use_cache = True
        torch.cuda.empty_cache()
        return dict(adapter=None, updates=0, learning_rate=learning_rate)

    def generate(self, request, collect):
        from ..worker import generate

        self.model.eval()
        self.model.config.use_cache = True
        return generate(self.model, self.tokenizer, request, self.config, collect_logprobs=collect)

    def restore(self, adapter):
        """Load a trusted saved adapter for evaluation, with fresh optimizer state."""
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file

        path = Path(adapter).resolve()
        metadata = read_json(path / "metadata.json")
        if (
            metadata["base_identity"] != self.model._rlvr_base_identity
            or metadata["policy_compute_dtype"] != self.config["policy_compute_dtype"]
        ):
            raise ValueError("Checkpoint belongs to a different base policy")
        if metadata.get("base_files_digest") != self.model._rlvr_base_files_digest:
            raise ValueError("Checkpoint quantized weights differ from the resident base")
        saved = load_file(str(path / "adapter_model.safetensors"), device="cpu")
        current = get_peft_model_state_dict(self.model)
        if set(saved) != set(current) or any(saved[k].shape != current[k].shape for k in saved):
            raise ValueError("Checkpoint adapter layout changed")
        if any(
            x.dtype != self.torch.float32 or not self.torch.isfinite(x).all()
            for x in saved.values()
        ):
            raise ValueError("Checkpoint has invalid adapter masters")
        self.reset(metadata["learning_rate"])
        set_peft_model_state_dict(self.model, saved, adapter_name="default")
        restored = get_peft_model_state_dict(self.model)
        if any(not self.torch.equal(saved[k], restored[k].detach().cpu()) for k in saved):
            raise ValueError("Checkpoint parameters changed during restore")
        self.adapter = str(path)
        return dict(adapter=self.adapter, optimizer="fresh_evaluation_restore")

    def teacher(self, messages, text):
        from ..core import bounded_prompt

        prompt, _ = bounded_prompt(self.tokenizer, messages, self.config["max_prompt_tokens"])
        completion = self.tokenizer.encode(text, add_special_tokens=False) + [
            self.tokenizer.eos_token_id
        ]
        if len(completion) > self.config["max_new_tokens"]:
            raise ValueError("Supervised target exceeds the action budget")
        return dict(
            prompt_ids=prompt,
            completion_ids=completion,
            text=text,
            kind="verified_reference_sft_target_not_rollout",
        )

    def measure(self, turns):
        from ..model import completion_logps

        self.model.eval()
        with self.torch.no_grad():
            return [
                completion_logps(self.model, t["prompt_ids"], t["completion_ids"], self.config)
                .cpu()
                .tolist()
                for t in turns
            ]

    def learn(
        self, turns, *, method, rewards=None, epochs=1, output, expected_adapter, shuffle_seed=None
    ):
        from ..model import clipped_loss, completion_logps, memory, save
        from .metrics import comparison

        torch = self.torch
        if method not in ("rl", "shuffled", "sft") or not 1 <= epochs <= 4:
            raise ValueError("Unknown method or replay-epoch budget")
        if method == "shuffled" and type(shuffle_seed) is not int:
            raise ValueError("Shuffled control requires a recorded integer permutation seed")
        if expected_adapter != self.adapter:
            raise ValueError("Update does not match the resident checkpoint")
        if not turns or any(not t["completion_ids"] for t in turns):
            raise ValueError("Empty training batch")
        before = self.measure(turns)
        assigned, permutation = (
            assign_rewards(rewards, shuffle_seed if method == "shuffled" else None)
            if method != "sft"
            else (None, None)
        )
        replay_error = 0.0
        if method != "sft":
            if len(rewards) != len(turns) or any("old_logps" not in t for t in turns):
                raise ValueError("RL needs one verified reward and behavior record per trajectory")
            if any(len(t["old_logps"]) != len(b) for t, b in zip(turns, before)):
                raise ValueError("Behavior token count changed")
            replay_error = max(
                abs(x - y) for t, b in zip(turns, before) for x, y in zip(t["old_logps"], b)
            )
            if replay_error > 0.001:
                raise ValueError("Resident behavior probability replay changed")
            old_values = [list(t["old_logps"]) for t in turns]
            scores = advantages(assigned)
            if not any(scores):
                return dict(skipped="zero_reward_variance", updates=0, adapter=self.adapter)
        else:
            old_values = before
            scores = [None] * len(turns)
        history = []
        stopped = None
        for epoch in range(epochs):
            self.optimizer.zero_grad(set_to_none=True)
            self.model.train()
            self.model.config.use_cache = False
            losses = []
            for t, old, score in zip(turns, old_values, scores):
                values = completion_logps(
                    self.model, t["prompt_ids"], t["completion_ids"], self.config, gradient=True
                )
                if not torch.isfinite(values).all():
                    raise ValueError("Nonfinite training probabilities")
                loss = (
                    -values.mean()
                    if method == "sft"
                    else clipped_loss(
                        values, torch.tensor(old, device="cuda"), score, self.config["clip_epsilon"]
                    )
                ) / len(turns)
                self.scaler.scale(loss).backward()
                losses.append(loss.item())
                del values, loss
            self.scaler.unscale_(self.optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                self.parameters, self.config["max_grad_norm"], error_if_nonfinite=True
            )
            if norm.item() <= 0:
                raise ValueError("No adapter gradient")
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.updates += 1
            self.optimizer.zero_grad(set_to_none=True)
            after = self.measure(turns)
            if method == "sft":
                from statistics import mean

                stats = dict(
                    target_mean_logprob=mean(mean(x) for x in after),
                    target_mean_logprob_gain=mean(mean(y) - mean(x) for x, y in zip(before, after)),
                )
            else:
                stats = comparison(old_values, after, assigned)
                stats["true_reward_objective"] = comparison(old_values, after, rewards)
            history.append(
                dict(epoch=epoch + 1, loss=sum(losses), gradient_norm=norm.item(), **stats)
            )
            if method != "sft" and stats["sampled_kl_estimate"] > 0.02:
                stopped = "policy_drift_limit"
                break
        metadata = dict(
            kind="overfit_training_only",
            method=method,
            updates=self.updates,
            epochs_requested=epochs,
            epochs_completed=len(history),
            stopped=stopped,
            learning_rate=self.optimizer.param_groups[0]["lr"],
            max_logprob_difference=replay_error,
            true_rewards=rewards,
            assigned_rewards=assigned,
            reward_permutation=permutation,
            shuffle_seed=shuffle_seed,
            history=history,
            behavior_checkpoint=expected_adapter,
            loss_scale=self.scaler.get_scale(),
            **memory(),
        )
        save(self.model, self.optimizer, output, metadata)
        self.adapter = str(output)
        self.model.eval()
        self.model.config.use_cache = True
        torch.cuda.empty_cache()
        return dict(adapter=self.adapter, updates=len(history), metadata=metadata)

    def learn_guarded(self, turns, *, rewards, output, expected_adapter):
        """Retry an excessive-drift update from the exact actor/Adam snapshot.

        Rejected attempts are recorded, but never become the next behavior policy.
        The accepted learning rate persists; rates only decrease, to 0.000025.
        """
        weights = [p.detach().clone() for p in self.parameters]
        optimizer = copy.deepcopy(self.optimizer.state_dict())
        scaler = copy.deepcopy(self.scaler.state_dict())
        updates, adapter = self.updates, self.adapter
        rate = self.optimizer.param_groups[0]["lr"]
        attempts = []

        def rollback(next_rate):
            with self.torch.no_grad():
                for p, saved in zip(self.parameters, weights):
                    p.copy_(saved)
            self.optimizer.load_state_dict(copy.deepcopy(optimizer))
            for group in self.optimizer.param_groups:
                group["lr"] = next_rate
            self.scaler.load_state_dict(copy.deepcopy(scaler))
            self.optimizer.zero_grad(set_to_none=True)
            self.updates, self.adapter = updates, adapter
            self.model.eval()
            self.model.config.use_cache = True

        while True:
            result = self.learn(
                turns,
                method="rl",
                rewards=rewards,
                epochs=2,
                output=str(Path(output) / f"attempt-{len(attempts)}" / "adapter"),
                expected_adapter=expected_adapter,
            )
            attempts.append(dict(learning_rate=rate, result=result))
            if not result.get("metadata", {}).get("stopped"):
                return {**result, "attempts": attempts, "accepted_learning_rate": rate}
            next_rate = max(0.000025, rate / 2)
            rollback(next_rate)
            if next_rate == rate:
                return dict(
                    adapter=adapter,
                    updates=0,
                    skipped="drift_limit_after_rollback",
                    attempts=attempts,
                    accepted_learning_rate=next_rate,
                )
            rate = next_rate


def serve(connection, config):
    try:
        started = time.monotonic()
        engine = Engine(config)
        connection.send(dict(ready=True, load_seconds=time.monotonic() - started))
        while True:
            message = connection.recv()
            if message is None:
                break
            op = message.pop("op")
            if op == "generate":
                result = engine.generate(**message)
            elif op == "reset":
                result = engine.reset(**message)
            elif op == "teacher":
                result = engine.teacher(**message)
            elif op == "learn":
                result = engine.learn(**message)
            elif op == "measure":
                result = engine.measure(**message)
            elif op == "restore":
                result = engine.restore(**message)
            elif op == "learn_guarded":
                result = engine.learn_guarded(**message)
            else:
                raise ValueError("Unknown resident operation")
            connection.send(dict(result=result))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(dict(error=traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class TrainPool(ModelPool):
    def __init__(self, config):
        if (
            config["runtime_backend"] != "resident-train-v1"
            or config["policy_compute_dtype"] != "float16"
        ):
            raise ValueError("Resident training requires its declared FP16 runtime")
        if importlib.metadata.version("mini-swe-agent") != config["mini_swe_agent_version"]:
            raise ValueError("Harness version changed")
        from ..run import check_memory

        check_memory(config)
        self.config = copy.deepcopy(config)
        self.adapter = None
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=serve, args=(child, self.config), daemon=True)
        self.process.start()
        child.close()
        try:
            self.ready = self.receive(180)
        except BaseException:
            self.close()
            raise

    def rpc(self, op, timeout=600, **kwargs):
        self.connection.send(dict(op=op, **kwargs))
        return self.receive(timeout)["result"]

    def reset(self, learning_rate):
        result = self.rpc("reset", learning_rate=learning_rate)
        self.adapter = None
        return result

    def restore(self, adapter):
        result = self.rpc("restore", adapter=str(adapter))
        self.adapter = result["adapter"]
        return result

    def learn(self, turns, **kwargs):
        result = self.rpc("learn", turns=turns, expected_adapter=self.adapter, **kwargs)
        self.adapter = result["adapter"]
        return result

    def learn_guarded(self, turns, **kwargs):
        result = self.rpc("learn_guarded", turns=turns, expected_adapter=self.adapter, **kwargs)
        self.adapter = result["adapter"]
        return result

    def factory(self, config, config_path, adapter, directory, seed):
        if {k: v for k, v in config.items() if k != "collect_logprobs"} != {
            k: v for k, v in self.config.items() if k != "collect_logprobs"
        } or adapter != self.adapter:
            raise ValueError("Episode configuration/checkpoint differs from the resident policy")
        return ResidentModel(config, config_path, adapter, directory, seed, pool=self)


class ResidentModel(PersistentModel):
    def generate_request(self, request_path, output_path, remaining):
        result = self.pool.rpc(
            "generate",
            timeout=min(remaining, self.config["agent_wall_time_seconds"]),
            request=read_json(request_path),
            collect=self.config.get("collect_logprobs", True),
        )
        result["runtime_backend"] = "resident-train-v1"
        write_json(output_path, result)
