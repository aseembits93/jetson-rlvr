"""One trusted model process shared across sequential mini-swe-agent episodes.

Agent commands retain their isolated, disposable Docker environments. The model
pipe and experiment artifacts are never mounted into those environments.
"""

import multiprocessing
import importlib.metadata
import time
import traceback

from ..core import read_json, write_json
from ..mini_rollout import LocalQLoRAModel


def serve(connection, config, adapter):
    try:
        from ..model import load, memory
        from ..worker import generate

        started = time.monotonic()
        model, tokenizer = load(config, adapter)
        connection.send(dict(ready=True, load_seconds=time.monotonic() - started, **memory()))
        while True:
            request = connection.recv()
            if request is None:
                break
            result = generate(
                model,
                tokenizer,
                request,
                config,
                collect_logprobs=config.get("collect_logprobs", True),
            )
            connection.send(dict(result=result))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(dict(error=traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        connection.close()


class ModelPool:
    def __init__(self, config, adapter=None):
        if config.get("runtime_backend") != "persistent-v1":
            raise ValueError("Persistent backend must be declared in the protocol")
        if importlib.metadata.version("mini-swe-agent") != config["mini_swe_agent_version"]:
            raise ValueError("mini-swe-agent version differs from the frozen protocol")
        from ..run import check_memory

        check_memory(config)
        self.config, self.adapter = dict(config), adapter
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(
            target=serve, args=(child, self.config, adapter), daemon=True
        )
        self.process.start()
        child.close()
        try:
            self.ready = self.receive(180)
            if not self.ready.get("ready"):
                raise RuntimeError("Model worker did not initialize")
        except BaseException:
            self.close()
            raise

    def receive(self, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.connection.poll(min(1, max(0, end - time.monotonic()))):
                message = self.connection.recv()
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message
            if not self.process.is_alive():
                raise RuntimeError(f"Model worker exited {self.process.exitcode}")
        self.close()
        raise TimeoutError("Persistent model request exceeded its time budget")

    def factory(self, config, config_path, adapter, directory, seed):
        if config != self.config or adapter != self.adapter:
            raise ValueError("Worker model/config differs from the episode protocol")
        return PersistentModel(config, config_path, adapter, directory, seed, pool=self)

    def close(self):
        if self.process.is_alive():
            try:
                self.connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
            self.process.join(10)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(10)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class PersistentModel(LocalQLoRAModel):
    def __init__(self, *args, pool, **kwargs):
        super().__init__(*args, **kwargs)
        self.pool = pool

    def check_memory(self):
        # Admission was checked before loading the resident model. Applying the
        # cold-start free-memory threshold again would count the same model twice.
        if not self.pool.process.is_alive():
            raise RuntimeError("Resident model worker exited")

    def generate_request(self, request_path, output_path, remaining):
        self.pool.connection.send(read_json(request_path))
        result = self.pool.receive(min(remaining, self.config["agent_wall_time_seconds"]))["result"]
        result["runtime_backend"] = "persistent-v1"
        write_json(output_path, result)
