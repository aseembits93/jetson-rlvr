"""Local SSH dispatcher. No private keys leave the user's computer.

Source/configuration archives are frozen before this process starts. T4 trains
independently; a sleeping/offline local computer only delays setup or handoff.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

from ..core import read_json, write_json
from .conformance import compare as compare_conformance


class Offline(Exception):
    pass


class Dispatcher:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.plan = read_json(self.root / "deployment-plan.json")
        self.path = self.root / "dispatcher-state.json"
        self.state = read_json(self.path) if self.path.exists() else dict(status="starting")

    def status(self, **fields):
        self.state.update(fields, updated=datetime.datetime.now(datetime.timezone.utc).isoformat())
        write_json(self.path, self.state)

    def ssh(self, device):
        endpoint = read_json(self.root / "connections.json")[device]
        args = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
        ]
        if endpoint.get("key"):
            args += ["-i", endpoint["key"]]
        if endpoint.get("address"):
            args += ["-o", "Hostname=" + endpoint["address"]]
        return [*args, endpoint["host"]]

    def command(self, device, args, *, data=None, timeout=60):
        result = subprocess.run(
            [*self.ssh(device), shlex.join(map(str, args))],
            input=data,
            capture_output=True,
            timeout=timeout,
        )
        if result.returncode == 255:
            raise Offline(result.stderr.decode(errors="replace")[-1200:])
        if result.returncode:
            raise RuntimeError(f"{device}: " + result.stderr.decode(errors="replace")[-2000:])
        return result.stdout

    def python(self, device, code, *args, data=None, timeout=60):
        return self.command(device, ["python3", "-c", code, *args], data=data, timeout=timeout)

    def remote_json(self, device, path):
        output = self.python(
            device,
            'from pathlib import Path;import sys; p=Path(sys.argv[1]); print(p.read_text() if p.exists() else "null")',
            path,
        )
        return json.loads(output)

    def put_json(self, device, path, value):
        self.python(
            device,
            'from pathlib import Path;import sys; p=Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); q=p.with_suffix(p.suffix+".tmp"); q.write_bytes(sys.stdin.buffer.read()); q.replace(p)',
            path,
            data=(json.dumps(value, indent=2) + "\n").encode(),
        )

    def put_file(self, device, local, remote):
        self.python(
            device,
            "from pathlib import Path;import sys; p=Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(sys.stdin.buffer.read())",
            remote,
            data=Path(local).read_bytes(),
            timeout=180,
        )

    def deploy(self, device):
        target = self.plan[device]
        root = target["root"]
        expected = self.plan["source_commit"]
        existing = self.remote_json(device, root + "/deployment.json")
        config = read_json(self.root / (device + "-config.json"))
        if existing:
            if (
                existing["source_commit"] != expected
                or self.remote_json(device, root + "/config.json") != config
            ):
                raise ValueError("Existing deployment differs from the frozen plan")
            return
        self.status(status="preparing", phase="deploy_" + device)
        self.command(device, ["mkdir", "-p", root + "/src"])
        self.put_file(device, self.root / "source.tar", root + "/source.tar")
        self.python(
            device,
            "from pathlib import Path;import hashlib,sys; p=Path(sys.argv[1]); assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[2]",
            root + "/source.tar",
            self.plan["archive_sha256"],
        )
        self.command(device, ["tar", "-xf", root + "/source.tar", "-C", root + "/src"])
        self.put_json(device, root + "/config.json", config)
        self.put_json(
            device,
            root + "/deployment.json",
            dict(source_commit=expected, archive_sha256=self.plan["archive_sha256"]),
        )

    def start(self, device):
        root = self.plan[device]["root"]
        python = self.plan[device]["python"]
        state = self.remote_json(device, root + "/supervisor-state.json")
        if state:
            if state["status"] == "failed":
                raise RuntimeError(device + " supervisor failed: " + state.get("error", ""))
            return
        code = """from pathlib import Path
import os,sys,subprocess,json,datetime
root=Path(sys.argv[1]);python=sys.argv[2];device=sys.argv[3]
if (root/"launch.json").exists():raise RuntimeError("Launch exists without supervisor state; inspect manually")
env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync",TOKENIZERS_PARALLELISM="false",PYTHONUNBUFFERED="1")
with (root/"supervisor.log").open("xb") as log:
 p=subprocess.Popen([python,"-u","-m","rlvr.learning.long_supervise","--root",str(root),"--device",device],cwd=root/"src",env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/"launch.json").write_text(json.dumps(dict(pid=p.pid,started=datetime.datetime.now(datetime.timezone.utc).isoformat()))+"\\n")
"""
        self.python(device, code, root, python, device)

    def wait_result(self, device, relative):
        root = self.plan[device]["root"]
        while True:
            result = self.remote_json(device, root + "/" + relative)
            if result:
                return result
            state = self.remote_json(device, root + "/supervisor-state.json")
            if state and state["status"] == "failed":
                raise RuntimeError(device + " supervisor failed: " + state.get("error", ""))
            self.status(status="waiting", phase=device + "_" + relative, remote_state=state)
            time.sleep(30)

    def transfer_base(self):
        root = self.plan["t4"]["root"]
        cfg = read_json(self.root / "t4-config.json")
        marker = self.remote_json("t4", root + "/base-transfer.json")
        if marker:
            if marker["files"] != cfg["frozen_base_files"]:
                raise ValueError("Transferred base manifest changed")
            return
        self.status(status="transferring", phase="exact_jetson_nf4_weights_to_t4")
        self.command("t4", ["mkdir", "-p", root + "/base-staging"])
        source = [
            *self.ssh("jetson"),
            shlex.join(
                [
                    "tar",
                    "-C",
                    self.plan["jetson"]["base_cache"],
                    "-cf",
                    "-",
                    *cfg["frozen_base_files"],
                ]
            ),
        ]
        destination = [
            *self.ssh("t4"),
            shlex.join(["tar", "-xf", "-", "-C", root + "/base-staging"]),
        ]
        with (self.root / "base-transfer.log").open("ab") as log:
            sender = subprocess.Popen(source, stdout=subprocess.PIPE, stderr=log)
            receiver = subprocess.Popen(destination, stdin=sender.stdout, stdout=log, stderr=log)
            sender.stdout.close()
            try:
                received = receiver.wait(timeout=7200)
                sent = sender.wait(timeout=60)
            except BaseException:
                sender.kill()
                receiver.kill()
                sender.wait()
                receiver.wait()
                raise
            if received or sent:
                raise Offline(
                    "Base transfer interrupted; partial data stays in task staging directory"
                )
        code = """from pathlib import Path
import sys,json
root=Path(sys.argv[1]);sys.path.insert(0,str(root/"src"))
from rlvr.frozen_base import verify
cfg=json.loads((root/"config.json").read_text());staging=root/"base-staging"
verify({**cfg,"frozen_base_cache":str(staging)})
if (root/"base").exists():verify(cfg)
else:staging.rename(root/"base")
(root/"base-transfer.json").write_text(json.dumps(dict(files=cfg["frozen_base_files"],source="Jetson pinned NF4 cache"),indent=2)+"\\n")
"""
        self.python("t4", code, root, timeout=300)

    def handoff(self):
        t4 = self.plan["t4"]["root"]
        jetson = self.plan["jetson"]["root"]
        ready = self.remote_json("jetson", jetson + "/FINAL_READY.json")
        if ready:
            return
        handoff = self.wait_result("t4", "experiment/handoff.json")
        selected = handoff["selected"]
        self.status(
            status="transferring",
            phase="selected_adapter_to_jetson",
            selected_rollouts=selected["rollouts"],
        )
        adapter = selected["adapter"]
        if adapter:
            path = Path(adapter)
            if not path.is_relative_to(Path(t4) / "experiment/training"):
                raise ValueError("Unexpected selected adapter location")
            local = self.root / "selected-adapter"
            local.mkdir(exist_ok=True)
            for name in ("adapter_config.json", "adapter_model.safetensors", "metadata.json"):
                data = self.command("t4", ["cat", str(path / name)], timeout=180)
                (local / name).write_bytes(data)
                self.put_file("jetson", local / name, jetson + "/selected-adapter/" + name)
            if (
                hashlib.sha256((local / "adapter_model.safetensors").read_bytes()).hexdigest()
                != selected["weights_sha256"]
            ):
                raise ValueError("Selected adapter transfer hash mismatch")
        self.put_json("jetson", jetson + "/handoff.json", handoff)
        self.put_json(
            "jetson",
            jetson + "/FINAL_READY.json",
            dict(adapter=bool(adapter), selected_weights_sha256=selected["weights_sha256"]),
        )
        write_json(self.root / "handoff.json", handoff)

    def run(self):
        self.deploy("t4")
        self.start("t4")
        while True:
            try:
                self.deploy("jetson")
                self.start("jetson")
                self.transfer_base()
                t4 = self.wait_result("t4", "conformance/result.json")
                jetson = self.wait_result("jetson", "conformance/result.json")
                conformance = compare_conformance(t4, jetson)
                write_json(self.root / "conformance-comparison.json", conformance)
                self.wait_result("jetson", "preflight/result.json")
                target = self.plan["t4"]["root"]
                self.put_json("t4", target + "/jetson-conformance.json", jetson)
                self.put_json(
                    "t4",
                    target + "/READY.json",
                    dict(conformance=conformance, base_files_verified=True),
                )
                self.handoff()
                result = self.wait_result("jetson", "final/summary.json")
                write_json(self.root / "final-summary.json", result)
                self.status(status="complete", phase="finished", summary=result)
                return
            except (Offline, subprocess.TimeoutExpired) as error:
                self.status(status="waiting_for_connection", error=str(error))
                time.sleep(60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    args = parser.parse_args()
    root = Path(args.directory).resolve()
    lock = (root / "dispatcher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    runner = Dispatcher(root)
    try:
        runner.run()
    except BaseException as error:
        runner.status(status="failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
