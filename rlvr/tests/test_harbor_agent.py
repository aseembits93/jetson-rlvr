"""CPU-only process-boundary checks for Harbor's local mini agent adapter."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("harbor"), "requires the Harbor environment")
class HarborAgentTests(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, source, returncode=0, repair=False):
        from harbor.models.agent.context import AgentContext
        from rlvr.core import ROOT, read_json
        from rlvr.harbor_agent import MiniQLoRAAgent

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Exercise a real child process without loading a model or CUDA.
            # Its data is a diagnostic fixture, never an evaluation episode.
            worker = root / "diagnostic-policy"
            sample = dict(
                source=source,
                exit_status="Submitted",
                turns=[dict(prompt_ids=[10, 11], completion_ids=[12, 13, 14])],
            )
            worker.write_text(
                f"#!{sys.executable}\n"
                "import json, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                'output = pathlib.Path(args[args.index("--output") + 1])\n'
                "output.mkdir()\n"
                '(output / "invocation.json").write_text(json.dumps(args))\n'
                f'(output / "sample.json").write_text({json.dumps(sample)!r})\n'
                f"sys.exit({returncode})\n"
            )
            worker.chmod(0o700)

            class ArtifactEnvironment:
                uploads = []

                async def upload_file(self, source_path, target_path):
                    self.uploads.append((target_path, Path(source_path).read_text()))

            environment = ArtifactEnvironment()
            context = AgentContext()
            if repair:
                from rlvr.repair.benchmark import instances, instruction as repair_instruction

                spec = instances("pilot")[0]
                spec_path = root / "instance.json"
                spec_path.write_text(json.dumps(spec))
            agent = MiniQLoRAAgent(
                logs_dir=root / "agent",
                model_name="diagnostic",
                skip_model_parsing=True,
                training_config=ROOT
                / ("rlvr/configs/jetson-repair.json" if repair else "rlvr/configs/jetson-3b.json"),
                task_id="vector-add" if repair else "deepselect-topk",
                generation_seed=400001009,
                repair_spec_path=spec_path if repair else None,
                adapter="/diagnostic/frozen-adapter",
                policy_python=str(worker),
            )
            instruction = (
                repair_instruction(spec)
                if repair
                else (ROOT / "tasks/deepselect-topk/instruction.md").read_text()
            )
            if returncode:
                with self.assertRaisesRegex(RuntimeError, f"worker exited {returncode}"):
                    await agent.run(instruction, environment, context)
                self.assertEqual(environment.uploads, [])
                self.assertFalse((root / "agent/policy.json").exists())
                return

            await agent.run(instruction, environment, context)
            self.assertEqual(len(environment.uploads), 1)
            target, artifact = environment.uploads[0]
            self.assertEqual(target, "/app/submission.cu" if repair else "/app/submission.py")
            if source is None:
                self.assertTrue(
                    artifact.startswith(
                        "// invalid artifact" if repair else "# Invalid final artifact:"
                    )
                )
            else:
                self.assertEqual(artifact, source)
            self.assertEqual(context.n_input_tokens, 2)
            self.assertEqual(context.n_output_tokens, 3)
            self.assertEqual(context.n_cache_tokens, 0)
            self.assertEqual(context.metadata["artifact_valid"], source is not None)
            self.assertEqual(context.metadata["generation_seed"], 400001009)
            self.assertEqual(context.metadata["adapter"], "/diagnostic/frozen-adapter")
            self.assertEqual(
                context.metadata["system_prompt_version"],
                "cuda-repair-v1" if repair else "cuda-ready-v2",
            )
            self.assertEqual(read_json(root / "agent/policy.json"), context.metadata)
            args = read_json(root / "agent/mini-episode/invocation.json")
            if repair:
                self.assertEqual(args[:3], ["-u", "-m", "rlvr.repair.rollout"])
                self.assertEqual(args[args.index("--spec") + 1], str(spec_path.resolve()))
            else:
                self.assertEqual(args[:4], ["-u", "-m", "rlvr.mini_rollout", "episode"])
            self.assertEqual(args[args.index("--seed") + 1], "400001009")
            self.assertEqual(args[args.index("--adapter") + 1], "/diagnostic/frozen-adapter")

    async def test_completed_episode_preserves_artifact_and_provenance(self):
        await self.exercise("def topk(x, k):\n    return None\n")

    async def test_invalid_artifact_remains_a_scored_attempt(self):
        await self.exercise(None)

    async def test_worker_failure_never_becomes_an_agent_artifact(self):
        await self.exercise(None, returncode=17)

    async def test_repair_episode_uses_frozen_spec_and_cuda_artifact(self):
        await self.exercise("// CUDA diagnostic fixture\n", repair=True)

    async def test_invalid_repair_is_a_scored_attempt(self):
        await self.exercise(None, repair=True)


if __name__ == "__main__":
    unittest.main()
