"""CPU-only process-boundary checks for Harbor's local mini agent adapter."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("harbor"), "requires the Harbor environment")
class HarborAgentTests(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, source, returncode=0, repair=True):
        from harbor.models.agent.context import AgentContext
        from rlvr.core import ROOT, read_json
        from rlvr.harbor_agent import MiniQLoRAAgent

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = root / "diagnostic-policy"
            sample = dict(
                source=source,
                exit_status="Submitted",
                turns=[dict(prompt_ids=[10, 11], completion_ids=[12, 13, 14])],
            )
            worker.write_text(
                f'#!{sys.executable}\nimport json, pathlib, sys\nargs = sys.argv[1:]\noutput = pathlib.Path(args[args.index("--output") + 1])\noutput.mkdir()\n(output / "invocation.json").write_text(json.dumps(args))\n(output / "sample.json").write_text({json.dumps(sample)!r})\nsys.exit({returncode})\n'
            )
            worker.chmod(448)

            class ArtifactEnvironment:
                uploads = []

                async def upload_file(self, source_path, target_path):
                    self.uploads.append((target_path, Path(source_path).read_text()))

            environment = ArtifactEnvironment()
            context = AgentContext()
            from rlvr.repair.benchmark import instances, instruction as repair_instruction

            spec = instances("pilot")[0]
            spec_path = root / "instance.json"
            spec_path.write_text(json.dumps(spec))
            agent = MiniQLoRAAgent(
                logs_dir=root / "agent",
                model_name="diagnostic",
                skip_model_parsing=True,
                training_config=ROOT / "rlvr/configs/jetson-repair-legacy.json",
                task_id="vector-add",
                generation_seed=400001009,
                repair_spec_path=spec_path,
                adapter="/diagnostic/frozen-adapter",
                policy_python=str(worker),
            )
            instruction = repair_instruction(spec)
            if returncode:
                with self.assertRaisesRegex(RuntimeError, f"worker exited {returncode}"):
                    await agent.run(instruction, environment, context)
                self.assertEqual(environment.uploads, [])
                self.assertFalse((root / "agent/policy.json").exists())
                return
            await agent.run(instruction, environment, context)
            self.assertEqual(len(environment.uploads), 1)
            target, artifact = environment.uploads[0]
            self.assertEqual(target, "/app/submission.cu")
            if source is None:
                self.assertTrue(artifact.startswith("// invalid artifact"))
            else:
                self.assertEqual(artifact, source)
            self.assertEqual(context.n_input_tokens, 2)
            self.assertEqual(context.n_output_tokens, 3)
            self.assertEqual(context.n_cache_tokens, 0)
            self.assertEqual(context.metadata["artifact_valid"], source is not None)
            self.assertEqual(context.metadata["generation_seed"], 400001009)
            self.assertEqual(context.metadata["adapter"], "/diagnostic/frozen-adapter")
            self.assertEqual(context.metadata["system_prompt_version"], "cuda-repair-v1")
            self.assertEqual(read_json(root / "agent/policy.json"), context.metadata)
            args = read_json(root / "agent/mini-episode/invocation.json")
            self.assertEqual(args[:3], ["-u", "-m", "rlvr.repair.rollout"])
            self.assertEqual(args[args.index("--spec") + 1], str(spec_path.resolve()))
            self.assertEqual(args[args.index("--seed") + 1], "400001009")
            self.assertEqual(args[args.index("--adapter") + 1], "/diagnostic/frozen-adapter")

    async def test_completed_episode_preserves_artifact_and_provenance(self):
        await self.exercise("// diagnostic CUDA artifact\n")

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
