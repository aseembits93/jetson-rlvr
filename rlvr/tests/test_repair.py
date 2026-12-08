import copy
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

from rlvr.core import load_config, ROOT
from rlvr.repair.benchmark import (
    BEGIN,
    END,
    FAMILIES,
    TASKS,
    VERSION,
    body,
    cases,
    digest,
    instances,
    policy,
    prepare_workspace,
    source,
    validate_report,
)
from rlvr.repair.evaluate import summarize


class RepairProtocolTests(unittest.TestCase):
    def test_workspace_has_no_oracle_and_preserves_scaffold(self):
        spec = instances("train")[0]
        with tempfile.TemporaryDirectory() as temp:
            prepare_workspace(temp, spec)
            self.assertEqual(
                {p.name for p in Path(temp).iterdir()},
                {"submission.cu", "instruction.md", "check.py", "apply_kernel.py"},
            )
            self.assertNotIn("seed", (Path(temp) / "check.py").read_text())
            subprocess.run(
                [sys.executable, "apply_kernel.py"],
                cwd=temp,
                input=body(spec, True),
                text=True,
                check=True,
                capture_output=True,
            )
            self.assertEqual((Path(temp) / "submission.cu").read_text(), source(spec, True))
        candidate = source(spec, True)
        self.assertTrue(policy(candidate, spec)[0])
        self.assertFalse(
            policy(candidate.replace("cudaDeviceSynchronize()", "cudaDeviceReset()"), spec)[0]
        )
        for bad in (
            "#include <stdio.h>",
            'asm("trap;");',
            'printf("1");',
            "float *p = out;",
            "out[0] = secret;",
        ):
            before, rest = candidate.split(BEGIN)
            _, after = rest.split(END)
            self.assertFalse(policy(before + BEGIN + bad + "\n" + END + after, spec)[0], bad)

    def test_heldout_programs_change_kernel_structure(self):
        trained = {body(s) for s in instances("train") + instances("pilot")}
        for spec in instances("test"):
            self.assertNotIn(body(spec), trained)
            self.assertTrue(policy(source(spec, True), spec)[0])
        self.assertEqual(
            load_config(ROOT / "rlvr/configs/jetson-repair.json")["reward_mode"], VERSION
        )

    def test_full_deck_reward_cannot_use_prefix_or_forged_score(self):
        spec = instances("train")[0]
        candidate = source(spec, True)
        seed = 77
        deck = cases(spec["task"], seed)
        ledger = [dict(id=c["id"], family=c["family"], passed=c["family"] == "small") for c in deck]
        report = dict(
            version=VERSION,
            source_sha256=digest(candidate),
            instance=spec,
            seed=seed,
            policy_valid=True,
            cases=ledger,
            family_scores={"small": 1, "irregular": 0, "values": 0},
            reward=1 / 3,
            fully_correct=False,
        )
        self.assertAlmostEqual(validate_report(report, candidate, spec, seed), 1 / 3)
        for change in ("prefix", "reward", "seed", "full"):
            changed = copy.deepcopy(report)
            if change == "prefix":
                changed["cases"] = changed["cases"][:8]
            if change == "reward":
                changed["reward"] = 1
            if change == "seed":
                changed["seed"] = 78
            if change == "full":
                changed["fully_correct"] = True
            with self.assertRaises(ValueError):
                validate_report(changed, candidate, spec, seed)

    def test_oracle_inputs_cover_signed_values_ties_and_large_launches(self):
        for task in TASKS:
            deck = cases(task, 101)
            self.assertEqual(len(deck), 24)
            self.assertEqual(
                {f: sum(c["family"] == f for c in deck) for f in FAMILIES},
                dict.fromkeys(FAMILIES, 8),
            )
            self.assertGreater(max(c["rows"] for c in deck), 256)
            self.assertNotEqual([c["input"] for c in deck], [c["input"] for c in cases(task, 102)])
        ties = next(c for c in cases("row-argmax", 101) if c["id"] == "values-1")
        self.assertEqual(ties["expected"], [0] * ties["rows"])

    def test_paired_stats_keep_program_repeats_together_and_require_all_episodes(self):
        rows = []
        for spec in instances("test"):
            for repeat in range(3):
                for policy_name in ("base", "rl"):
                    score = 0.25 + (spec["variant"] * 0.1 if policy_name == "rl" else 0)
                    rows.append(
                        dict(
                            instance=spec,
                            repeat=repeat,
                            policy=policy_name,
                            reward=score,
                            fully_correct=False,
                            policy_valid=True,
                            turns=3,
                            family_scores=dict.fromkeys(FAMILIES, score),
                        )
                    )
        result = summarize(rows, rows)
        self.assertAlmostEqual(result["difference"], 0.15)
        self.assertEqual(
            result["tasks"]["vector-add"]["program_pair_differences"],
            [0, 0.09999999999999998, 0.2, 0.30000000000000004],
        )
        self.assertEqual(len(result["tasks"]["vector-add"]["program_pair_differences"]), 4)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], rows)


if __name__ == "__main__":
    unittest.main()
