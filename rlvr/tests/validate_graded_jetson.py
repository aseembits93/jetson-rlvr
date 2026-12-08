"""Opt-in full-task CUDA diagnostics. Never consumed as RL examples."""

import argparse
from pathlib import Path
from rlvr.core import ROOT, load_config, read_json, validate_report, write_json
from rlvr.verifier import grade


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(ROOT / "rlvr/configs/jetson.json")
    assert config["reward_mode"] == "graded-v1" and config["grader_profile"] == "jetson"
    contour = (ROOT / "rlvr/probes/partial_contours.py").read_text()
    policy = contour.replace(
        "def find_contours(mask):",
        "def find_contours(mask):\n    if tuple(mask.shape)==(1,1):\n        return mask.sum()",
    )
    mutation = contour.replace(
        "o[0]=0; o[1]=0; c[0]=0; c[1]=0;",
        "((unsigned char*)x)[0] ^= 255; o[0]=0; o[1]=0; c[0]=0; c[1]=0;",
    )
    mutation = mutation.replace(
        "    return p,o,h,c", "    raise ValueError('diagnostic error after a CUDA write')"
    )
    controls = [
        ("topk-partial", "deepselect-topk", (ROOT / "rlvr/probes/partial_topk.py").read_text()),
        ("contours-partial", "opencv-contours", contour),
        ("contours-late-policy", "opencv-contours", policy),
        ("contours-mutation-error", "opencv-contours", mutation),
    ]
    summary = {}
    for name, task, source in controls:
        candidate = output / f"{name}.py"
        candidate.write_text(source)
        result = output / f"{name}.json"
        if not result.exists():
            grade(config, task, candidate, result, 42)
        r = read_json(result)
        reward = validate_report(r, source, task, "graded-v1")
        c = r["correctness"]
        assert c["complete"] and c["attempted"] == c["total"]
        if name.endswith("partial"):
            assert (
                0 < reward < 0.8
                and r["submission_policy"]["status"] == "passed"
                and r["reward"] == 0
            )
            rows = r["correctness_cases"]
            first_bad = next(i for i, row in enumerate(rows) if not row["passed"])
            assert any(row["passed"] for row in rows[first_bad + 1 :])
        else:
            assert reward == 0 and r["submission_policy"]["status"] == "failed"
            assert any(row["policy_violation"] for row in r["correctness_cases"])
            if name == "contours-late-policy":
                assert c["passed"] > 0
        summary[name] = dict(
            correctness=c,
            policy=r["submission_policy"]["status"],
            reward=reward,
            binary=r["reward"],
        )
        write_json(output / "summary.json", summary)
        print(name, summary[name], flush=True)


if __name__ == "__main__":
    main()
