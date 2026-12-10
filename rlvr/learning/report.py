"""Recompute the published paired results without a GPU or model download."""

import argparse
from pathlib import Path
from statistics import mean

from ..core import ROOT, read_json
from .long_run import compare_rows


def check(directory):
    directory = Path(directory)
    summary = read_json(directory / "summary.json")
    results = {}
    for split, expected in (("development", 16), ("test", 64)):
        base = read_json(directory / f"base-{split}.json")
        tuned = read_json(directory / f"selected_rl-{split}.json")
        if len(base) != expected or len(tuned) != expected:
            raise ValueError("Published evaluation has missing episodes")
        result = compare_rows(base, tuned)
        recorded = summary["comparisons"][split]
        for key in (
            "base",
            "rl",
            "difference",
            "relative_percent",
            "fully_correct_base",
            "fully_correct_rl",
            "wins",
            "ties",
            "losses",
            "difference_ci95",
        ):
            if result[key] != recorded[key]:
                raise ValueError(f"Published {split} {key} differs from its episode records")
        results[split] = result
    training = read_json(directory / "training.json")
    if len(training) != 250 or sum(len(x["rewards"]) for x in training) != 2000:
        raise ValueError("Incomplete published training history")
    if sum(x["updates"] for x in training) != summary["accepted_updates"]:
        raise ValueError("Published optimizer update count differs")
    return results, [
        mean(v for x in training[i : i + 25] for v in x["rewards"]) for i in range(0, 250, 25)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "experiments/duration/results")
    args = parser.parse_args()
    results, windows = check(args.directory)
    for split, result in results.items():
        print(
            f"{split}: {result['base']:.6f} -> {result['rl']:.6f}, "
            f"{result['relative_percent']:+.2f}%, "
            f"paired 95% interval {result['difference_ci95']}"
        )
    print("Training reward per consecutive 200 rollouts:", [round(x, 6) for x in windows])


if __name__ == "__main__":
    main()
