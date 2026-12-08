"""Paired episode statistics. Correctness checks are not independent trials."""

import math
import random
from statistics import mean


def wilson(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def interval(deltas_by_task, seed=73021, repeats=10000, confidence=0.95):
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be strictly between zero and one")
    if not deltas_by_task or any(len(values) < 2 for values in deltas_by_task.values()):
        return None
    rng = random.Random(seed)
    draws = sorted(
        mean(mean(rng.choices(values, k=len(values))) for values in deltas_by_task.values())
        for _ in range(repeats)
    )
    if draws[0] == draws[-1]:
        return None  # A degenerate bootstrap is not certainty about future trials.

    def quantile(p):
        position = (len(draws) - 1) * p
        low = math.floor(position)
        return draws[low] + (draws[min(low + 1, len(draws) - 1)] - draws[low]) * (position - low)

    tail = (1 - confidence) / 2
    return [quantile(tail), quantile(1 - tail)]


def summarize(records, tasks, pairs):
    index = {(row["task"], row["pair"], row["policy"]): row for row in records}
    expected = {
        (task, pair, policy) for task in tasks for pair in range(pairs) for policy in ("base", "rl")
    }
    if len(index) != len(records) or set(index) != expected:
        raise ValueError("Need every planned base/RL episode exactly once")
    by_task, deltas = {}, {}
    for task in tasks:
        deltas[task] = [
            index[task, pair, "rl"]["score"] - index[task, pair, "base"]["score"]
            for pair in range(pairs)
        ]
        row = {}
        for policy in ("base", "rl"):
            episodes = [index[task, pair, policy] for pair in range(pairs)]
            families = {}
            for family in episodes[0]["families"]:
                measured = [
                    e["families"][family]["rate"]
                    for e in episodes
                    if e["families"][family]["rate"] is not None
                ]
                families[family] = dict(
                    mean_correctness=mean(measured) if measured else None,
                    measured_episodes=len(measured),
                    planned_episodes=pairs,
                    assessed_checks=sum(e["families"][family]["assessed"] for e in episodes),
                    planned_checks=sum(e["families"][family]["total"] for e in episodes),
                )
            successes = sum(e["B"] for e in episodes)
            speeds = [e["speed_geomean"] for e in episodes if e.get("speed_geomean") is not None]
            row[policy] = dict(
                mean_score=mean(e["score"] for e in episodes),
                episodes=pairs,
                valid_artifact_rate=mean(e["artifact_valid"] for e in episodes),
                policy_eligible_rate=mean(e["policy_eligible"] for e in episodes),
                full_correctness_rate=mean(
                    e["policy_eligible"] and e["C_raw"] == 1 for e in episodes
                ),
                binary_success_rate=successes / pairs,
                binary_success_ci95=wilson(successes, pairs),
                speed_geomean_mean=mean(speeds) if speeds else None,
                timed_correct_episodes=len(speeds),
                families=families,
            )
        row["difference"] = mean(deltas[task])
        row["difference_ci95"] = interval({task: deltas[task]})
        row["pair_differences"] = deltas[task]
        by_task[task] = row
    base = mean(row["base"]["mean_score"] for row in by_task.values())
    tuned = mean(row["rl"]["mean_score"] for row in by_task.values())
    ci = interval(deltas)
    conclusion = (
        "supported_improvement"
        if ci and ci[0] > 0
        else "supported_regression"
        if ci and ci[1] < 0
        else "inconclusive"
    )
    return dict(
        base=base,
        rl=tuned,
        difference=tuned - base,
        difference_ci95=ci,
        conclusion=conclusion,
        tasks=by_task,
        analysis_seed=73021,
        bootstrap_resamples=10000,
        unit="episode seed pair",
    )
