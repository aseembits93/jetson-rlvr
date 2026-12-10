"""Paired repair scores and sampled on-policy update diagnostics."""

import math
from statistics import mean
from ..core import advantages
from ..evaluation_stats import interval


def comparison(before, after, rewards):
    """Each item is one trajectory's token log probabilities, in turn order."""
    if not (len(before) == len(after) == len(rewards)):
        raise ValueError("Mismatched diagnostic trajectories")
    adv = advantages(rewards)
    changes, kls, ratios = [], [], []
    for old, new in zip(before, after):
        if not old or len(old) != len(new):
            raise ValueError("Mismatched or empty token log probabilities")
        delta = [b - a for a, b in zip(old, new)]
        if not all(math.isfinite(x) for x in delta):
            raise ValueError("Nonfinite policy change")
        changes.append(mean(delta))
        kls.append(mean(math.expm1(x) - x for x in delta))
        ratios.append(mean(math.exp(x) for x in delta))
    best = max(rewards)
    return dict(
        trajectory_logprob_changes=changes,
        advantage_weighted_logprob_change=mean(a * d for a, d in zip(adv, changes)),
        unclipped_surrogate_change=mean(a * (r - 1) for a, r in zip(adv, ratios)),
        sampled_kl_estimate=mean(kls),
        best_reward_logprob_change=mean(d for d, r in zip(changes, rewards) if r == best),
    )


def compare_probe(base, tuned):
    fields = ("instance", "input_seed", "generation_seed", "config_sha256")
    if len(base) != len(tuned) or not base:
        raise ValueError("Incomplete paired probe")
    if any(any(a[k] != b[k] for k in fields) for a, b in zip(base, tuned)):
        raise ValueError("Probe programs, seeds, or budgets are not paired")
    a, b = mean(x["reward"] for x in base), mean(x["reward"] for x in tuned)
    differences = [y["reward"] - x["reward"] for x, y in zip(base, tuned)]
    return dict(
        diagnostic_only=True,
        pairs=len(base),
        base=a,
        rl=b,
        difference=b - a,
        relative_percent=(b - a) / a * 100 if a else None,
        fully_correct_base=sum(x["reward"] == 1 for x in base),
        fully_correct_rl=sum(x["reward"] == 1 for x in tuned),
        pair_differences=differences,
        exploratory_difference_ci95=interval({"development_programs": differences}),
        uncertainty_note="Paired bootstrap over development programs, one generation seed each; not a final benchmark claim",
        wins=sum(y["reward"] > x["reward"] for x, y in zip(base, tuned)),
        ties=sum(y["reward"] == x["reward"] for x, y in zip(base, tuned)),
        losses=sum(y["reward"] < x["reward"] for x, y in zip(base, tuned)),
    )


def compare_training(base, tuned):
    from ..evaluation_stats import interval

    result = compare_probe(base, tuned)
    differences = {}
    for a, b in zip(base, tuned):
        differences.setdefault(a["instance"]["id"], []).append(b["reward"] - a["reward"])
    result.pop("exploratory_difference_ci95")
    result.update(
        difference_ci95=interval(differences),
        programs=len(differences),
        seed_pairs_per_program={k: len(v) for k, v in differences.items()},
        uncertainty_note="Paired seed bootstrap within each fixed training program; excludes training-run variance and unseen-program generalization",
    )
    return result
