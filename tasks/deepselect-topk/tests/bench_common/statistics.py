"""Confidence intervals across independent paired trials."""
import math
import statistics

# Two-sided 95% Student-t critical values for 2..30 degrees of freedom.
T95 = (4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
       2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093,
       2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def interval(values, threshold):
    if len(values) < 3 or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("need at least three finite positive independent trials")
    logs = list(map(math.log, values))
    mean = statistics.mean(logs)
    margin = T95[min(len(logs) - 3, len(T95) - 1)] * statistics.stdev(logs) / math.sqrt(len(logs))
    lower, upper = math.exp(mean - margin), math.exp(mean + margin)
    return {"estimate": math.exp(mean), "lower_95": lower, "upper_95": upper,
            "threshold": threshold, "trials": values,
            "status": "passed" if lower >= threshold else "failed" if upper < threshold else "inconclusive"}
