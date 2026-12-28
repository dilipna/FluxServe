"""Aggregate raw independent batches. Inter-token samples are batch steps."""
from math import ceil, isfinite


def percentile(values, q):
    """Nearest rank, inclusive of the largest observation."""
    if not values or not 0 < q <= 1:
        raise ValueError("expected samples and a quantile in (0, 1]")
    return sorted(values)[ceil(len(values) * q) - 1]


def summarize(rows):
    if not rows:
        raise ValueError("no measurements")
    b = rows[0]["batch"]
    n = len(rows[0]["step_ms"])
    p = rows[0]["prompt"]
    if min(b, p) < 1 or n < 2:
        raise ValueError("invalid shape")
    first, decode = [], []
    for row in rows:
        times = row["step_ms"]
        if (row["batch"], row["prompt"], len(times)) != (b, p, n):
            raise ValueError("mixed workload")
        if any(t <= 0 or not isfinite(t) for t in times):
            raise ValueError("invalid timing")
        first.append(times[0])
        decode.extend(times[1:])
    result = {
        "batches": len(rows),
        "output_tokens": b * n * len(rows),
        "output_tok_s": 1000 * b * n * len(rows) / (sum(first) + sum(decode)),
        "decode_tok_s": 1000 * b * len(decode) / sum(decode),
        "peak_allocated_mib": max(r["peak_bytes"] for r in rows) / 2**20,
    }
    for label, samples in [("ttft", first), ("itl", decode)]:
        for q in (50, 95, 99):
            result[f"{label}_p{q}_ms"] = percentile(samples, q / 100)
    return {k: round(v, 3) for k, v in result.items()}
