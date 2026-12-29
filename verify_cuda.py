"""Review saved phase 6 measurements without importing torch."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from bench_decode import SHAPES


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def timings(values, count):
    require(len(values) == count and all(math.isfinite(x) and x > 0 for x in values),
            "invalid timing series")
    return median(values)


def attention(report):
    require(report["source"] == hashlib.sha256(Path("attention.cu").read_bytes()).hexdigest(),
            "kernel source differs from the measured source")
    checks = report["checks"]
    lengths = (1, 2, 15, 16, 17, 31, 32, 63, 127, 128, 129, 511, 1025, 2048, 2560)
    require([(r["batch"], r["length"]) for r in checks] ==
            [(b, n) for b in (1, 3, 16) for n in lengths], "missing numerical case")
    for name in ("fp32_error", "torch_error"):
        require(all(math.isfinite(c[name]) and c[name] >= 0 for c in checks), "invalid error")
        print("Maximum", name, max(c[name] for c in checks))
    expected = [(b, n) for b in (1, 4, 16) for n in (64, 128, 512, 2048, 2560)]
    require([(r["batch"], r["length"]) for r in report["timings"]] == expected,
            "missing attention profile")
    for r in report["timings"]:
        a, b = [timings(r[name+"_us"], 9) for name in ("torch", "cuda")]
        require(r["torch_bytes"] >= r["cuda_bytes"] > 0, "invalid allocation metrics")
        print(f"{r['batch']} x {r['length']}: {a:.2f} / {b:.2f} us, {a/b:.2f}x")


def decode(report, cutoff):
    if "source" in report:
        require(report["source"] == hashlib.sha256(Path("attention.cu").read_bytes()).hexdigest(),
                "kernel source differs from the measured source")
    missing = [k for k in ("torch_graph", "cuda_graph", "source") if k not in report]
    if missing:
        # Older reports predate this metadata; say so instead of assuming the documented settings.
        print("Provenance not recorded in this report:", ", ".join(missing))
    # Only the historical matched report predates both graph fields.
    legacy = cutoff == 128 and all(k not in report for k in ("cuda_graph", "torch_graph", "source"))
    require(legacy or (report.get("cuda_graph") == cutoff and report.get("torch_graph") == 128),
            "unexpected or missing replay limits")
    require([tuple(c["lengths"]) for c in report["cases"]] == SHAPES, "missing model case")
    total, outside, peak = 0, 0, 0
    for case in report["cases"]:
        n = len(case["lengths"])
        rows = case["rows"]
        require(len(rows) == 8 and len(case["checks"]) == 12, "incomplete decode trial")
        for i, r in enumerate(rows):
            name = ("torch", "cuda")[(i//2 + i%2) % 2]
            require((r["backend"], r["pair"]) == (name, i//2), "incorrect trial order")
            require(len(r["ids"]) == 13 and all(len(seq) == n for seq in r["ids"])
                    and r["ids"] == rows[0]["ids"], "generated tokens differ")
        for i, check in enumerate(case["checks"]):
            require(check["reference"] == check["direct"] == rows[0]["ids"][i+1],
                    "teacher-forced and greedy outputs differ")
            require(0 <= check["outside"] <= n * 151936 and
                    math.isfinite(check["max_abs"]) and math.isfinite(check["kl"]),
                    "invalid model diagnostics")
            peak = max(peak, check["max_abs"])
            outside += check["outside"]
            total += n*151936
        a, b = [12000*n/timings([r["decode_ms"] for r in rows if r["backend"] == name], 4)
                for name in ("torch", "cuda")]
        print(f"{case['lengths']}: {a:.2f} / {b:.2f} tok/s, {b/a:.2f}x")
    limit = report.get("cuda_graph", "unknown")
    print(f"CUDA graph limit {limit}. Tokens match for 12 decode steps. Logits outside tolerance: "
          f"{outside}/{total}. Peak absolute error {peak}.")
    return outside


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="fail on any logit tolerance miss")
    args = parser.parse_args()

    def load(name):
        return json.loads(Path(f"results/cuda_{name}.json").read_text())

    attention(load("attention"))
    records = load("activations")
    if isinstance(records, list):
        print("Provenance not recorded for the activation trace: source")
    else:
        require(records["source"] == hashlib.sha256(Path("attention.cu").read_bytes()).hexdigest(),
                "activation kernel source mismatch")
        records = records["records"]
    require([r["layer"] for r in records] == list(range(24))*18, "missing layer")
    for name in ("torch", "cuda"):
        print(name, "mean layer RMSE vs FP32", mean(r[name]["rmse"] for r in records))
    matched = decode(load("decode"), 128)
    extended = decode(load("replay"), 2560)
    if args.strict and (matched or extended):
        raise SystemExit("Strict logit parity failed")


if __name__ == "__main__":
    main()
