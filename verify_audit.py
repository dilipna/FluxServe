"""Recompute the portfolio tables from archived observations, without a GPU."""
import hashlib
import json
from pathlib import Path
from statistics import median

from verify_cuda import attention, decode, require, timings


def load(name):
    return json.loads(Path("results/audit", name + ".json").read_bytes())


def correctness():
    aligned = load("aligned")
    require(len(aligned) == 9 and all("max logit error 0.00000" in x for x in aligned), "aligned run")
    kernel = load("kernel_harness")
    source = hashlib.sha256(Path("attention.cu").read_bytes()).hexdigest()
    require(kernel["compiled_source"] == {"attention.cu": source}, "compiled source")
    cases = kernel["cases"]
    require(len(cases) == 72 and all(c["finite"] and c["pass"] and not c["elementwise_fail_count"]
                                     for c in cases), "FP64 tests")
    require(len(kernel["graph_replay"]) == 6 and all(r["equals_eager"] and r["finite"]
            for r in kernel["graph_replay"]), "remaps")
    require(len(kernel["host_validation"]) == 23 and all(r["rejected"]
            for r in kernel["host_validation"]), "host validation")
    require(kernel["determinism"]["bitwise_identical"] and kernel["streams"]["bitwise_equal"], "repeat")
    print("FP64 peak", max(r["max_abs_vs_fp64"] for r in cases))
    free = load("free")
    for backend, expected in [("torch", 19), ("cuda", 17)]:
        pairs = [(a, b) for w in free["workloads"] for a, b in zip(w[backend], w["hf"], strict=True)]
        require(len(pairs) == 19 and all(len(a) == len(b) == 64 for a, b in pairs), "free-run dimensions")
        require(sum(a == b for a, b in pairs) == expected, "free-run agreement")
        print(backend, expected, "/ 19 identical")
    iso = load("isolation-torch")["results"]
    require(len(iso) == 8 and [r["first_divergence"] for r in iso if not r["identical"]] == [3], "isolation")
    oracle = load("compare")
    rows = oracle["per_case"]
    steps = sum(len(r["lengths"]) * len(r["outside_per_step"]) for r in rows)
    require(steps == 180 and all(r[b + "_vs_fp32"]["top1_agree"] == 1
            for b in ("torch", "cuda") for r in rows), "forced top-1")
    misses = oracle["outliers"]
    require(len(misses) == sum(sum(r["outside_per_step"]) for r in rows) == 74 and all(
        abs(r["torch"] - r["fp32"]) < abs(r["cuda"] - r["fp32"]) for r in misses), "outliers")
    ranks = [r["rank_in_fp32"] for r in misses]
    print("Ranks", min(ranks), max(ranks), "torch peak", max(r["torch_vs_fp32"]["max"] for r in rows))
    gravity = oracle["chat"]["default"][0]
    a, b = gravity["logits"].values()
    require(gravity["step"] == 3 and a["cuda_paged"] == b["cuda_paged"], "gravity tie")
    print("FP32 margin", abs(a["fp32"] - b["fp32"]))


def comparisons():
    for name, r in load("conditions").items():
        print(name, r["power"], min(r["sm_mhz"]), max(r["sm_mhz"]), "MHz")
    for file in ("matched", "matched-2", "replay", "replay-2"):
        print(file)
        require(decode(load(file), 128 if file.startswith("matched") else 2560) == 74, file)
    profiles(load)


def profiles(read):
    """Check the experiments common to the audit and the AC retest."""
    attention(read("attention"))
    graph = read("graph_ablation")
    require(len(graph["cases"]) == 6, "ablation cases")
    for case in graph["cases"]:
        rows = case["rows"]
        require(len(rows) == 24 and all(r["same_tokens"] for r in rows), "ablation equality")
        times = []
        for arm in ("torch@128", "cuda@128", "torch@2560", "cuda@2560"):
            trials = [r for r in rows if r["arm"] == arm]
            require(sorted(r["round"] for r in trials) == list(range(6)), "ablation order")
            values = [r["decode_ms"] for r in trials]
            times.append(timings(values, 6))
            require(times[-1] == case["median_ms"][arm], "ablation median")
            print(case["lengths"], arm, min(values), times[-1], max(values))
        print("Kernel ratios", times[0]/times[1], times[2]/times[3])
    row, = [r for r in read("sdpa_gqa")["rows"] if (r["batch"], r["length"]) == (16, 2048)]
    for name in ("project", "gqa", "direct"):
        values = row["samples"][name]
        require(timings(values, 9) == row["us"][name], "profile median")
        print(name, min(values), median(values), max(values), row["bytes"][name])
    runs = read("e2e_speed")["runs"]
    tokens = [r["workloads"]["4xshort"]["tokens"] for r in runs]
    require(len(tokens) == 6 and len(tokens[0]) == 4 and all(t == tokens[0] for t in tokens), "worker IDs")
    for name in ("torch", "cuda"):
        batch = [r for r in runs if r["attention"] == name]
        require(len(batch) == 3 and all(r["exit"] == 0 for r in batch), "worker runs")
        print(name, "ready / wall", [(r["ready_s"], r["workloads"]["4xshort"]["wall_s"]) for r in batch])


def stress():
    for name in ("torch", "cuda"):
        report = load("stress-" + name + "-v2")
        p = report["pressure"]
        require(p["accepted"] == p["finished"] == 34 and p["unique_terminal"], "pressure")
        require(report["exit"] == 0 and len(report["rounds"]) == 3, "stress matrix")
        for r in report["rounds"]:
            stats = r["final_stats"]
            require(r["requests"] == sum(r["finishes"].values()) == 120 and not r["problems"]
                    and stats["free_pages"] == stats["total_pages"] == 160, "reclamation")
            print(name, r["idle_slots_with_backlog_samples"], r["stats_samples"],
                  r["first_token_ms"], r["cancel_ack_ms"])
        print("MiB", [(r["allocated"]/2**20, r["reserved"]/2**20) for r in report["probes"]])
        print("Idle cancellation", load("lifecycle-" + name))


if __name__ == "__main__":
    correctness()
    comparisons()
    stress()
