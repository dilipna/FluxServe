"""Recompute the AC release measurements without importing PyTorch."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from verify_audit import profiles
from verify_pages import verify as verify_pages
from verify_schedule import paired, report
from verify_cuda import SHAPES, decode, require, timings


def load(name):
    return json.loads(Path("results/ac", name + ".json").read_bytes())


def timings_by_run(reports, shape):
    ratios = []
    for report in reports:
        rows = report["cases"][shape]["rows"]
        ref, direct = [timings([r["decode_ms"] for r in rows if r["backend"] == b], 4)
                       for b in ("torch", "cuda")]
        ratios.append(ref / direct)
    return ratios


def check_decode():
    reference = None
    for mode, limit in (("matched", 128), ("replay", 2560)):
        reports = [load(mode + suffix) for suffix in ("", "2", "3")]
        for report in reports:
            require(report["torch_graph"] == 128 and report["cuda_graph"] == limit and
                    report["source"] and report["decode_steps"] == 12, "decode provenance")
            require(decode(report, limit) == 74, "review changed strict parity result")
            sequences = [case["rows"][0]["ids"] for case in report["cases"]]
            if reference is None:
                reference = sequences
            require(reference == sequences, "different greedy tokens across reports")
        for index, shape in enumerate(SHAPES):
            print(mode, shape, "ratios of median times", timings_by_run(reports, index))


def check_workers():
    runs = load("e2e_speed")["runs"]
    require([r["attention"] for r in runs] == ["torch", "cuda", "cuda", "torch", "torch", "cuda"],
            "worker order")
    for key, count in (("4xshort", 4), ("4x2000", 4), ("1x2000", 1)):
        rows = [run["workloads"][key] for run in runs]
        for row in rows:
            require(len(row["tokens"]) == count and all(0 < len(seq) <= 128 for seq in row["tokens"].values()),
                    "worker lengths")
            require(row["total_tokens"] == sum(map(len, row["tokens"].values())), "output count")
        require(all(row["tokens"] == rows[0]["tokens"] for row in rows), "worker IDs")
        print(key, "same IDs across all runs,", rows[0]["total_tokens"], "tokens")
        for backend in ("torch", "cuda"):
            times = [run["workloads"][key]["wall_s"] for run in runs if run["attention"] == backend]
            print(backend, "wall seconds", min(times), timings(times, 3), max(times))


def check_conditions():
    for run in ("matched", "replay", "matched2", "replay2", "matched3", "replay3",
                "graph_ablation", "attention", "sdpa_gqa", "activations", "e2e_speed",
                "pages-paged16", "pages-paged8", "pages-dense16", "pages-dense4",
                "stream-eager", "stream-batched", "stream-replay",
                "schedule-arrival", "schedule-arrival-logs"):
        r = load("conditions-" + run)
        require(r["ac_samples"] and all(ac == 1 for ac in r["ac_samples"]), "power state")
        require(r["cursor"] and all(0 <= compute < 1 and 0 <= graphics < 5
                                    for _, compute, graphics, _ in r["cursor"]), "Cursor activity")
        clocks = [row[1] for row in r["gpu"]]
        require(clocks and min(clocks) > 0, "GPU samples")
        print(run, "AC, active SM clock range", min(clocks), max(clocks), "MHz")


def check_streams():
    for backend in ("torch", "cuda"):
        report = load("worker-" + backend)
        require("error" in report["surrogate"]["response"] and report["after"]["finish"] in
                ("length", "stop"), "malformed input recovery")
        require(len([s for s in report["client"] if "12 finished, all pages free" in s]) == 10,
                "client completion count")
        active, finished, reused = set(), set(), []
        accepted = 0
        for key, event in report["events"]:
            if event == "accepted":
                require(key not in active, "duplicate live ID")
                if key in finished:
                    require(key in report["deliberate_ids"], "unplanned ID reuse")
                    reused.append(key)
                active.add(key)
                accepted += 1
            else:
                require(key in active and event in ("stop", "length", "cancelled"), "unexpected finish")
                active.remove(key)
                finished.add(key)
        require(not active and len(report["rounds"]) == 3, "incomplete stress run")
        pressure = report["pressure"]
        require(pressure["accepted"] == pressure["finished"] == 34 and pressure["unique_terminal"],
                "pressure")
        for row in report["rounds"]:
            stats = row["final_stats"]
            require(row["requests"] == sum(row["finishes"].values()) == 120 and
                    stats["free_pages"] == stats["total_pages"] == 160, "reclamation")
            for key, problem in row["problems"]:
                require(key in reused and problem == "events after terminal", "unexplained probe warning")
        rejected = sum(row["finishes"]["rejected"] for row in report["rounds"])
        require(accepted == 360 - rejected + len(reused) + pressure["accepted"], "stress count")
        print(backend, accepted, "acceptances and finishes including pressure, IDs reused", reused)


def main():
    check_conditions()
    check_streams()
    verify_pages(Path("results/ac/pages"))
    paired(report(Path("results/ac/arrival.jsonl"), True) +
           report(Path("results/ac/arrival_logs.jsonl"), True))
    check_decode()
    profiles(load)
    check_workers()
    data = load("activations")
    require(data["source"] == hashlib.sha256(Path("attention.cu").read_bytes()).hexdigest(),
            "changed activation source")
    require([r["layer"] for r in data["records"]] == list(range(24)) * 18, "activation coverage")
    for backend in ("torch", "cuda"):
        rmses = [r[backend]["rmse"] for r in data["records"]]
        require(all(math.isfinite(v) and v >= 0 for v in rmses), "activation RMSE")
        print(backend, "mean RMSE", sum(rmses) / len(rmses))


if __name__ == "__main__":
    main()
