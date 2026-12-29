"""Validate the complete trial matrix and report latency tradeoffs offline."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from bench_schedule import CASES, LOG_CASES, MODES, plan, policy_for


def validate(meta, rows, require_bounded=False):
    cases = LOG_CASES if meta.get("logs") else CASES
    # The reported results use the bounded controller; its turn cap must not depend on optional metadata.
    if require_bounded and meta.get("controller") != "bounded":
        raise ValueError("expected the bounded adaptive controller")
    if len(rows) != len(list(plan(cases))) or meta["target_ms"] != policy_for("adaptive").target_ms:
        raise ValueError("incomplete or incompatible experiment")
    reference = {}
    for row, expected in zip(rows, plan(cases), strict=True):
        i, streams, length, mode = expected
        if (row["round"], row["streams"], row["length"], row["mode"]) != expected:
            raise ValueError("wrong trial order")
        chunks = row["chunks"]
        if (mode == "adaptive" and meta.get("controller") == "bounded"
                and len(chunks) > (length + 191) // 192):
            raise ValueError("adaptive turn cap exceeded")
        if sum(chunks) != length or any(type(n) != int or n < 1 for n in chunks):
            raise ValueError("invalid chunk accounting")
        remaining = length
        for n in chunks:
            if mode != "adaptive" and n != policy_for(mode).choose(remaining, True):
                raise ValueError("fixed size changed")
            if mode == "adaptive" and (n > 512 or (n != remaining and n % 64)):
                raise ValueError("unexpected adaptive size")
            remaining -= n
        if len(row["ids"]) != streams+1 or row["ids"] != reference.setdefault(length, row["ids"]):
            raise ValueError(f"output drift at {expected}")
        if not math.isfinite(row["finish"]) or not 0 < row["arrival"] < row["finish"]:
            raise ValueError("invalid clock")
        for j, (seq, stamps) in enumerate(zip(row["ids"], row["stamps"], strict=True)):
            if (not seq or any(type(t) is not int or not 0 <= t < 151936 for t in seq)
                    or len(seq) != len(stamps) or stamps[-1] > row["finish"]
                    or any(not a < b for a,b in zip([0] + stamps, stamps))):
                raise ValueError("invalid stream")
            if j == streams:
                if stamps[0] <= row["arrival"] or len(seq) > (16 if meta.get("logs") else 8):
                    raise ValueError("incoming token before arrival")
            elif len(seq) != 28 or not stamps[0] < row["arrival"] < stamps[-1]:
                raise ValueError("no overlap")
        if sum(t <= row["arrival"] for t in row["stamps"][streams-1]) != 5:
            raise ValueError("unexpected arrival point")


def measure(row):
    arrival = row["arrival"]
    gaps = [b-a for stamps in row["stamps"][:-1]
            for a,b in zip(stamps, stamps[1:]) if b > arrival]
    return max(gaps), row["stamps"][-1][0] - arrival, gaps


def report(path, require_bounded=False):
    meta, *rows = map(json.loads, path.read_text().splitlines())
    validate(meta, rows, require_bounded)
    print(f"{len(rows)} verified trials. All IDs match within each arrival pattern.")
    print("length policy    median worst gap   median new TTFT    gaps over target")
    for _, length in LOG_CASES if meta.get("logs") else CASES:
        for mode in MODES:
            trials = [measure(r) for r in rows if r["length"] == length and r["mode"] == mode]
            peaks, first, samples = zip(*trials)
            gaps = [v for seq in samples for v in seq]
            misses = sum(g > meta["target_ms"] for g in gaps)
            print(f"{length:6} {mode:9} {median(peaks):12.1f} ms {median(first):14.1f} ms"
                  f"         {misses}/{len(gaps)}")
    return rows


def paired(rows):
    def samples(mode):
        return {(r["round"], r["streams"], r["length"]): measure(r)
                for r in rows if r["mode"] == mode}

    adaptive = samples("adaptive")
    for mode in MODES[:-1]:
        baseline = samples(mode)
        wins = [sum(a[i] < baseline[key][i] for key, a in adaptive.items()) for i in (0, 1)]
        print(f"Adaptive vs {mode}: smaller worst gap {wins[0]}/{len(adaptive)}, "
              f"earlier incoming first token {wins[1]}/{len(adaptive)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?")
    selected = parser.parse_args().path
    if selected:
        # Only the two unchanged legacy traces predate the controller field.
        legacy = hashlib.sha256(selected.read_text().encode()).hexdigest() in (
            "f2de929191e7b0269ff1ac3bf5cbd519aa80f0ae5e5be0038dac7a7eb83a9a24",
            "9589bef5fbf812ef4cfc6697c079d8c5213dac1fe0904955c2387cdd543d56a3",
        )
        try:
            paired(report(selected, require_bounded=not legacy))
        except ValueError as exc:
            parser.error(str(exc))
    else:
        paired(report(Path("results/bounded.jsonl"), True) + report(Path("results/bounded_logs.jsonl"), True))
