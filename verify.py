"""Validate a completed Phase 1 run using only the Python standard library."""
import argparse
import json
from pathlib import Path

from baseline import MODEL, REVISION, SHAPES, WEIGHTS, schedule
from metrics import summarize


def reconstruct(meta, rows):
    if (meta["model"], meta["revision"], meta["weights_sha256"]) != (
            MODEL, REVISION, WEIGHTS):
        raise ValueError("unexpected model")
    if meta["rounds"] < 1 or meta["warmups"] < 1 or meta["tokens"] < 2:
        raise ValueError("invalid run settings")
    if [tuple(pair) for pair in meta["verified_shapes"]] != SHAPES:
        raise ValueError("unverified workload")
    plan = list(schedule(meta["rounds"], meta["seed"], SHAPES))
    if len(plan) != len(rows):
        raise ValueError("incomplete or extra rows")
    groups = {key: [] for key in SHAPES}
    for row, target in zip(rows, plan):
        b, p = row["batch"], row["prompt"]
        if (row["round"], b, p) != target:
            raise ValueError("unexpected schedule")
        if not 0 < row["peak_bytes"] <= row["reserved_bytes"]:
            raise ValueError("invalid allocator measurements")
        if len(row["step_ms"]) != meta["tokens"]:
            raise ValueError("missing timings")
        ids = row["ids"]
        if len(ids) != b or any(len(seq) != meta["tokens"] for seq in ids):
            raise ValueError("incorrect output shape")
        if any(type(t) is not int or not 0 <= t < 151936 for seq in ids for t in seq):
            raise ValueError("invalid token")
        group = groups[b, p]
        if group and group[0]["ids"] != ids:
            raise ValueError("output tokens changed")
        group.append(row)
    return {f"{b}x{p}": summarize(group) for (b, p), group in groups.items()}


def read_run(path):
    try:
        return _read_run(path)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise SystemExit(f"Invalid run in {path}: {exc}") from exc


def _read_run(path):
    meta = json.loads((path / "environment.json").read_text())
    rows = [json.loads(line) for line in (path / "raw.jsonl").read_text().splitlines()]
    results = reconstruct(meta, rows)
    if results != json.loads((path / "summary.json").read_text()):
        raise ValueError("summary differs from raw measurements")
    ids = {(r["batch"], r["prompt"]): r["ids"] for r in rows}
    return meta, results, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    meta, results, _ = read_run(parser.parse_args().run)
    total = sum(item["output_tokens"] for item in results.values())
    print(f"Verified {meta['rounds'] * len(results)} batches, {total} output tokens.")
    print("batch x prompt | TTFT p50 ms | ITL p50 ms | output tok/s | peak MiB")
    for shape, r in results.items():
        print(f"{shape:>14} | {r['ttft_p50_ms']:11.2f} | {r['itl_p50_ms']:10.2f}"
              f" | {r['output_tok_s']:12.2f} | {r['peak_allocated_mib']:8.1f}")


if __name__ == "__main__":
    main()
