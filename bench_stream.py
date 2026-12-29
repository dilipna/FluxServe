"""Paired single-slot and continuous batching trials with a fixed burst."""
import argparse
import json
from statistics import mean, stdev
from pathlib import Path
from time import perf_counter_ns

from metrics import percentile
from scheduler import Scheduler
from serve import load_scheduler

BURST = [
    ("Count from 1 to 100, one number per line.", 24),
    ("What is the capital of France?", 12),
    ("Write a Python function that computes the sum of a list.", 16),
    ("What is 2 + 2?", 12),
    ("Write a short story about a fox.", 16),
    ("Explain how a rainbow forms.", 12),
]


def trial(s, torch):
    assert not s and not s.pool.lengths
    outputs = [[] for _ in BURST]
    times = [[] for _ in BURST]
    finishes = [None] * len(BURST)
    widths = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    for i, (prompt, limit) in enumerate(BURST):
        s.submit(str(i), prompt, limit)
    while s:
        events = s.tick()
        now = (perf_counter_ns() - start) / 1e6
        widths.append(len(events))
        for event in events:
            i = int(event["id"])
            if event["token"] is not None:
                outputs[i].append(event["token"])
                times[i].append(now)
            if event["finish"]:
                finishes[i] = now
    assert all(finishes) and all(outputs) and not s.pool.lengths
    return dict(slots=s.pool.batch, ids=outputs, ms=times, finish_ms=finishes,
                widths=widths, peak_bytes=torch.cuda.max_memory_allocated(),
                allocated_bytes=torch.cuda.memory_allocated())


def describe(rows):
    for slots, graphs in sorted({(r["slots"], r.get("graphs", False)) for r in rows}):
        group = [r for r in rows if (r["slots"], r.get("graphs", False)) == (slots, graphs)]
        rates = [1000 * sum(map(len, r["ids"])) / max(r["finish_ms"]) for r in group]
        overall = 1000 * sum(sum(map(len, r["ids"])) for r in group) / sum(
            max(r["finish_ms"]) for r in group)
        times = [seq for r in group for seq in r["ms"]]
        gaps = [b-a for seq in times for a, b in zip(seq, seq[1:])]
        print(f"{slots} slots graphs={graphs} | tokens/s {[round(v, 2) for v in rates]} | "
              f"overall {overall:.2f} | CV {stdev(rates)/mean(rates):.1%} | "
              f"median TTFT {percentile([t[0] for t in times], .5):.1f} ms | "
              f"p95 ITL {percentile(gaps, .95):.1f} ms | "
              f"peak {max(r['peak_bytes'] for r in group)/2**20:.1f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/qwen"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--inspect", type=Path)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--compare-graphs", action="store_true")
    args = parser.parse_args()
    if args.inspect:
        report = json.loads(args.inspect.read_text())
        rows = report["rows"]
        if len(rows) < 4 or len(rows) % 2 or report["burst"] != list(map(list, BURST)):
            parser.error("invalid workload or missing pairs")
        # The three historical reports used four pairs, or six for graph replay.
        pairs = report.get("pairs", 6 if report.get("compare_graphs") else 4)
        if type(pairs) is not int or len(rows) != 2 * pairs:
            parser.error("missing pairs")
        for i, row in enumerate(rows):
            multi = (i // 2) % 2 != i % 2
            slots = 4 if multi or report.get("compare_graphs") else 1
            graphs = report.get("graphs", False) or (multi and report.get("compare_graphs", False))
            row.setdefault("graphs", graphs)
            if (row["slots"], row["graphs"]) != (slots, graphs):
                parser.error("unexpected schedule")
            if (row["ids"] != rows[0]["ids"] or len(row["ids"]) != len(BURST)
                    or max(row["widths"]) != slots or min(row["widths"]) < 1):
                parser.error("invalid tokens or concurrency")
            for tokens, stamps, finish, (_, limit) in zip(
                    row["ids"], row["ms"], row["finish_ms"], BURST, strict=True):
                if not (0 < len(tokens) == len(stamps) <= limit and
                        all(a < b for a, b in zip([0] + stamps, stamps)) and
                        stamps[-1] <= finish):
                    parser.error("invalid stream timing")
        describe(rows)
        return
    if args.compare_graphs and args.graphs:
        parser.error("choose either --compare-graphs or --graphs")
    if args.out.exists() or args.pairs < 2:
        parser.error("use a fresh file and at least two pairs")
    multi = load_scheduler(args.model, 4, args.graphs or args.compare_graphs)
    import torch
    from runtime import BatchPool, Session
    engine = multi.pool.engine
    single = Scheduler(BatchPool(engine, 4 if args.compare_graphs else 1), multi.tok)
    if args.graphs and not args.compare_graphs:
        single.pool.prepare_graphs()
    # Compare each request with the original aligned decoder before timing.
    expected = []
    for prompt, limit in BURST:
        ids = multi.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                            add_generation_prompt=True)
        x = torch.tensor([ids], device="cuda")
        session = Session(engine, 1, len(ids) + limit)
        tokens = []
        for _ in range(limit):
            x = session.step(x).argmax(-1, keepdim=True)
            token = x.item()
            if token in (multi.tok.pad_token_id, multi.tok.eos_token_id):
                break
            tokens.append(token)
        expected.append(tokens)
    del session, x
    rows = []
    for i in range(-1, args.pairs):
        for s in ([multi, single] if i % 2 else [single, multi]):
            row = trial(s, torch)
            row["graphs"] = bool(s.pool.graphs)
            if row["ids"] != expected:
                raise RuntimeError(f"token mismatch at pair {i}, slots {s.pool.batch}: "
                                   f"{[j for j, v in enumerate(row['ids']) if v != expected[j]]}")
            if max(row["widths"]) != s.pool.batch:
                raise RuntimeError("did not reach target concurrency")
            print("Verified pair", i, "slots", s.pool.batch, flush=True)
            if i >= 0:
                rows.append(row)
    meta = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                reduced_precision=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                graphs=args.graphs, compare_graphs=args.compare_graphs, pairs=args.pairs, burst=BURST, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(meta, f)
    describe(rows)


if __name__ == "__main__":
    main()
