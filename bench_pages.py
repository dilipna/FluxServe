"""Fixed burst benchmark. Run each configuration in its own fresh process."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

from serve import load_scheduler


def burst(s, torch):
    pool = s.pool
    paged = hasattr(pool, "table")
    outputs = [[] for _ in range(16)]
    times = [[] for _ in outputs]
    samples = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    for i in range(16):
        prompt = f"Count from {i + 1} to 100, one number per line."
        s.submit(str(i), prompt, 24 + i % 4)
    while s:
        events = s.tick()
        now = (perf_counter_ns() - start) / 1e6
        for event in events:
            i = int(event["id"])
            if event["token"] is not None:
                outputs[i].append(event["token"])
                times[i].append(now)
        sample = dict(active=len(pool.lengths), live_tokens=sum(pool.lengths))
        if paged:
            sample.update(pool.table.stats(pool.lengths))
        samples.append(sample)
    if pool.lengths or (paged and (pool.table.reserved or len(pool.table.free) != pool.table.count)):
        raise RuntimeError("leaked KV pages")
    if max(x["active"] for x in samples) != pool.batch:
        raise RuntimeError("failed to saturate configured slots")
    return dict(elapsed_ms=now, times=times, ids=outputs, samples=samples,
                peak_bytes=torch.cuda.max_memory_allocated(),
                final_bytes=torch.cuda.memory_allocated())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", choices=["dense", "paged"], required=True)
    parser.add_argument("--slots", type=int, choices=[4, 8, 16], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.out.exists() or args.rounds < 1:
        parser.error("need fresh output file and positive rounds")
    s = load_scheduler(Path("models/qwen"), args.slots, True, args.cache == "paged")
    import torch
    meta = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                cache=args.cache, slots=args.slots, rounds=args.rounds,
                kv_bytes=s.pool.kv.nbytes, graphs=True, rows=[])
    ref = burst(s, torch)["ids"]
    for i in range(args.rounds):
        row = burst(s, torch)
        if row["ids"] != ref:
            raise RuntimeError("output drift within configuration")
        meta["rows"].append(row)
        print(args.cache, args.slots, i, round(row["elapsed_ms"]), "ms",
              round(row["peak_bytes"]/2**20), "MiB", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(meta, f)


if __name__ == "__main__":
    main()
