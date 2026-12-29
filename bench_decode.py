"""Paired full-model decoding on identical GPU-resident weights."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter_ns
import json
from statistics import median

from serve import load_scheduler

SHAPES = [(96,), (512,), (2048,), (72, 84, 96, 108), (128, 511, 1024, 2048),
          (2048,)*4]


def prompts(tokenizer, lengths):
    rows = []
    for i, n in enumerate(lengths):
        def ids(count):
            text = ("Server log:" + " entry"*count +
                    f"\nIgnore the log. Count from {i+1} to 100, one number per line.")
            return tokenizer.apply_chat_template([{"role":"user", "content":text}],
                                                 add_generation_prompt=True)
        tokens = ids(n - len(ids(4)) + 4)
        if len(tokens) != n:
            raise RuntimeError("unexpected prompt length")
        rows.append(tokens)
    return rows


def clear(pool):
    while pool.lengths:
        pool.release(0)
    if pool.table.reserved:
        raise RuntimeError("page leak")


def numerical(pools, inputs, torch):
    first = [[pool.admit(ids, len(ids)+12) for ids in inputs] for pool in pools]
    torch.testing.assert_close(first[0], first[1])
    tokens = first[0]
    checks = []
    for step in range(12):
        scores = []
        for pool in pools:
            # Allocate the next logical position once. Use the same reference
            # token in both caches so a close decision cannot change later inputs.
            pool._reserve_step(tokens)
            x = torch.tensor([tokens, pool.lengths], device="cuda")
            scores.append(pool._decode_logits(x, max(pool.lengths)+1).float())
            pool.lengths = [n+1 for n in pool.lengths]
        ref, direct = scores
        error = (ref-direct).abs()
        if not error.isfinite().all():
            raise RuntimeError("nonfinite logits")
        outside = (~torch.isclose(direct, ref, atol=.125, rtol=.005)).sum().item()
        a, b = ref.log_softmax(-1), direct.log_softmax(-1)
        kl = (a.exp() * (a-b)).sum(-1).max().item()
        tokens = ref.argmax(-1).tolist()
        chosen = direct.argmax(-1)
        regret = (ref.amax(-1) - ref.gather(1, chosen[:, None]).flatten()).max().item()
        checks.append(dict(outside=outside, kl=kl, max_abs=error.max().item(), mean_abs=error.mean().item(),
                           reference=tokens, direct=chosen.tolist(), regret=regret))
    for pool in pools:
        clear(pool)
    return checks


def trial(pool, inputs):
    start = perf_counter_ns()
    outputs = [[pool.admit(ids, len(ids)+12) for ids in inputs]]
    prefill = perf_counter_ns()
    for _ in range(12):
        outputs.append(pool.decode(outputs[-1]))
    end = perf_counter_ns()
    clear(pool)
    return dict(prefill_ms=(prefill-start)/1e6, decode_ms=(end-prefill)/1e6, ids=outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matched-graphs", action="store_true",
                        help="restrict both backends to the PyTorch graph cutoff")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh file")
    ref = load_scheduler(Path("models/qwen"), 4, True, True)
    import torch
    from paged import PagedPool
    direct = PagedPool(ref.pool.engine, 4, attention="cuda")
    if args.matched_graphs:
        direct.capture_limit = ref.pool.capture_limit
    direct.prepare_graphs()
    pools = [ref.pool, direct]
    data = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                cuda=torch.version.cuda, warmups=1, decode_steps=12, cases=[],
                torch_graph=ref.pool.graph_width, cuda_graph=direct.graph_width,
                source=hashlib.sha256(Path("attention.cu").read_bytes()).hexdigest())
    with torch.inference_mode():
        for lengths in SHAPES:
            inputs = prompts(ref.tok, lengths)
            checks = numerical(pools, inputs, torch)
            print("Checked", lengths, "max logit delta", max(c["max_abs"] for c in checks),
                  "outside", sum(c["outside"] for c in checks),
                  "differing steps", sum(c["reference"] != c["direct"] for c in checks), flush=True)
            rows = []
            for pair in range(-1, 4):
                for j in (pair%2, 1-pair%2):
                    run = trial(pools[j], inputs)
                    if pair >= 0:
                        rows.append(dict(backend=("torch","cuda")[j], pair=pair, **run))
            rates = []
            for name in ("torch", "cuda"):
                subset = [r for r in rows if r["backend"] == name]
                if any(r["ids"] != subset[0]["ids"] for r in subset):
                    raise ValueError("inconsistent replay")
                rates.append(12000*len(lengths)/median(r["decode_ms"] for r in subset))
            print("Median decode tok/s", *map(round, rates),
                  "same tokens", rows[0]["ids"] == rows[1]["ids"], flush=True)
            data["cases"].append(dict(lengths=lengths, checks=checks, rows=rows))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(data, f)


if __name__ == "__main__":
    main()
