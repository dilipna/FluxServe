"""Numerical checks and GPU event timing for one decode attention layer."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from cuda_decode import PagedAttention

UNROLL = 8


def inputs(batch, length, ragged):
    pages = (length + 15)//16
    mapping = torch.randperm(batch * pages, device="cuda").view(batch, pages)
    lengths = [max(1, length // (1+i%4)) if ragged else length for i in range(batch)]
    pos = torch.tensor(lengths, device="cuda") - 1
    q = torch.randn((batch, 14, 1, 64), device="cuda", dtype=torch.float16)
    k = q.new_empty((batch*pages*16, 2, 64)).normal_()
    return q, k, torch.randn_like(k), mapping, pos, length


def baseline(q, k, v, table, pos, bound):
    # Precompute the mask and gather indices as the runtime does once per forward.
    col = torch.arange(bound, device=q.device)
    valid = col <= pos[:, None]
    locations = table[:, col//16]*16 + col%16
    reads = torch.where(valid, locations, locations[:, :1]).flatten()
    mask = valid[:, None, None, :]

    def gather(x):
        return x.index_select(0, reads).view(len(pos), bound, 2, 64).transpose(1, 2)

    def run():
        return F.scaled_dot_product_attention(
            q, gather(k).repeat_interleave(7, dim=1),
            gather(v).repeat_interleave(7, dim=1), attn_mask=mask)
    return run


def oracle(q, k, v, table, pos, bound):
    # Independent logical reconstruction, FP32 matmul and softmax.
    result = []
    for i, end in enumerate(pos.tolist()):
        def expand(x):
            blocks = x.view(-1, 16, 2, 64)[table[i]]
            return blocks.flatten(0, 1)[:end+1].transpose(0, 1).float().repeat_interleave(7, 0)
        logits = (q[i].float() @ expand(k).transpose(-2, -1)) / 8
        result.append(torch.softmax(logits, dim=-1) @ expand(v))
    return torch.stack(result)


def capture(fn):
    for _ in range(4):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(UNROLL):
            out = fn()
    graph.replay()
    return graph, out


def elapsed(graph, repeats):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(repeats):
        graph.replay()
    b.record()
    b.synchronize()
    return 1000*a.elapsed_time(b)/(repeats*UNROLL)


def peak(fn):
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - start


def profile(op, args):
    ref = baseline(*args)
    kernel = lambda: op(*args)
    memory = [peak(fn) for fn in (ref, kernel)]
    graphs = [capture(fn) for fn in (ref, kernel)]
    torch.testing.assert_close(graphs[0][1], graphs[1][1], atol=.003, rtol=.003)
    samples = [[], []]
    for r in range(9):
        for i in (r%2, 1-r%2):
            samples[i].append(elapsed(graphs[i][0], 16))
    a, b = map(median, samples)
    print(f"{len(args[0])}x{args[-1]}: torch {a:.2f} us, cuda {b:.2f} us, {a/b:.2f}x", flush=True)
    return dict(batch=len(args[0]), length=args[-1], torch_us=samples[0],
                cuda_us=samples[1], torch_bytes=memory[0], cuda_bytes=memory[1])


@torch.inference_mode()
def run():
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    op = PagedAttention(torch.device("cuda:0"))
    checks = []
    for n in (1, 3, 16):
        for length in (1, 2, 15, 16, 17, 31, 32, 63, 127, 128, 129, 511, 1025, 2048, 2560):
            args = inputs(n, length, True)
            q, k, v, table, pos, _ = args
            if length == 31:
                q.zero_()
            if length == 127:
                q.mul_(12)
                k.mul_(12)
            if length == 17:
                # Poison every tail position. Padding cannot influence a live token.
                for i, end in enumerate(pos.tolist()):
                    for t in range(end+1, 32):
                        loc = table[i, t//16]*16 + t%16
                        k[loc] = v[loc] = float("nan")
            actual = op(*args).float()
            exact, ref = oracle(*args), baseline(*args)().float()
            torch.testing.assert_close(actual, exact, atol=.0015, rtol=.001)
            torch.testing.assert_close(actual, ref, atol=.003, rtol=.003)
            checks.append(dict(batch=n, length=length,
                               fp32_error=(actual-exact).abs().max().item(),
                               torch_error=(actual-ref).abs().max().item()))
    print("Verified", len(checks), "cases", max(x["fp32_error"] for x in checks), flush=True)
    timings = [profile(op, inputs(n, length, False))
               for n in (1, 4, 16) for length in (64, 128, 512, 2048, 2560)]
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                source=hashlib.sha256(Path("attention.cu").read_bytes()).hexdigest(),
                seed=42, calls_per_sample=16*UNROLL, checks=checks, timings=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = run()
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
