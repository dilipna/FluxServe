"""Shadow real attention calls against an independent FP32 implementation."""
import argparse
import hashlib
import json
from pathlib import Path

from bench_decode import prompts
from profile_attention import baseline, oracle
from serve import load_scheduler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output")
    s = load_scheduler(Path("models/qwen"), 4, False, True, attention="cuda")
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    pool = s.pool
    kernel = pool.kernel
    records = []

    def shadow(q, k, v, mapping, pos, end):
        tensors = (q, k, v, mapping[:q.size(0)], pos, end)
        actual = kernel(*tensors)
        ref = baseline(*tensors)()
        exact = oracle(*tensors)
        if not torch.isfinite(exact).all():
            raise RuntimeError("nonfinite oracle")
        entry = dict(length=end, batch=len(pos), layer=len(records)%24)
        for name, x in (("torch", ref), ("cuda", actual)):
            error = (x.float()-exact).abs()
            entry[name] = dict(max_abs=error.max().item(), mean_abs=error.mean().item(),
                               rmse=error.square().mean().sqrt().item())
        records.append(entry)
        return actual

    pool.kernel = shadow
    with torch.inference_mode():
        for shape in ((96,), (72, 84, 96, 108), (511, 2048)):
            batch = prompts(s.tok, shape)
            ids = [pool.admit(tokens, len(tokens)+12) for tokens in batch]
            for _ in range(12 if shape == (96,) else 3):
                ids = pool.decode(ids)
            while pool.lengths:
                pool.release(0)
            print("Shadowed", shape, flush=True)
    for backend in ("torch", "cuda"):
        print(backend, "peak error", max(x[backend]["max_abs"] for x in records),
              "average layer RMSE", sum(x[backend]["rmse"] for x in records)/len(records))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(dict(source=hashlib.sha256(Path("attention.cu").read_bytes()).hexdigest(),
                       records=records), f)


if __name__ == "__main__":
    main()
