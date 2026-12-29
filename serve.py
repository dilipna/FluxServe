"""Offline JSON Lines streaming worker. One process owns the GPU."""
import argparse
import json
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread

from scheduler import Scheduler
from policy import Policy


def load_scheduler(path, slots, graphs=False, paged=False, page_count=640, attention="torch", *, chat_prompt=None):
    from baseline import FILES
    for name in FILES:
        if not (path / name).is_file():
            raise ValueError(f"missing {name}. Run python fetch_model.py or check --model")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Keep FP32 partial reductions in FP16 GEMMs across changing batch sizes.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Check the GPU driver and PyTorch installation")
    from runtime import Engine, BatchPool
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if chat_prompt is not None:
        Scheduler.encode_prompt(tokenizer, chat_prompt)
    engine = Engine(path)
    if paged:
        from paged import PagedPool
        pool = PagedPool(engine, slots, page_count, attention=attention)
    else:
        pool = BatchPool(engine, slots)
    if graphs:
        pool.prepare_graphs()
    return Scheduler(pool, tokenizer)


def command(scheduler, line):
    key = None
    try:
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError("expected a JSON object")
        # JSON escapes may decode to lone surrogates. Reject them before
        # tokenization and before echoing a malformed ID to a client.
        key = obj.get("id")
        for field in ("id", "cancel"):
            value = obj.get(field)
            if isinstance(value, str):
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError:
                    if field == "id":
                        key = None
                    raise ValueError(f"invalid Unicode in {field}") from None
        if set(obj) == {"stats"} and obj["stats"] is True:
            pool = scheduler.pool
            stats = dict(active=len(scheduler.active), pending=len(scheduler.pending),
                         kv_bytes=pool.kv.nbytes)
            if hasattr(pool, "table"):
                stats.update(pool.table.stats(pool.lengths + [pool.partial]))
                stats.update(prefill_tokens=pool.partial, policy=scheduler.policy.mode)
            return dict(stats=stats)
        if set(obj) == {"cancel"}:
            return scheduler.cancel(obj["cancel"])
        if obj.keys() - {"id", "prompt", "tokens"}:
            raise ValueError("unknown request fields")
        scheduler.submit(key, obj.get("prompt"), obj.get("tokens", 64))
        return dict(id=key, accepted=True)
    except (ValueError, RecursionError) as exc:
        return dict(id=key if isinstance(key, str) else None, error=str(exc))


def read_lines(inbox):
    # Use a private descriptor so a blocked read cannot lock sys.stdin at exit.
    try:
        with os.fdopen(os.dup(sys.stdin.fileno()), "rb") as stream:
            while line := stream.readline(262145):
                if len(line) > 262144:
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(262145)
                    inbox.put(b"")
                else:
                    inbox.put(line)
    finally:
        inbox.put(None)


def send(event):
    print(json.dumps(event), flush=True)


def run(scheduler, inbox):
    closed = False
    while not closed or scheduler:
        if not closed:
            # Bound command work so input floods cannot starve decoding.
            for _ in range(16):
                try:
                    line = inbox.get(block=not scheduler)
                except Empty:
                    break
                if line is None:
                    closed = True
                    break
                send(command(scheduler, line))
        for event in scheduler.tick():
            send(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/qwen"))
    parser.add_argument("--slots", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--cache", choices=("paged", "dense"), default="paged")
    parser.add_argument("--attention", choices=("torch", "cuda"), default="torch",
                        help="paged decode backend (CUDA requires Windows NVRTC)")
    parser.add_argument("--policy", choices=("full", "fixed", "adaptive"))
    parser.add_argument("--chunk", type=int, help="fixed prefill tokens per turn (default 256)")
    parser.add_argument("--target-ms", type=float, help="soft adaptive gap target (default 80)")
    parser.add_argument("--kv-mib", type=int, help="paged KV arena size in MiB (30–480, default 120)")
    parser.add_argument("--graphs", action=argparse.BooleanOptionalAction, default=True,
                        help="replay decode steps with CUDA graphs (default on)")
    args = parser.parse_args()
    mode = args.policy or ("adaptive" if args.cache == "paged" else "full")
    if args.cache == "dense" and args.attention == "cuda":
        parser.error("direct CUDA attention requires paged storage")
    if args.cache == "dense" and mode != "full":
        parser.error("chunking requires paged storage")
    if args.chunk is not None and mode != "fixed":
        parser.error("--chunk requires --policy fixed")
    if args.target_ms is not None and mode != "adaptive":
        parser.error("--target-ms requires adaptive scheduling")
    try:
        policy = Policy(mode, 256 if args.chunk is None else args.chunk,
                        80 if args.target_ms is None else args.target_ms)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        if args.kv_mib is not None and (args.cache != "paged" or not 30 <= args.kv_mib <= 480):
            parser.error("--kv-mib requires paged mode and a value between 30 and 480")
        # One 16-token page uses 192 KiB with this pinned FP16 checkpoint.
        pages = (args.kv_mib or 120) * 1024 // 192
        scheduler = load_scheduler(args.model, args.slots, args.graphs,
                                   args.cache == "paged", pages, args.attention)
        scheduler.policy = policy
        inbox = Queue(maxsize=32)
        Thread(target=read_lines, args=(inbox,), daemon=True).start()
        send(dict(ready=True, slots=args.slots, cache=args.cache, attention=args.attention))
        run(scheduler, inbox)
    except (ValueError, RuntimeError) as exc:
        send(dict(fatal=str(exc)))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
