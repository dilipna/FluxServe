"""Offline JSON Lines streaming worker. One process owns the GPU."""
import argparse
import json
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread

from scheduler import Scheduler


def load_scheduler(path, slots, graphs=False):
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
    engine = Engine(path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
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
        key = obj.get("id")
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
    parser.add_argument("--slots", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--graphs", action=argparse.BooleanOptionalAction, default=True,
                        help="replay short decode steps with CUDA graphs (default on)")
    args = parser.parse_args()
    try:
        scheduler = load_scheduler(args.model, args.slots, args.graphs)
        inbox = Queue(maxsize=32)
        Thread(target=read_lines, args=(inbox,), daemon=True).start()
        send(dict(ready=True, slots=args.slots))
        run(scheduler, inbox)
    except (ValueError, RuntimeError) as exc:
        send(dict(fatal=str(exc)))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
