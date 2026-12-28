"""Balanced replay of long prompts arriving during active streams."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

from policy import Policy
from serve import load_scheduler

MODES = ["full", "fixed128", "fixed256", "fixed512", "adaptive"]
CASES = [(1, 768), (3, 1792)]
LOG_CASES = [(2, 1024), (3, 2048)]


def policy_for(mode):
    if mode.startswith("fixed"):
        return Policy("fixed", int(mode[5:]))
    return Policy(mode)


def make_prompt(tok, length, logs=False):
    def prompt(n):
        if logs:
            return ("Server log excerpt:\n" + "INFO worker completed batch successfully.\n" * (length // 12)
                    + "INFO" + " ok" * n
                    + "\nWrite a Python function to count the lines containing INFO.")
        return "Ignore this filler:" + " record"*n + "\nReply with exactly the word Paris."

    def size(text):
        return len(tok.apply_chat_template([{"role": "user", "content": text}],
                                            add_generation_prompt=True))
    text = prompt(length - size(prompt(4)) + 4)
    if size(text) != length:
        raise ValueError("unexpected prompt length")
    return text


def plan(cases=CASES):
    for i in range(len(MODES)):
        for streams, length in cases[::(-1 if i % 2 else 1)]:
            for mode in MODES[i:] + MODES[:i]:
                yield i, streams, length, mode


def trial(s, streams, length, mode, logs=False):
    if s or s.pool.table.reserved:
        raise RuntimeError("state left over before trial")
    s.policy = policy_for(mode)
    text = make_prompt(s.tok, length, logs)
    for i in range(streams):
        s.submit(str(i), f"Count from {i+1} to 100, one number per line.", 28)
    stamps = [[] for _ in range(streams+1)]
    ids = [[] for _ in stamps]
    chunks = []
    start = perf_counter_ns()

    def step():
        events = s.tick()
        now = (perf_counter_ns() - start) / 1e6
        for event in events:
            if event["token"] is not None:
                j = int(event["id"])
                stamps[j].append(now)
                ids[j].append(event["token"])
        return now

    while s and len(ids[streams-1]) < 5:
        step()
    if len(s.active) != streams:
        raise RuntimeError("incumbent ended before arrival")
    arrival = (perf_counter_ns() - start) / 1e6
    s.submit(str(streams), text, 16 if logs else 8)
    while s:
        finish = step()
        if s.last_chunk:
            chunks.append(s.last_chunk)
    if s.pool.table.reserved or len(s.pool.table.free) != s.pool.table.count:
        raise RuntimeError("page leak")
    return dict(streams=streams, length=length, mode=mode, arrival=arrival,
                chunks=chunks, finish=finish, stamps=stamps, ids=ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--logs", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a fresh output path")
    s = load_scheduler(Path("models/qwen"), 4, True, True)
    import torch
    cases = LOG_CASES if args.logs else CASES
    meta = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, logs=args.logs,
                controller="bounded",
                threads=torch.get_num_threads(), target_ms=Policy().target_ms,
                cuda=torch.version.cuda, slots=4, graphs=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    for mode in MODES:
        trial(s, *cases[-1], mode, args.logs)
        print("Warmed", mode, flush=True)
    with args.out.open("x") as log:
        print(json.dumps(meta), file=log, flush=True)
        for i, streams, length, mode in plan(cases):
            row = trial(s, streams, length, mode, args.logs)
            row["round"] = i
            print(json.dumps(row), file=log, flush=True)
            print(i, length, mode, row["chunks"],
                  round(row["stamps"][-1][0] - row["arrival"]), flush=True)


if __name__ == "__main__":
    main()
