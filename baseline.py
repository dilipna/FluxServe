"""Offline Hugging Face reference. Run from the FluxServe directory."""
import argparse
import hashlib
import json
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

from metrics import summarize

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
WEIGHTS = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
SHAPES = [(1, 128), (1, 512), (1, 2048), (2, 512), (4, 512)]
FILES = {
    "model.safetensors": WEIGHTS,
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def schedule(rounds, seed, shapes):
    rng = random.Random(seed)
    for i in range(rounds):
        for b, p in rng.sample(shapes, len(shapes)):
            yield i, b, p


def make_inputs(tokenizer, b, p):
    rows = []
    for i in range(b):
        text = (f"Service {i} saw {i + 2} active requests. "
                "One long request arrived while short replies were streaming. "
                "The server logged the queue length and available memory. ")
        ids = tokenizer.encode(text, add_special_tokens=False)
        rows.append((ids * (p // len(ids) + 1))[:p])
    return rows


def measure(torch, model, inputs, n):
    # Keep one cache per batch. The first call consumes the entire prompt.
    cache = None
    x = inputs
    tokens, steps = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    prev = perf_counter_ns()
    for _ in range(n):
        out = model(input_ids=x, past_key_values=cache, use_cache=True,
                    logits_to_keep=1)
        cache = out.past_key_values
        x = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        del out
        tokens.append(x.cpu())  # Blocking copy marks delivery to the host.
        now = perf_counter_ns()
        steps.append((now - prev) / 1e6)
        prev = now
    peak = torch.cuda.max_memory_allocated()
    if cache.get_seq_length() != inputs.shape[1] + n - 1:
        raise RuntimeError("incorrect KV length")
    return dict(step_ms=steps, peak_bytes=peak,
                reserved_bytes=torch.cuda.max_memory_reserved(),
                ids=torch.cat(tokens, dim=1).tolist())


def check(torch, model, inputs, n):
    # Remove the checkpoint's default repetition penalty and EOS stopping.
    ref = model.generate(inputs, max_new_tokens=n, use_cache=True)
    ids = measure(torch, model, inputs, n)["ids"]
    if ids != ref[:, -n:].tolist():
        raise RuntimeError(f"greedy decoding mismatch for {tuple(inputs.shape)}")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.rounds, args.warmups) < 1 or not 2 <= args.tokens <= 512:
        parser.error("use positive rounds and warmups and 2..512 output tokens")
    if args.out.exists():
        parser.error("choose a new output directory")
    for name in FILES:
        if not (args.model / name).is_file():
            parser.error(f"missing {name}. Run python fetch_model.py or check --model")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required. Check the PyTorch build and NVIDIA driver.")
    for name, expected_hash in FILES.items():
        if digest(args.model / name) != expected_hash:
            raise SystemExit(f"Unexpected checkpoint file: {name}")
    torch.manual_seed(args.seed)
    gpu = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True).splitlines()[0]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.float16, attn_implementation="sdpa").eval().to("cuda")
    model.generation_config = transformers.GenerationConfig(
        do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=None)
    if any(p.device.type != "cuda" or p.dtype != torch.float16
           for p in model.parameters()):
        raise RuntimeError("expected all parameters in GPU FP16")
    meta = dict(started=datetime.now(timezone.utc).isoformat(), gpu=gpu.name,
                capability=torch.cuda.get_device_capability(), driver=driver,
                total_bytes=gpu.total_memory, torch=torch.__version__,
                cuda=torch.version.cuda, python=platform.python_version(),
                platform=platform.platform(), transformers=transformers.__version__,
                threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                model=MODEL, revision=REVISION, weights_sha256=WEIGHTS,
                dtype="float16", attention="sdpa",
                config_sha256=digest(args.model / "config.json"),
                parameters=model.num_parameters(), rounds=args.rounds,
                warmups=args.warmups, tokens=args.tokens, seed=args.seed)
    print(json.dumps(meta), flush=True)
    args.out.mkdir(parents=True)
    with torch.inference_mode():
        prompts = {(b, p): torch.tensor(make_inputs(tokenizer, b, p), device="cuda")
                   for b, p in SHAPES}
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is the capital of France?"}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
        answer = check(torch, model, chat, 12)[0]
        if tokenizer.eos_token_id in answer:
            answer = answer[:answer.index(tokenizer.eos_token_id)]
        meta["example"] = tokenizer.decode(answer, skip_special_tokens=True)
        print(meta["example"], flush=True)
        expected = {}
        for shape, x in prompts.items():
            expected[shape] = check(torch, model, x, args.tokens)
            for _ in range(args.warmups):
                measure(torch, model, x, args.tokens)
            print("Verified and warmed", shape, flush=True)
        meta["verified_shapes"] = SHAPES
        meta["input_ids_sha256"] = {
            f"{b}x{p}": hashlib.sha256(json.dumps(x.tolist()).encode()).hexdigest()
            for (b, p), x in prompts.items()}
        (args.out / "environment.json").write_text(json.dumps(meta, indent=2))
        groups = {shape: [] for shape in SHAPES}
        with (args.out / "raw.jsonl").open("x") as log:
            for i, b, p in schedule(args.rounds, args.seed, SHAPES):
                row = measure(torch, model, prompts[b, p], args.tokens)
                if row["ids"] != expected[b, p]:
                    raise RuntimeError(f"output drift in round {i}, shape {(b, p)}")
                row.update(round=i, batch=b, prompt=p)
                groups[b, p].append(row)
                print(json.dumps(row), file=log, flush=True)
                if all(len(g) == i + 1 for g in groups.values()):
                    print(f"Round {i + 1}/{args.rounds}", flush=True)
    results = {f"{b}x{p}": summarize(rows) for (b, p), rows in groups.items()}
    (args.out / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        raise SystemExit("Out of memory. Check available GPU and system memory, "
                         "then retry in a new output folder. Partial traces do "
                         "not count as completed runs.") from None
