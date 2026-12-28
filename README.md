# FluxServe

How much work can a single 4 GB GPU handle while keeping generation responsive?

FluxServe runs Qwen2.5-0.5B-Instruct locally with a PyTorch decoder, continuous batching, streaming and cancellation. A single worker owns the GPU. It uses a fixed KV arena and replays short decode steps with CUDA graphs. Paged attention is future work.

## Try it on Windows

Use PowerShell in this directory. The tested configuration uses Python 3.10.9 x64, an RTX 3050 Ti Laptop GPU and NVIDIA driver 610.91. Keep the laptop plugged in for comparisons. CUDA comes with the PyTorch wheel. A CUDA compiler is unnecessary at this stage.

For a fresh checkout, run the following setup once. Allow space for the 2.7 GB PyTorch download, its extracted libraries, and the 1 GB model. Skip setup if the local environment and model already exist.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip check
& $py fetch_model.py
```

Run a prompt offline. A cold start includes Python imports, model verification and loading. The demo streams text and accepts up to 2,048 input tokens including the chat template.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py chat.py "What is the capital of France?" --tokens 32
```

[Model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Pinned checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

## Stream multiple requests

Start a persistent worker with `& $py serve.py --slots 4`. Wait for the ready message. Enter one JSON object per line or connect a subprocess over UTF-8 pipes. For example, submit these lines while the first answer is streaming.

```jsonl
{"id":"story","prompt":"Write a short story about a fox.","tokens":96}
{"id":"city","prompt":"What is the capital of France?","tokens":24}
{"cancel":"story"}
```

Read stdout continuously. An accepted request gets an acknowledgment followed by events keyed by ID. Append each `delta`, including any text in the final event. Empty deltas can occur while assembling Unicode. A terminal `finish` is `stop`, `length` or `cancelled`. Invalid commands return an error. IDs can be reused after completion. Closing input drains outstanding work. A fatal error ends the process.

The scheduler accepts 1–4 active slots and up to 32 waiting prompts. It alternates one FIFO prefill with one shared decode step when a slot is open. Cancellation takes effect between passes. Prompt prefill can still pause other streams. Completed slots are filled by moving the last live KV row, with subsequent attention masked to each row's valid length. Each slot reserves 30 MiB for 2,560 token positions. Decode uses captured graphs up through position count 128 and eager execution beyond it. Use `--no-graphs` to disable capture. Single-turn chat skips capture for startup speed.

## Streaming measurements

The RTX 3050 Ti Laptop GPU handled a burst of six different short prompts, generating 83 non-stop tokens per trial. Both paths used the same weights, fixed CPU thread counts and FP16 matrix multiplies with reduced-precision reductions disabled. The runner checks IDs against individual sessions and alternates trial order after warming both arms. Each pair of rows below is a separate experiment.

| Experiment | Slots | Graphs | Output tokens/s | Throughput CV | Median first token | p95 token gap |
|---|---:|---|---:|---:|---:|---:|
| Batching, 4 pairs | 1 | on | 71.34 | 6.4% | 512 ms | 12.5 ms |
| Batching, 4 pairs | 4 | on | 149.14 | 5.9% | 132 ms | 52.4 ms |
| Replay, 6 pairs | 4 | off | 67.95 | 17.4% | 216 ms | 79.2 ms |
| Replay, 6 pairs | 4 | on | 146.57 | 3.8% | 148 ms | 48.2 ms |

Rates use total generated tokens divided by summed burst duration. CV is sample standard deviation divided by mean trial throughput. First-token latency includes queueing, tokenization and prefill. Gaps are pooled within individual streams. Measurements exclude process startup, graph capture and pipe I/O. Peak memory in each paired experiment includes both allocated pools. The short burst favors graph replay. Longer contexts and sustained loads need separate tests. Batching increased the p95 token gap even as first tokens arrived sooner.

```powershell
& $py -m unittest
& $py check_stream.py
& $py check_stream.py --no-graphs
& $py check_pool.py
& $py bench_stream.py --out runs/eager.json
& $py bench_stream.py --graphs --out runs/batched.json
& $py bench_stream.py --compare-graphs --pairs 6 --out runs/replay.json
python bench_stream.py --inspect results/stream.json
python bench_stream.py --inspect results/graphs.json
python bench_stream.py --inspect results/replay.json
```

The live pipe test submits a second request during generation, cancels the first, then replays the second alone. The pool test crosses the graph boundary with unequal lengths, checks KV values against isolated sessions and exercises compaction. Exact token agreement on the measured prompts does not guarantee identical choices for every FP16 near-tie.

## Reproduce the Transformers reference

Use a new output folder for each run. Run one GPU command at a time.

```powershell
& $py -m unittest -v
& $py check_gpu.py
& $py baseline.py --model models/qwen --out runs/quick --rounds 1 --warmups 1 --tokens 4
& $py verify.py runs/quick
& $py baseline.py --model models/qwen --out runs/a --seed 42
& $py baseline.py --model models/qwen --out runs/b --seed 43
& $py compare.py runs/a runs/b
```

To inspect saved results without installing GPU dependencies, use Python 3.10 or later.

```powershell
python compare.py results/seed42 results/repeat43
```

New baseline runs use one intra-op and one inter-op CPU thread. Two matched checks with seed 42, six rounds and 16 output tokens each had 1.4–11.9% absolute throughput differences across shapes. Inspect them with `python compare.py results/matched1 results/matched2`. These checks are shorter than the historical runs below.

## Historical reference results

Each cell shows run A / run B. Both runs passed the token checks across 100 batches and 5,760 generated tokens each.

| Batch | Prompt tokens | Output tokens/s | Median TTFT (ms) | Median ITL (ms) | Peak allocated MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 28.90 / 8.56 | 33 / 99 | 33 / 105 | 965 |
| 1 | 512 | 26.28 / 9.09 | 76 / 130 | 36 / 104 | 982 |
| 1 | 2048 | 23.80 / 8.66 | 299 / 380 | 31 / 98 | 1057 |
| 2 | 512 | 49.75 / 17.01 | 145 / 203 | 34 / 106 | 1007 |
| 4 | 512 | 88.72 / 33.11 | 275 / 335 | 34 / 105 | 1056 |

At 512 tokens, moving from one request to four raised aggregate throughput by 3.38× and 3.64× within the respective runs. The first token took longer in both. These are static Transformers batches. No runtime speedup or concurrent serving result has been established.

**Timing was unstable.** A used seed 42 with default CPU settings in the execution sandbox. Two attempts at seed 43 failed, one with a CUDA memory error after 23 batches and one with a cuBLAS error during warmup. Both are excluded. B completed outside the sandbox with OMP_NUM_THREADS=1, TOKENIZERS_PARALLELISM=false and HF_HUB_OFFLINE=1. Available system RAM was low around the failures. The cause of the 63–70% throughput drop is unresolved. Compare future implementations in alternating trials under matched load, power and thread settings before drawing speed conclusions.

## What is measured

- Each run measures 20 rounds with five static batch shapes in shuffled order. The seed changes the order. Each row of a batch receives a different deterministic synthetic token sequence. All rows have the same length.
- Transformers runs in FP16 with PyTorch scaled dot product attention and a fresh KV cache per batch. Greedy decoding runs for exactly 32 tokens, including any tokens after EOS. Each shape must match Transformers generation before two additional warmups. Each measured output must match the checked sequence.
- Host time starts with input IDs already on the GPU. A blocking copy of each generated token to the CPU marks delivery. TTFT is the first interval, including prefill. ITL covers subsequent intervals. Timing includes Python overhead and excludes loading, tokenization, text rendering, queues and networking.
- Output tokens/s divides total output tokens across the batch by elapsed inference time, including prefill. Decode tokens/s excludes the first step and its tokens. Nearest-rank percentiles count one timing per batch step. With only 20 first-token samples per shape, p99 is the maximum.
- Peak allocated MiB includes weights and live tensors tracked by PyTorch. Driver allocations and other applications are outside that measurement. Reserved memory is recorded separately in raw traces.

## Decoder

`runtime.py` loads safetensors directly and implements RMSNorm, rotary position embeddings, grouped-query attention, gated feed-forward layers and a tied output projection. It delegates tensor operations and attention to PyTorch. FP16 keys and values occupy 12 KiB per token across 24 layers before temporary attention buffers. The original Session reference uses aligned rows. BatchPool tracks independent positions.

`check_gpu.py` checks logits on each step against Transformers, requires identical greedy IDs, tests split prefill after a cache reset and rejects overflow. These correctness checks are separate from the reference timing runs.
