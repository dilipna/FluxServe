# FluxServe

How much work can a single 4 GB GPU handle while keeping generation responsive?

FluxServe runs Qwen2.5-0.5B-Instruct locally with a PyTorch decoder, continuous batching, streaming and cancellation. A single GPU worker shares a paged KV cache across requests. An experimental [CUDA kernel](attention.cu) reads pages directly and supports graph replay through 2,560 positions.

## Try it on Windows

Use PowerShell in this directory. The tested configuration uses Python 3.10.9 x64, an RTX 3050 Ti Laptop GPU and NVIDIA driver 610.91. Keep the laptop plugged in for comparisons. The pinned Windows PyTorch wheel includes CUDA and NVIDIA's runtime compiler. No separate toolkit is required.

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

Start a persistent worker with `& $py serve.py`. Wait for the ready message. Enter one JSON object per line or connect a subprocess over UTF-8 pipes. For example, submit these lines while the first answer is streaming.

```jsonl
{"id":"story","prompt":"Write a short story about a fox.","tokens":96}
{"id":"city","prompt":"What is the capital of France?","tokens":24}
{"stats":true}
{"cancel":"story"}
```

Read stdout continuously. An accepted request gets an acknowledgment followed by events keyed by ID. Append each `delta`, including any text in the final event. Empty deltas can occur while assembling Unicode. A terminal `finish` is `stop`, `length` or `cancelled`. Invalid commands return an error. IDs can be reused after completion. Closing input drains outstanding work. A fatal error ends the process.

The worker defaults to 8 active slots and a shared 120 MiB KV arena. Use `& $py serve.py --slots 16 --kv-mib 120` for more short requests. Slots range from 1 to 16 with up to 32 queued prompts. The arena accepts 30–480 MiB rounded down to whole pages. Use `--cache dense` for the older fixed 30 MiB per slot. The default PyTorch path uses captured graphs through 128 positions and eager execution beyond that. Use `--no-graphs` to disable capture. Single-turn chat uses a single dense slot without graph capture.

## Direct CUDA attention

Run `& $py serve.py --attention cuda --slots 4` to try direct decoding with the same streaming protocol. The first launch compiles the kernel locally. Use `--attention torch` for the default reference path. Both use PyTorch for prompt processing. See [measurements and numerical limits](CUDA.md) before comparing results. The experimental backend can produce different logits, particularly around close token decisions.

## Long prompts during streaming

The paged worker defaults to adaptive chunking. It processes an isolated prompt in one pass. When other requests are streaming, it splits the incoming prompt and runs one shared decode step between chunks. Only the last chunk produces a token for the new request. Cancelling an unfinished prompt releases its pages immediately between passes.

| Command | Use |
|---|---|
| `& $py serve.py --target-ms 80` | Adapt to recent prefill and decode times. The target is soft. |
| `& $py serve.py --policy fixed --chunk 128` | Favor shorter pauses on existing streams. |
| `& $py serve.py --policy fixed --chunk 512` | Favor a faster first token for the new request. |
| `& $py serve.py --policy full` | Process a whole prompt at once. Dense mode always uses this policy. |

The controller estimates time per prefill token and time per decode step using exponentially weighted averages. It subtracts estimated decode time from the target, rounds the affordable chunk to 64-token increments and caps it at 512 tokens while streaming. To prevent excessive splitting under load it also enforces a minimum rate of progress. A prompt uses at most `ceil(input_tokens / 192)` prefill turns. This bound limits the number of passes. It cannot guarantee a wall-clock deadline. The stats command includes the policy and the number of tokens processed in the partial prompt.

### Arrival benchmark

The main experiment uses 100 measured trials on the laptop GPU. Each cell shows the **median worst pause on existing streams / median incoming time to first token**, both in ms. Smaller values are better. The first two rows use a one-word answer after repeated filler. The other two use synthetic server logs followed by a coding question and a 16-token output budget.

| Input tokens / existing streams | Full | Fixed 128 | Fixed 256 | Fixed 512 | Adaptive |
|---|---:|---:|---:|---:|---:|
| 768 / 1 | 243 / 181 | 158 / 664 | 167 / 300 | 158 / 237 | 152 / 402 |
| 1,792 / 3 | 493 / 407 | 155 / 1,233 | 175 / 749 | 178 / 557 | 153 / 1,005 |
| 1,024 / 2 | 274 / 216 | 140 / 734 | 160 / 408 | 214 / 289 | 133 / 554 |
| 2,048 / 3 | 466 / 306 | 157 / 1,366 | 185 / 853 | 227 / 596 | 161 / 1,227 |

Adaptive reduced the worst pause in 20/20 pairs against full prefill, 15/20 against fixed 256 and 10/20 against fixed 128. It delivered the new first token earlier than fixed 128 in 18/20 pairs, and earlier than fixed 256 in only 4/20. The 80 ms target was frequently missed, including 306 of 330 post-arrival intervals in the 2,048-token adaptive case. Shorter maximum pauses can come with more frequent delays. No policy won on every measure.

Each case uses five repetitions with cyclic policy order after warmup. The arrival follows the fifth token from the newest counting stream. Each incumbent generates 28 tokens. The worst pause is the largest token interval ending after arrival across incumbents in one trial, including intervals crossing arrival and later decode steps. The new request clock starts before tokenization. These are scheduler timings excluding process startup and pipe I/O. Controllers start fresh per trial. All recorded output sequences matched across policies for each workload. Laptop load varied, and five repetitions per case do not establish production tail latency.

The initial 100 exploratory trials in `results/schedule*.jsonl` exposed a 2.17 s wait when the first controller repeatedly chose 64 tokens. The reported table uses the revised controller in `results/bounded*.jsonl`. Both sets use the same four synthetic prompts. They are development measurements.

```powershell
python verify_schedule.py
& $py check_chunks.py
& $py check_schedule.py
& $py check_schedule.py --policy fixed
& $py bench_schedule.py --out runs/arrival.jsonl
& $py bench_schedule.py --logs --out runs/arrival_logs.jsonl
python verify_schedule.py runs/arrival.jsonl
python verify_schedule.py runs/arrival_logs.jsonl
```

The live tests drive the public worker over pipes, cancel an in-progress prefill, reuse its ID, verify interleaved delivery and check final page reclamation. The numerical test checks offset causal masks, including a single-token chunk, after an active row departs.

## Paged KV cache

The worker handles waiting prompts in FIFO order. Each request commits enough pages for its prompt plus the requested output limit minus one. This guarantees room to finish within the KV arena. Slots can remain idle if the next request needs more pages than are available. At the maximum 2,048 input and 512 output tokens, the default arena fits four simultaneous requests. Shorter limits can improve admission.

Each 192 KiB page stores 16 FP16 KV positions across 24 layers. A free list supplies pages on demand, even when the available pages are noncontiguous. At most 15 positions are unused in each active request's final assigned page. Departure releases the pages and swaps only page-table metadata. The reference path gathers each layer's indexed KV positions into temporary tensors for PyTorch attention. Direct CUDA decoding skips this gather.

The stats command reports active and pending counts plus physical KV arena bytes. In paged mode, assigned pages hold current tokens, committed pages include future growth, and free pages include that unassigned growth allowance. Tail tokens count unused assigned positions. Returning pages leaves the arena allocated for reuse.

### Measurements on the RTX 3050 Ti Laptop GPU

Each configuration ran in a fresh process, with one warmup and three measured bursts of 16 counting prompts. Every burst produced the same 398 token IDs across configurations. The peak column measures PyTorch allocations including the model. Timing includes scheduling, tokenization and text decoding and excludes process startup and pipe I/O.

| Cache | Peak active requests | KV arena | Peak allocated | Output tokens/s | Median first token |
|---|---:|---:|---:|---:|---:|
| Dense | 4 | 120 MiB | 1,096 MiB | 203.70 | 704 ms |
| Dense | 16 | 480 MiB | 1,456 MiB | 303.40 | 398 ms |
| Paged | 8 | 120 MiB | 1,096 MiB | 280.86 | 433 ms |
| Paged | 16 | 120 MiB | 1,096 MiB | 326.26 | 357 ms |

At 16 slots paging saved 360 MiB of KV allocation. At peak assignment, 66 of 640 pages held 943 live tokens with 113 unused positions. The rest of the arena remained available for growth and reuse. These short, similar prompts favor batching. Runs were sequential and timing varied, so treat rates as observations rather than a guaranteed speedup.

```powershell
python verify_pages.py
& $py check_pages.py
& $py check_worker.py
& $py bench_pages.py --cache paged --slots 16 --out runs/pages/paged16.json
& $py bench_pages.py --cache dense --slots 16 --out runs/pages/dense16.json
& $py bench_pages.py --cache dense --slots 4 --out runs/pages/dense4.json
& $py bench_pages.py --cache paged --slots 8 --out runs/pages/paged8.json
python verify_pages.py runs/pages
```

The worker test drives two bursts through actual pipes with 16 slots and a 30 MiB arena. It checks all output IDs against the saved dense reference, then verifies that all 160 pages are free. The GPU pool test checks fragmented reuse, compaction, pressure and graph fallback.

## Earlier dense streaming measurements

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
