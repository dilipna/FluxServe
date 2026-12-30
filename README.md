# FluxServe

[![CPU evidence checks](https://github.com/dilipna/FluxServe/actions/workflows/cpu-checks.yml/badge.svg?branch=main)](https://github.com/dilipna/FluxServe/actions/workflows/cpu-checks.yml)

**[Try the capacity planner](https://fluxserve.glassy-emu-2099.chatgpt.site)** · [Inspect recorded GPU trials](https://fluxserve.glassy-emu-2099.chatgpt.site/#benchmarks) · [Run locally](https://fluxserve.glassy-emu-2099.chatgpt.site/#guide)

**[Take the two-minute developer trial](https://fluxserve.glassy-emu-2099.chatgpt.site/#trial)**. Can you fit eight requests into the smallest possible KV cache? No GPU or installation required. Choose **Give feedback** even if you get stuck. Tell us what decision you were trying to make and where the planner helped or fell short.

You can also import [your own token counts](planner/README.md). Planning runs in the browser. Actual generation runs on your GPU. [Share a public field report](https://github.com/dilipna/FluxServe/issues/new?template=trial.md) after trying either path. Keep prompts, logs and private data out of issues.

FluxServe is a single-GPU inference worker for Qwen2.5-0.5B-Instruct. It implements the decoder, continuous batching, streaming, cancellation and a paged KV cache. The default PyTorch path matched Hugging Face Transformers token for token on [19 sequences of 64 steps](results/audit/free.json). An experimental CUDA kernel reads KV pages directly.

```text
UTF-8 JSON Lines → FIFO admission with KV reservations → adaptive chunked prefill
                 → shared KV pages (16 tokens, 192 KiB each)
                 → PyTorch gather + SDPA     → graph replay through position 128
                 → or direct CUDA via NVRTC  → graph replay through position 2,560
```

## Check the results without a GPU

With Git and Python 3.10, run the tests and recompute the [release measurements](results/ac) using only the standard library.

```shell
git clone https://github.com/dilipna/FluxServe.git
cd FluxServe
python -m unittest discover -v
python verify_release.py
```

For the implementation, start with the [scheduler](scheduler.py), [paged cache](paged.py) and [CUDA kernel](attention.cu). The [benchmark analysis](CUDA.md) separates attention changes from graph replay and explains the numerical differences.

## What held up in testing

- [Aligned reference checks](results/audit/aligned.json) reported zero maximum logit error on nine shapes. Split prefill had small differences. FP16 rounding can change a near-tied token with batch composition. In the [isolation test](results/audit/isolation-torch.json), seven of eight default outputs were unchanged.
- [Independent kernel checks](results/audit/kernel_harness.json) covered 72 FP64 comparisons, six graph remaps and 23 invalid launches. The largest observed absolute difference from FP64 was 0.000973 rounded up.
- **Strict logit parity fails.** CUDA matched 17 of 19 free-running sequences. [CUDA.md](CUDA.md) explains the 74 out-of-tolerance logits, the gravity prompt tie and how graph coverage affects performance.
- In [three AC runs per backend](results/ac/e2e_speed.json), four concurrent short prompts produced the same 422 tokens in **2.516–3.108 s with PyTorch and 1.268–1.350 s with CUDA**. This measures wall time after startup, including scheduling and pipe I/O, on one 4 GB RTX 3050 Ti Laptop GPU under Windows and PyTorch 2.7.1+cu126. [Active SM clocks](results/ac/conditions-e2e_speed.json) ranged from 210 to 1,545 MHz. CUDA changes both the attention implementation and graph coverage.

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

FluxServe code is available under the [MIT License](LICENSE). Qwen weights are a separate download under Apache-2.0 per the [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Pinned checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

## Stream multiple requests

Start a persistent worker with `& $py serve.py`. Wait for the ready message. Enter one JSON object per line or connect a subprocess over UTF-8 pipes. For example, submit these lines while the first answer is streaming.

```jsonl
{"id":"story","prompt":"Write a short story about a fox.","tokens":96}
{"id":"city","prompt":"What is the capital of France?","tokens":24}
{"stats":true}
{"cancel":"story"}
```

Read stdout continuously. An accepted request gets an acknowledgment followed by events keyed by ID. Append each `delta`, including any text in the final event. Empty deltas can occur while assembling Unicode. A terminal `finish` is `stop`, `length` or `cancelled`. Invalid commands return an error. IDs can be reused after completion. Closing input drains outstanding work. A fatal error ends the process. Prompts pass through the chat template unchanged, so markers such as `<|im_start|>` inside a prompt become real special tokens. Treat the worker as a local tool for trusted clients. In rare cases, the generated tokens for a prompt can depend on which other requests share its batch, when two candidate tokens are within FP16 rounding of each other.

The worker defaults to 8 active slots and a shared 120 MiB KV arena. Use `& $py serve.py --slots 16 --kv-mib 120` for more short requests. Slots range from 1 to 16 with up to 32 queued prompts. The arena accepts 30–480 MiB rounded down to whole pages. Use `--cache dense` for the older fixed 30 MiB per slot. The default PyTorch path uses captured graphs through 128 positions and eager execution beyond that. Use `--no-graphs` to disable capture. Single-turn chat uses a single dense slot without graph capture.

## Direct CUDA attention

Run `& $py serve.py --attention cuda --slots 4` to try direct decoding with the same streaming protocol. Each new CUDA worker compiles the kernel locally. Use `--attention torch` for the default reference path. Both use PyTorch for prompt processing. See [measurements and numerical limits](CUDA.md) before comparing results. The experimental backend can produce different logits, particularly around close token decisions. Its speed advantage varied several-fold between sessions on the laptop GPU, so read CUDA.md before quoting ratios.

## Long prompts during streaming

The paged worker defaults to adaptive chunking. It processes an isolated prompt in one pass. When other requests are streaming, it splits the incoming prompt and runs one shared decode step between chunks. Only the last chunk produces a token for the new request. Cancelling an unfinished prompt releases its pages immediately between passes.

| Command | Use |
|---|---|
| `& $py serve.py --target-ms 80` | Adapt to recent prefill and decode times. The target is soft. |
| `& $py serve.py --policy fixed --chunk 128` | Favor shorter pauses on existing streams. |
| `& $py serve.py --policy fixed --chunk 512` | Favor a faster first token for the new request. |
| `& $py serve.py --policy full` | Process a whole prompt at once. Dense mode always uses this policy. |

The controller estimates time per prefill token and time per decode step using exponentially weighted averages. It subtracts estimated decode time from the target, rounds the affordable chunk to 64-token increments and caps it at 512 tokens while streaming. To prevent excessive splitting under load it also enforces a minimum rate of progress. A prompt uses at most `ceil(input_tokens / 192)` prefill turns. This bound limits the number of passes. It cannot guarantee a wall-clock deadline. The stats command includes the policy and the number of tokens processed in the partial prompt.

In [100 arrival trials](results/ac/arrival.jsonl) across [two workloads](results/ac/arrival_logs.jsonl), all five policies produced identical token IDs within each scenario. Adaptive prefill shortened the worst pause for existing streams in all 20 paired comparisons with full prefill, at the cost of a later first token for the incoming request. A 128-token fixed chunk usually kept pauses shorter still. These were AC runs on the same laptop with active SM clocks of 780–1,485 MHz.

## Paged KV cache

Across three recorded bursts at 16 slots, peak PyTorch allocation including the model fell from **1,456.3 MiB dense to 1,096.3 MiB paged** on the 4 GB laptop. The dense configuration assigns 30 MiB per slot. The paged configuration shares a 120 MiB arena. All four [cache configurations](results/ac/pages) produced identical IDs for 1,194 tokens each. These are short requests. Memory savings depend on how much context each request actually uses.

The worker handles waiting prompts in FIFO order. Each request commits enough pages for its prompt plus the requested output limit minus one. This guarantees room to finish within the KV arena. Slots can remain idle if the next request needs more pages than are available. At the maximum 2,048 input and 512 output tokens, the default arena fits four simultaneous requests. Shorter limits can improve admission.

Each 192 KiB page stores 16 FP16 KV positions across 24 layers. A free list supplies pages on demand, even when the available pages are noncontiguous. At most 15 positions are unused in each active request's final assigned page. Departure releases the pages and swaps only page-table metadata. The reference path gathers each layer's indexed KV positions into temporary tensors for PyTorch attention. Direct CUDA decoding skips this gather.

The stats command reports active and pending counts plus physical KV arena bytes. In paged mode, assigned pages hold current tokens, committed pages include future growth, and free pages include that unassigned growth allowance. Tail tokens count unused assigned positions. Returning pages leaves the arena allocated for reuse.

## What happens under load

The [PyTorch](results/ac/worker-torch.json) and [CUDA](results/ac/worker-cuda.json) release checks each completed 120 client requests, rejected malformed Unicode and served the next request. Separate stress runs used 16 slots and a 30 MiB arena. Each backend returned 160/160 pages after each of three 120-submission rounds. Counting the pressure burst and deliberate ID reuse, all 393 PyTorch and 394 CUDA acceptances had one terminal event each.

An initial PyTorch run flagged a late event without recording the full sequence. In the instrumented repeat, the same warning appeared twice. Both traces show a new acceptance between finishes. A duplicate sent while the client still considers a request live can reach the worker after completion. Use a fresh ID for every submission unless you have processed the terminal event.

### Earlier audit at 65d5298

[PyTorch](results/audit/stress-torch-v2.json) and [CUDA](results/audit/stress-cuda-v2.json) each ran three rounds of 120 mixed submissions with 16 slots and a 30 MiB arena. Submissions included cancellations and queue rejections. Each round ended with 160/160 free pages and zero reported protocol problems. In a separate pressure burst, each backend finished all 34 accepted requests exactly once.

FIFO prevents later arrivals from bypassing the head. Reservations can leave slots idle even with queued work. That occurred in 47–67 of 97–118 samples per round. Across the six rounds, median first-token latency ranged from 6.43 to 10.78 s and the maximum reached 17.2 s. Median cancellation acknowledgment ranged from 41 to 106 ms, peaking at 392 ms under load, compared with 15–28 ms when idle. These [AC measurements](results/audit/conditions.json) used the same laptop with unlocked 210–1,485 MHz SM clocks. They describe bursts against a deliberately small cache.

Allocated GPU memory stayed at 1,004.5 MiB after each round. PyTorch's caching allocator increased reserved memory from 1,394 to 1,560 MiB on the default path, including warmup. Flat allocated bytes over three rounds give limited evidence about longer runs.

## Verify a checkout

Run the CPU checks with Python 3.10 from this directory. The [workflow](.github/workflows/cpu-checks.yml) lists every saved trace, including legacy runs. The last command below should exit **1** for the documented discrepancy.

```powershell
python -m unittest discover -v
python verify_pages.py
python verify_schedule.py
python verify_cuda.py
python verify_audit.py
python verify_release.py
python verify_cuda.py --strict
```

For GPU checks after installation, use AC power and run one command at a time. Check for other GPU jobs before each launch. Record battery status (1 means discharging), power, temperature and clocks throughout any benchmark. Use new output paths. The [CUDA protocol](CUDA.md) covers the paired decode experiments.

```powershell
Get-CimInstance Win32_Battery | Select-Object BatteryStatus
nvidia-smi
& $py check_gpu.py
& $py check_pages.py
& $py check_worker.py
& $py check_client.py
& $py check_client.py --attention cuda
& $py check_schedule.py
& $py bench_schedule.py --out runs/arrival.jsonl
python verify_schedule.py runs/arrival.jsonl
```

[AC release evidence](results/ac) was collected from `fd5e408`. [Saved audit data](results/audit) comes from revision `65d5298`. The offline checks recompute summaries and check recorded observations. They cannot rerun GPU arithmetic, establish the authenticity of a record or predict performance on another system. The worker fixes do not change the kernel, scheduler policy or graph limits.

## Decoder

`runtime.py` loads safetensors directly and implements RMSNorm, rotary position embeddings, grouped-query attention, gated feed-forward layers and a tied output projection. It delegates tensor operations and attention to PyTorch. FP16 keys and values occupy 12 KiB per token across 24 layers before temporary attention buffers. The original Session reference uses aligned rows. BatchPool tracks independent positions.

`check_gpu.py` checks logits on each step against Transformers, requires identical greedy IDs, tests split prefill after a cache reset and rejects overflow. These correctness checks are separate from the reference timing runs.
