# FluxServe

How much work can a single 4 GB GPU handle while keeping generation responsive?

FluxServe is a local inference experiment using Qwen2.5-0.5B-Instruct. It currently includes a Transformers reference benchmark and a PyTorch decoder with its own fixed-capacity KV cache. The command-line demo runs one prompt at a time. Concurrent scheduling and paged attention are future work.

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

Run a prompt offline. A cold start includes Python imports, model verification and loading. The demo prints the completed answer and accepts up to 2,048 input tokens including the chat template.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py chat.py "What is the capital of France?" --tokens 32
```

[Model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Pinned checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

## Reproduce the experiment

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

## Observed reference results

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

`runtime.py` loads safetensors directly and implements RMSNorm, rotary position embeddings, grouped-query attention, gated feed-forward layers and a tied output projection. It delegates tensor operations and attention to PyTorch. FP16 keys and values occupy 12 KiB per token across 24 layers before temporary attention buffers. The contiguous cache reserves the whole requested capacity upfront. Sessions require aligned rows with no padding.

`check_gpu.py` checks logits on each step against Transformers, requires identical greedy IDs, tests split prefill after a cache reset and rejects overflow. These correctness checks are separate from the reference timing runs.
