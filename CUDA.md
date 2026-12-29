# Direct paged decoding

The experimental backend targets Qwen2.5-0.5B-Instruct on one NVIDIA GPU. Start the JSON Lines worker from [the project setup](README.md) with `& $py serve.py --attention cuda --slots 4`. The ready message identifies the backend. To use the reference implementation, omit the flag or pass `--attention torch`.

## Implementation

- [attention.cu](attention.cu) launches one block of 128 threads per request and query head. Fourteen query heads share two KV heads, each with 64 channels. Eight lanes cooperate on a dot product. Each block stores scores in shared memory, subtracts their maximum, then accumulates weighted values across four warps. Inputs and outputs use FP16. Dot products, softmax and value reductions use FP32.
- The kernel reads logical positions through the live page table, with 16 positions per page. Each row reads through its latest valid position. No dense KV gather or per-query-head KV expansion is needed. Cache writes, output projection, prefill and the rest of the transformer still use PyTorch.
- [cuda_decode.py](cuda_decode.py) compiles the local source with NVIDIA NVRTC from the tested Windows CUDA 12.6 PyTorch wheel. The CUDA driver loads the compiled module once per process and launches it on the current PyTorch stream. No external compiler or downloaded binary is required beyond the existing project dependencies.
- CUDA graphs use stable page-table addresses with updated positions. The direct kernel reserves shared score storage for up to 2,560 tokens and loops over each live length. PyTorch graphs cover 128 positions to bound padded gathers. Both backends can run with `--no-graphs`.
- The integration assumes the existing contiguous FP16 layout, one device and up to 16 streams. It is inference-only. The page allocator owns the indices. The launcher checks metadata and the kernel traps on invalid physical page numbers or position bounds.

An invalid allocator-owned page index or position triggers a device trap. Restart the worker after such a fault. The harness checked malformed host arguments separately. No invalid page was observed during the stress runs.

## Correctness before speed

[The kernel harness](results/audit/kernel_harness.json) checked the compiled source hash, deterministic repeats and stream behavior. All 72 seeded cases passed against FP64. The peak absolute error was 0.00097211. Six graph replays after page remapping were bitwise equal to eager execution. All 23 malformed host calls were rejected.

The [matched](results/cuda_decode.json) and [extended](results/cuda_replay.json) traces agree on greedy IDs for **12 decode steps** across six shapes. On [64 free-running steps](results/audit/free.json), PyTorch agreed with Transformers on 19/19 sequences and CUDA on 17/19. The longer comparison includes synthetic inputs and chat prompts.

**Strict parity fails in each saved decode trace.** At absolute tolerance 0.125 and relative tolerance 0.005, 74 of 27,348,480 logits miss. The [FP32 oracle](results/audit/compare.json) places those logits at ranks 354–150,155. PyTorch was closer to FP32 on all 74. The largest PyTorch FP16 deviation from FP32 anywhere in this test was 0.1874. Both paths agreed with FP32 on all 180 teacher-forced top choices. A separate gravity prompt illustrates how rounding can still affect generation. At step 3, an FP32 margin of 0.00297 became an exact tie on CUDA. The [worker math](results/cuda_worker_math.txt) and [default reduction](results/cuda_default_math.txt) diagnostics use different GEMM settings.

## Separating the kernel from graph replay

Measurements use **one RTX 3050 Ti Laptop GPU, 4 GB, Windows, PyTorch 2.7.1+cu126**. Clocks were unlocked. The [release runs](results/ac) used AC power with an idle Cursor GPU context. The [earlier audit](results/audit) includes battery runs and a contaminated AC comparison. Their timings are reported separately.

### AC release measurements at fd5e408

The [four-arm experiment](results/ac/graph_ablation.json) rotated the order of the backends and graph limits after a warmup. The table gives median milliseconds and ranges across six trials per cell, with [active SM clocks of 780–1,485 MHz](results/ac/conditions-graph_ablation.json). Each trial delivers 12 decode steps to the host, excluding prefill, scheduling, startup and pipe I/O. The harness recorded token equality on all 144 trials across six input shapes.

| Four 2,048-token prompts | Limit 128, eager | Limit 2,560, replayed |
|---|---:|---:|
| PyTorch gather + SDPA | 515.7 (497.2–540.5) | 459.0 (452.3–466.6) |
| Direct CUDA | 389.6 (327.0–427.5) | 241.5 (238.1–244.0) |

At this shape, holding execution mode fixed gives ratios of medians of 1.32× eager and 1.90× replayed. Holding direct CUDA fixed, widening the graph reduced the median from 389.6 to 241.5 ms. The effects interact. Subtracting ratios would give a misleading estimate of either contribution.

For the short mixed batch (72, 84, 96 and 108 positions), the same change increased PyTorch time from 187.0 ms (185.5–188.2) to 581.3 ms (577.3–588.0). Direct CUDA went from 164.2 ms (163.8–164.9) to 164.6 ms (163.9–165.2). The PyTorch graph gathers padded KV positions, while the kernel walks only the live pages.

### AC process repeats

For four 2,048-token prompts, matched-cutoff ratios spanned **1.36–1.55×** across three processes. The two columns below divide median PyTorch time by median CUDA time over four alternating pairs after warmup in each process. Both paths run eagerly at this length in the matched column. The second column changes both the kernel and graph coverage. Its ratios span 2.15–2.39×. The clock links give the sampled SM range with a live GPU context.

| Run on AC | Matched limits, 128 | PyTorch 128, CUDA 2,560 |
|---|---:|---:|
| 1 | [1.40×](results/ac/matched.json) · [780–1,485 MHz](results/ac/conditions-matched.json) | [2.39×](results/ac/replay.json) · [780–1,590 MHz](results/ac/conditions-replay.json) |
| 2 | [1.55×](results/ac/matched2.json) · [780–1,485 MHz](results/ac/conditions-matched2.json) | [2.30×](results/ac/replay2.json) · [210–1,732 MHz](results/ac/conditions-replay2.json) |
| 3 | [1.36×](results/ac/matched3.json) · [210–1,485 MHz](results/ac/conditions-matched3.json) | [2.15×](results/ac/replay3.json) · [210–1,605 MHz](results/ac/conditions-replay3.json) |

All six reports record both limits and the SHA-256 of attention.cu. They reproduce the same 74 strict misses per report and the same greedy IDs. The processes shared a laptop session, so the ranges describe observed variation on this machine.

### AC worker timings

[Three starts per backend](results/ac/e2e_speed.json) alternated order between repeats. [Active SM clocks](results/ac/conditions-e2e_speed.json) ranged from 210 to 1,545 MHz. All six workers produced identical token IDs per workload. Each request allowed up to 128 output tokens. The long prompts reached EOS early. The measurements include the worker protocol and scheduling but exclude startup.

| Prompts | Actual output tokens per batch | PyTorch wall time | CUDA wall time |
|---|---:|---:|---:|
| Four short | 422 | 2.516–3.108 s | 1.268–1.350 s |
| Four near 2,000 tokens | 52 | 2.027–2.993 s | 1.333–1.458 s |
| One near 2,000 tokens | 13 | 0.658–0.744 s | 0.355–0.358 s |

Time to ready was 10.29–13.00 s for PyTorch and 11.13–13.00 s for CUDA. These are new processes within a session. Filesystem caches were not flushed.

### AC single-layer measurements

At 16 × 2,048, the [project profile](results/ac/attention.json) and [independent GQA comparator](results/ac/sdpa_gqa.json) gave median PyTorch-to-direct time ratios of 4.00–4.05×. Their active SM clock ranges were [1,290–1,845 MHz](results/ac/conditions-attention.json) and [780–1,942 MHz](results/ac/conditions-sdpa_gqa.json), respectively. Here are all three paths from the comparator on AC. These are layer timings only.

| Attention | Median µs (nine-sample range) | Temporary allocation |
|---|---:|---:|
| Gather, repeat and SDPA | 2,184 (2,169–3,884) | 120 MiB |
| SDPA with native GQA | 4,924 (4,920–5,467) | 386 MiB |
| Direct CUDA | 546 (530–710) | 28 KiB |

### Earlier battery experiment at 65d5298

The [audit clock records](results/audit/conditions.json) include setup and idle intervals. Power labels follow the audit notes.

The [four-arm experiment](results/audit/graph_ablation.json) rotated execution order after one warmup per arm. Each cell gives the median and observed range in milliseconds across six trials of four 2,048-token prompts, **on battery at 210–1,485 MHz**. Each trial measured 12 decode steps including blocking delivery of IDs. It excluded prefill, startup, graph capture, tokenization, scheduling and worker I/O. All arms recorded matching IDs.

| Attention | Graph limit 128, eager at this length | Graph limit 2,560, replay at this length |
|---|---:|---:|
| PyTorch gather + SDPA | 2,182 (1,950–2,322) | 620 (606–633) |
| Direct CUDA | 1,988 (1,734–2,029) | 282 (275–289) |

At fixed graph coverage the ratios of medians were 1.10× eager and 2.20× replayed for this batch. Across long shapes the eager ratios were 1.10–1.16×. With full replay, a single 2,048-token request only reached 1.15× while the mixed long batch reached 1.96×. Holding the direct kernel fixed and enabling replay accounts for most of the combined change. Broad PyTorch graphs pay for padded gathers even on short inputs. At the two short shapes, widening the graph made PyTorch take 2.08–3.01× as long. Reading only live positions makes wide graphs practical.

### Historical sensitivity to power and load

These are ratios of PyTorch to CUDA median decode time at four 2,048-token prompts, four alternating pairs per trace after warmup. The last column changes both attention and graph coverage. The two audit reruns span **1.21–1.28× matched** and **4.11–8.05× combined**. The AC series overlapped another GPU job and is included to show the confound. Neither series establishes a portable speedup.

| Conditions | Matched limits | Extended CUDA replay |
|---|---:|---:|
| AC, overlapping GPU job, 210–1,485 MHz | [1.28×](results/audit/matched.json) | [4.11×](results/audit/replay.json) |
| Battery, 210–1,920 MHz matched and 210–1,485 MHz extended | [1.21×](results/audit/matched-2.json) | [8.05×](results/audit/replay-2.json) |

The original saved run lacks a power and clock log. Its matched trace also lacks both graph limits and the source hash. **Provenance not recorded** remains visible in the verifier. The historical replay and activation files lack the source hash too. New runs record it. No missing fields have been backfilled.

### Historical single-layer comparison

At 16 × 2,048, the ratio of median times across the [AC profile](results/audit/attention.json) (210–1,830 MHz) and [battery comparator](results/audit/sdpa_gqa.json) (210–1,485 MHz) ranged from 4.34× to 5.07×. This isolates one layer. The default comparator gathers pages, expands KV heads sevenfold with `repeat_interleave` and calls masked SDPA.

| Battery, 210–1,485 MHz, nine samples | Median µs (range) | Temporary allocation |
|---|---:|---:|
| Project PyTorch path | 5,276 (5,176–5,539) | 120 MiB |
| SDPA with `enable_gqa=True` | 9,750 (9,350–10,039) | 386 MiB |
| Direct CUDA | 1,040 (987–1,121) | 28 KiB |

### Limits and next experiments

[Three starts per backend](results/audit/e2e_speed.json) on battery at 210–1,485 MHz took 47.82–49.49 s for PyTorch and 49.79–120.22 s for CUDA. NVRTC compiles at each CUDA startup. A source- and environment-keyed compilation cache and graph buckets at 128, 512 and 2,560 positions are future experiments. Neither is enabled. This setup did not support a vLLM or FlashInfer comparison. No Linux GPU, second GPU, locked-clock, Compute Sanitizer or Nsight results are available.

## Reproduce

Run from the project root. Use new filenames for recorded runs. The saved-report verifier uses the standard library and recomputes timing summaries. Rechecking individual tensors requires the GPU scripts.

```powershell
python verify_cuda.py
python verify_release.py
& $py profile_attention.py --out runs/attention.json
& $py check_activation.py --out runs/activations.json
& $py bench_decode.py --matched-graphs --out runs/matched.json
& $py bench_decode.py --out runs/replay.json
& $py check_gpu.py --direct --worker-math
& $py check_pages.py --attention cuda
& $py check_stream.py --attention cuda
& $py check_stream.py --attention cuda --no-graphs
& $py check_schedule.py --attention cuda
& $py check_worker.py --attention cuda
```
