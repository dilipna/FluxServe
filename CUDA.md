# Direct paged decoding

The experimental backend targets Qwen2.5-0.5B-Instruct on one NVIDIA GPU. Start the JSON Lines worker from [the project setup](README.md) with `& $py serve.py --attention cuda --slots 4`. The ready message identifies the backend. To use the reference implementation, omit the flag or pass `--attention torch`.

## Implementation

- [attention.cu](attention.cu) launches one block of 128 threads per request and query head. Fourteen query heads share two KV heads, each with 64 channels. Eight lanes cooperate on a dot product. Each block stores scores in shared memory, subtracts their maximum, then accumulates weighted values across four warps. Inputs and outputs use FP16. Dot products, softmax and value reductions use FP32.
- The kernel reads logical positions through the live page table, with 16 positions per page. Each row reads through its latest valid position. No dense KV gather or per-query-head KV expansion is needed. Cache writes, output projection, prefill and the rest of the transformer still use PyTorch.
- [cuda_decode.py](cuda_decode.py) compiles the local source with NVIDIA NVRTC from the tested Windows CUDA 12.6 PyTorch wheel. The CUDA driver loads the compiled module once per process and launches it on the current PyTorch stream. No external compiler or downloaded binary is required beyond the existing project dependencies.
- CUDA graphs use stable page-table addresses with updated positions. The direct kernel reserves shared score storage for up to 2,560 tokens and loops over each live length. PyTorch graphs cover 128 positions to bound padded gathers. Both backends can run with `--no-graphs`.
- The integration assumes the existing contiguous FP16 layout, one device and up to 16 streams. It is inference-only. The page allocator owns the indices. The launcher checks metadata and the kernel traps on invalid physical page numbers or position bounds.

## What changed on the 4 GB RTX 3050 Ti Laptop GPU

The six prompt shapes below use a counting instruction after repeated log text. Rates are aggregate output tokens per second for the full model's **decode phase**. Each cell shows PyTorch / direct CUDA. Columns are separate experiments with separate reference measurements.

| Prompt lengths | Both graph limits at 128 | CUDA limit extended to 2,560 |
|---|---:|---:|
| 96 | 89.31 / 90.09 | 97.37 / 101.16 |
| 512 | 18.08 / 26.98 | 19.50 / 77.12 |
| 2,048 | 21.13 / 20.80 | 20.36 / 46.29 |
| 72, 84, 96, 108 | 306.07 / 332.81 | 312.86 / 350.09 |
| 128, 511, 1,024, 2,048 | 71.96 / 82.69 | 69.29 / 207.41 |
| Four at 2,048 | 72.37 / 83.35 | 81.95 / 207.23 |

At four 2,048-token prompts the matched comparison showed a 1.15× gain. With extended replay the combined gain was 2.53×. The single 2,048-token matched comparison was slightly slower with CUDA. Rates divide 12 steps times batch width by median elapsed time over four alternating pairs after one warmup per path. Each step includes blocking delivery of token IDs to the host. Prefill, compilation, graph capture, tokenization, scheduling and pipe I/O are excluded. The two pools share weights. This is a small laptop experiment with variable system load.

### Single-layer profile

[CUDA event traces](results/cuda_attention.json) cover 15 shapes. The 16-request, 2,048-token case took 2,995 µs for PyTorch gather, KV expansion and attention versus 728 µs for direct attention. Incremental peak PyTorch allocation was 120 MiB versus 28 KiB for the output. This excludes the allocated KV arena, GPU shared memory and other model layers.

The profile uses a side stream, warmup, alternating order and medians of nine samples, with 16 graph replays of eight calls each per sample. The PyTorch path gets precomputed gather indices and a mask. Both paths exclude KV writes. An exploratory one-call graph profile showed that launch overhead can erase gains on short inputs. The unrolled microbenchmark isolates device work and should not be used as a serving speed estimate.

## Numerical limits

- All 45 synthetic cases passed comparisons to PyTorch SDPA and an independent FP32 reconstruction, including ragged batches, page boundaries, masked NaNs and extreme scores. Maximum absolute errors were 0.001953 against SDPA and 0.000967 against FP32. The respective absolute/relative tolerance pairs were 0.003/0.003 and 0.0015/0.001.
- [432 real attention calls](results/cuda_activations.json) were evaluated on the same per-layer inputs. Mean layer RMSE against FP32 was 0.0000692 for direct CUDA and 0.0000738 for PyTorch. These comparisons use the direct path's activations.
- The six decoder workloads matched all 180 teacher-forced top-1 predictions and all greedy sequences in each experiment. **Strict logit parity failed.** In each run 74 of 27,348,480 logits exceeded the existing absolute 0.125 and relative 0.005 tolerance. The misses were concentrated in one step of the 96-token case. The largest absolute difference was 0.203125. The logit checks use eager execution, while timed generation uses the indicated graph settings.
- On the independent Transformers suite, [worker math](results/cuda_worker_math.txt) matched 104/104 teacher-forced top-1 predictions. [PyTorch default reductions](results/cuda_default_math.txt) matched 103/104. The gravity prompt had a 0.015625 reference logit gap at step 3. The worker disables reduced-precision partial reductions for FP16 matrix multiplication. Exact token agreement on other prompts is not guaranteed. PyTorch remains the default.

## Reproduce

Run from the project root. Use new filenames for recorded runs. The saved-report verifier uses the standard library and recomputes timing summaries. Rechecking individual tensors requires the GPU scripts.

```powershell
python verify_cuda.py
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

Two diagnostic commands expose the known discrepancies. `python verify_cuda.py --strict` exits nonzero for any saved logit tolerance miss. `& $py check_gpu.py --direct` uses PyTorch's default reductions and exits nonzero for the observed token mismatch.
