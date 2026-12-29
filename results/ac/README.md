# AC release data

These runs used local commit `fd5e408`, Qwen2.5-0.5B-Instruct, FP16 and PyTorch 2.7.1+cu126 on Windows with a 4 GB NVIDIA RTX 3050 Ti Laptop GPU. The [README](../../README.md) gives the pinned checkpoint and installation steps. The [CUDA notes](../../CUDA.md) explain the comparisons. From the repository root run `python verify_release.py` with Python 3.10. The [CPU workflow](../../.github/workflows/cpu-checks.yml) also runs the stream inspectors.

| File group | Scope |
|---|---|
| `matched*.json`, `replay*.json` | Three processes for each graph policy. The first pair ran matched then extended. The second pair reversed the order. The last pair returned to the first order. Each process collected four alternating pairs per shape after warmup. Compare ratios of median times within each process. |
| `graph_ablation.json` | Six rotated trials of each arm at each shape. The independent harness retained equality flags, not the raw IDs for this experiment. |
| `attention.json`, `sdpa_gqa.json`, `activations.json` | Layer timing, the native GQA comparator, and 432 attention calls shadowed against FP32. |
| `e2e_speed.json` | Three starts per backend. The worker processed four long prompts, four short prompts and one long prompt in that order. Wall time excludes startup. |
| `worker-*.json` | Client summaries, malformed-prompt response, subsequent valid finish, stress round summaries, deliberately repeated IDs and the ordered acceptance and finish events. Token text and the full external probe logs are omitted. |
| `pages/` | Dense and paged memory runs across four slot configurations. |
| `eager.json`, `batched.json`, `stream-replay.json` | Original streaming experiments rerun with pair counts. |
| `arrival*.jsonl` | Long-prompt arrival measurements with the bounded controller and four alternatives. |

## Conditions and limits

Jobs ran serially on AC power with unlocked clocks. An idle Cursor GPU process was allowed. The monitor sampled Windows per-engine counters for Cursor about every two seconds and checked the NVIDIA process list against the job's process tree about once a second. The monitor retained samples with a live GPU context for the indicated job, including intervals when its kernels were idle. One-second boundary samples attributable to an adjacent job were excluded. Brief activity between samples can go undetected. Monitoring has overhead. The three process repeats are from one session on one machine.

Each `conditions-*.json` file contains the start and end time, Windows AC flags (1 means connected), Cursor samples and GPU samples. Cursor rows contain Unix time and the compute, 3D and copy percentages. GPU rows contain Unix time, SM MHz, utilization percentage, memory used in MiB, board power in watts, temperature in °C and the NVIDIA clock event bitmask. GPU memory usage includes other contexts. PyTorch allocation figures come from the individual benchmark reports.

The first stress probe flagged a PyTorch event after completion without retaining the sequence. That observation is unresolved. Both backends were rerun with ordered event logging. In the repeat, the PyTorch probe flagged two IDs because its bookkeeping allowed only one lifetime per ID. Each of those two IDs was accepted again after finishing. The verifier tracks new acceptances and rejects extra finishes without a new acceptance.

Offline checks validate recorded values, coverage and consistency. The project includes the worker and its own benchmarks. Several independent audit experiments are preserved as data only. The checks cannot independently authenticate measurements or rerun those external experiments.
