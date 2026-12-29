# Archived measurements

These observations came from an independent audit of commit `65d5298`. Run `python verify_audit.py` from the repository root to recompute the comparisons without a GPU. The verifier checks the saved rows and recorded outcomes. It does not re-execute the independent GPU harness. See [CUDA.md](../../CUDA.md) for the hardware, power conditions and interpretation.

| Files | What they contain |
|---|---|
| `aligned`, `free`, `compare`, `isolation-torch` | Aligned check output, free-running IDs, teacher-forced FP32 comparisons and batch-composition outcomes |
| `kernel_harness` | FP64 cases, launch validation, replay and source hash. The local source path was shortened to the filename. |
| `matched`, `replay` | AC decode reruns with overlapping GPU activity. Use only to illustrate sensitivity to external load. |
| `matched-2`, `replay-2` | Battery decode reruns. Neither series records a kernel hash. |
| `graph_ablation` | Per-arm timings and recorded equality flags. Raw IDs for this experiment were not retained. |
| `attention`, `sdpa_gqa` | AC single-layer profile and separate battery comparator with native GQA |
| `e2e_speed` | All six worker starts and the short-prompt workload from each run. Each client asked for up to 128 tokens. |
| `stress-*-v2`, `lifecycle-*` | Round summaries without the verbose rejection lists, memory probes, pressure outcomes and idle cancellation timings |
| `conditions` | SM clock samples in MHz within logged job windows, including startup. AC and battery labels follow audit notes. A power-limit reading alone does not identify the power source. |

The original matched trace in the parent directory predates graph metadata. The verifier reports missing provenance instead of inferring a measured limit. The two original unbounded schedule traces are recognized by content hash. Legacy stream reports without a declared pair count are checked against the historical four-pair or six-pair design. These structural checks cannot authenticate a report or reconstruct missing tensor values.
