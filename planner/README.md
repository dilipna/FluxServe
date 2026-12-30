# GPU capacity planner

[Open the planner](https://fluxserve.glassy-emu-2099.chatgpt.site) or serve the static files locally from the repository root.

```sh
python -m http.server 8000 --directory planner/site --bind 127.0.0.1
```

Open [localhost](http://127.0.0.1:8000/). No build step, API key or model download is needed for the planner. The browser computes a reservation bound for the shipped FP16 Qwen2.5-0.5B-Instruct worker. Use the benchmark tab for recorded measurements on one laptop GPU.

## Try a real workload

After the [worker setup](../README.md), save one burst of 1–16 generation requests in `runs/requests.jsonl`. Create the ignored `runs` folder first. For example, try these two lines.

```jsonl
{"id":"a","prompt":"Name a city in France.","tokens":16}
{"id":"b","prompt":"What is 2 + 2?","tokens":16}
```

Run `python workload.py runs/requests.jsonl runs/counts.csv` from the repository root. Use a new output filename. This runs the worker's tokenizer and chat template locally with the downloaded model files. It validates IDs and token limits through the scheduler. It writes just two numeric columns, `input_tokens,max_new_tokens`. Keep prompt files private.

In **Import workload**, select the CSV and click **Apply workload**. Inspect the breakdown, adjust active slots and KV cache, then run the launch command in your worker environment. Submit the original JSON Lines at the worker's ready event. The exported plan describes the configuration. It does not include or replay prompts.

**Copy link** encodes the settings and counts in the URL fragment. Anyone with that link can recover the counts. The planner does not send the CSV to an inference service.

## Interpret the numbers

- Each 16-token page holds 192 KiB. The worker rounds the arena down to whole pages.
- Reserve `ceil((input + max_new_tokens - 1) / 16)` pages per request. The final generated token needs no subsequent decode step. The worker physically assigns pages as context grows.
- Start with an empty pool and stop at the first slot or reservation failure. Subsequent smaller requests cannot bypass the waiting request. Early completion or cancellation can free capacity.
- The minimum whole-MiB budget rounds the sum of page reservations up, subject to the worker's 30 MiB minimum. Total GPU memory also needs to cover weights, runtime state and temporary buffers. Check free VRAM before running.
- This calculation does not simulate latency, estimate a safe request rate or predict out-of-memory failures. Benchmark charts use independent fixed traces. They do not change with the plan.

## Verify

Run from the repository root with Python 3.10 and Node 22 or newer.

```sh
python -m unittest discover
node --test planner/test.mjs
python planner/check.py
python planner/evidence.py
```

The parity test checks the actual Python page ledger on 2,000 seeded bursts and 45 boundary cases. The evidence check rebuilds the chart values from [release files](../results/ac). To update chart data after reviewing new evidence, run `python planner/evidence.py --write`.

For optional browser tests, copy `planner/browser.mjs` to an empty temporary directory. Install `playwright-core@1.66.1` there using npm. Run `node browser.mjs` against the public site or `node browser.mjs http://127.0.0.1:8000/` against the local server. Requires Edge or set `BROWSER_CHANNEL=chrome` for installed Chrome. The test isolates clipboard writes with an in-memory substitute. It exercises sharing, downloads, file import, validation, presets, mobile widths and benchmark navigation.
