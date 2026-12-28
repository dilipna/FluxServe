"""Reconstruct Phase 4 results from the saved bursts, without GPU dependencies."""
import argparse
import json
from math import isfinite
from pathlib import Path

from metrics import percentile


def verify(directory):
    baseline = None
    for name in ("dense4", "dense16", "paged8", "paged16"):
        report = json.loads((directory / f"{name}.json").read_text())
        slots = report["slots"]
        paged = name.startswith("paged")
        rows = report["rows"]
        if (report["cache"] + str(slots) != name or not report["graphs"]
                or not rows or len(rows) != report["rounds"]):
            raise ValueError("incomplete or mismatched configuration")
        if report["kv_bytes"] != (120 if paged else 30 * slots) * 2**20:
            raise ValueError("unexpected KV size")
        if baseline is None:
            baseline = rows[0]["ids"]
        tokens = 0
        elapsed = 0
        first = []
        peak = 0
        tails = []
        for row in rows:
            if len(row["ids"]) != 16 or row["ids"] != baseline:
                raise ValueError(f"output mismatch: {name}")
            for i, (ids, ts) in enumerate(zip(row["ids"], row["times"], strict=True)):
                if not (0 < len(ids) == len(ts) <= 24+i%4 and ts[-1] <= row["elapsed_ms"]
                        and all(a < b for a, b in zip([0]+ts, ts))):
                    raise ValueError("bad timing or length")
                tokens += len(ids)
                first.append(ts[0])
            elapsed += row["elapsed_ms"]
            peak = max(peak, row["peak_bytes"])
            if (not isfinite(elapsed) or max(x["active"] for x in row["samples"]) != slots
                    or row["samples"][-1]["active"] or not 0 < row["final_bytes"] <= row["peak_bytes"]):
                raise ValueError("invalid burst")
            for sample in row["samples"]:
                if paged:
                    used = sample["assigned_pages"]
                    tail = sample["tail_tokens"]
                    if not (0 <= used <= sample["committed_pages"] <= 640
                            and used + sample["free_pages"] == sample["total_pages"] == 640
                            and 0 <= tail == used*16 - sample["live_tokens"] <= 15*sample["active"]):
                        raise ValueError("invalid page accounting")
                    if not sample["active"] and sample["committed_pages"]:
                        raise ValueError("unreleased reservation")
                    tails.append(tail)
        print(f"{name}: {tokens} tokens | {1000*tokens/elapsed:.2f} tok/s | "
              f"median TTFT {percentile(first, .5):.1f} ms | peak {peak/2**20:.1f} MiB")
        if paged:
            print(f"  max assigned {max(x['assigned_pages'] for r in rows for x in r['samples'])}"
                  f" pages, max tail waste {max(tails)} token positions")
    print("All recorded IDs match across configurations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("results/pages"))
    verify(parser.parse_args().directory)
