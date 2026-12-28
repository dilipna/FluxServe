"""Compare two completed baseline runs without importing PyTorch."""
import argparse
from pathlib import Path

from verify import read_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    a, left, first = read_run(args.first)
    b, right, second = read_run(args.second)
    for key in (a.keys() | b.keys()) - {"seed", "started"}:
        if a.get(key) != b.get(key):
            raise SystemExit(f"Cannot compare runs with different {key}")
    if first != second:
        raise SystemExit("Generated token IDs differ")
    print("All generated token IDs match. Rates include prefill.")
    print("batch x prompt | tok/s A | tok/s B | change | TTFT p50 A/B ms | ITL p50 A/B ms")
    for key, x in left.items():
        y = right[key]
        u, v = x["output_tok_s"], y["output_tok_s"]
        print(f"{key:>14} | {u:7.2f} | {v:7.2f} | {v/u-1:+6.1%} | "
              f"{x['ttft_p50_ms']:7.2f}/{y['ttft_p50_ms']:7.2f} | "
              f"{x['itl_p50_ms']:6.2f}/{y['itl_p50_ms']:6.2f}")


if __name__ == "__main__":
    main()
