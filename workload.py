"""Turn a local FluxServe burst into counts for the browser planner."""
import argparse
from pathlib import Path
import json
from types import SimpleNamespace

from scheduler import Scheduler


def counts(lines, tokenizer):
    scheduler = Scheduler(SimpleNamespace(capacity=2560), tokenizer)
    rows = ["input_tokens,max_new_tokens"]
    for i, line in enumerate(lines, 1):
        if i > 16:
            raise ValueError("choose at most 16 requests")
        try:
            req = json.loads(line)
            if not isinstance(req, dict) or req.keys() - {"id", "prompt", "tokens"}:
                raise ValueError("expected a generation request")
            scheduler.submit(req.get("id"), req.get("prompt"), req.get("tokens", 64))
            item = scheduler.pending[req["id"]]
            rows.append(f"{len(item.prompt)},{item.limit}")
        except ValueError as exc:
            raise ValueError(f"line {i}: {exc}") from None
    if len(rows) == 1:
        raise ValueError("provide at least one request")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(Path(__file__).parent / "models/qwen",
                                                  local_files_only=True)
        with args.requests.open(encoding="utf-8-sig") as source:
            result = counts(source, tokenizer)
        with args.output.open("x", encoding="ascii", newline="") as out:
            out.write(result)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
