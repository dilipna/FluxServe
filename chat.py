"""One offline turn with the FluxServe engine."""
import argparse
from pathlib import Path
import sys


def utf8_output(stream=sys.stdout):
    """Model text can include any character. Windows pipes and files default to the ANSI code page."""
    if not stream.isatty() and hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", type=Path, default=Path("models/qwen"))
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("provide a nonempty prompt")
    if not 1 <= args.tokens <= 512:
        parser.error("generate between 1 and 512 tokens")
    from serve import load_scheduler
    try:
        scheduler = load_scheduler(args.model, 1, chat_prompt=args.prompt)
        scheduler.submit('chat', args.prompt, args.tokens)
    except ValueError as exc:
        parser.error(str(exc))
    utf8_output()
    while scheduler:
        for event in scheduler.tick():
            print(event['delta'], end='', flush=True)
    print()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        raise SystemExit("Out of memory. Check free GPU and system memory "
                         "or try a shorter prompt.") from None
