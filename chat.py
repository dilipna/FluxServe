"""One offline turn with the FluxServe engine."""
import argparse
from pathlib import Path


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
    from baseline import FILES
    for name in FILES:
        if not (args.model / name).is_file():
            parser.error(f"missing {name}. Run python fetch_model.py or check --model")
    import torch
    from transformers import AutoTokenizer
    from runtime import Engine, Session

    if not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check the GPU driver and PyTorch installation")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = tok.apply_chat_template([{"role": "user", "content": args.prompt}],
                                  add_generation_prompt=True, return_tensors="pt")
    if ids.size(1) > 2048:
        parser.error("demo supports up to 2048 input tokens including the chat template")
    model = Engine(args.model)
    session = Session(model, 1, ids.size(1) + args.tokens - 1)
    ids = ids.cuda()
    generated = []
    for _ in range(args.tokens):
        ids = session.step(ids).argmax(-1, keepdim=True)
        token = ids.item()
        if token in (tok.eos_token_id, tok.pad_token_id):
            break
        generated.append(token)
    print(tok.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        raise SystemExit("Out of memory. Check free GPU and system memory "
                         "or try a shorter prompt.") from None
