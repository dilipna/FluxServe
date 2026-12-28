"""Compare the independent runtime with Transformers on the same prompts."""
import argparse
import gc
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import SHAPES, make_inputs
from runtime import Engine, Session


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/qwen"))
    path = parser.parse_args().model
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ref = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="sdpa", use_safetensors=True).eval().cuda()
    prompts = [torch.tensor(make_inputs(tok, b, p), device="cuda") for b, p in SHAPES]
    for text in ["What is 2 + 2?", "Write a Python function that adds two numbers.",
                 "Explain gravity in one sentence.", "Bonjour, comment ça va ?"]:
        prompts.append(tok.apply_chat_template([{"role": "user", "content": text}],
                       add_generation_prompt=True, return_tensors="pt").cuda())
    targets = []
    for prompt in prompts:
        steps = []
        ids, cache = prompt, None
        for _ in range(8):
            output = ref(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            logits = output.logits[:, -1]
            steps.append(logits.cpu())
            ids = logits.argmax(-1, keepdim=True)
        targets.append(steps)
    del output, ref, cache, logits
    gc.collect()
    torch.cuda.empty_cache()
    engine = Engine(path)
    for prompt, steps in zip(prompts, targets):
        b, p = prompt.shape
        session = Session(engine, b, p + len(steps) - 1)
        ids = prompt
        error = 0
        for expected in steps:
            actual = session.step(ids).cpu()
            error = max(error, (actual - expected).abs().max().item())
            torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.005)
            ids = actual.argmax(-1, keepdim=True).cuda()
            torch.testing.assert_close(ids.cpu(), expected.argmax(-1, keepdim=True))
        try:
            session.step(ids)
        except ValueError as exc:
            if "capacity" not in str(exc):
                raise
        else:
            raise AssertionError("overflow accepted")
        session.reset()
        split = p // 2
        session.step(prompt[:, :split])
        chunked = session.step(prompt[:, split:]).cpu()
        torch.testing.assert_close(chunked, steps[0], atol=0.125, rtol=0.005)
        torch.testing.assert_close(chunked.argmax(-1), steps[0].argmax(-1))
        print(f"{b}x{p} passed, max logit error {error:.5f}, "
              f"split prefill {(chunked - steps[0]).abs().max().item():.5f}", flush=True)


if __name__ == "__main__":
    main()
