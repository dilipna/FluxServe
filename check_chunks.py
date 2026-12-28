"""Numerical checks for offset masks and moving a partially filled KV row."""
from pathlib import Path

from serve import load_scheduler


def main():
    s = load_scheduler(Path("models/qwen"), 4, True, True)
    from runtime import Session
    import torch

    pool = s.pool
    for sizes in ([37, 1, 31, 98], [256, 192, 128, 64, 128], [512]*4):
        prompt = list(range(100, 100+sum(sizes)))
        ref = Session(pool.engine, 1, len(prompt) + 3)
        token = pool.admit([10, 20, 30], 32)
        active = pool.admit([40, 50, 60, 70], 32)
        start = 0
        for i, size in enumerate(sizes):
            ids = prompt[start:start+size]
            logits = ref.step(torch.tensor([ids], device="cuda"))
            start += size
            result = pool.prefill(ids, len(prompt)+3, start == len(prompt))
            if start != len(prompt):
                assert result is None and pool.partial == start
                if i == 0:
                    pool.release(0)
                    token = active
                token = pool.decode([token])[0]
        assert result == logits.argmax(-1).item()
        blocks = pool.table.rows[1]
        positions = [p*16+j for p in blocks for j in range(16)][:start]
        actual = pool.kv[:, :, positions].transpose(2, 3)
        torch.testing.assert_close(actual, ref.kv[:, :, 0, :, :start], atol=.125, rtol=.005)
        pool.release(0)
        for _ in range(3):
            expected = ref.step(torch.tensor([[result]], device="cuda"))
            result = pool.decode([result])[0]
            assert result == expected.argmax(-1).item()
        pool.release(0)
        assert not pool.table.reserved and not pool.partial
        print("Verified chunks", sizes, flush=True)


if __name__ == "__main__":
    main()
