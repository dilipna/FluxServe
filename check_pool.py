"""Stress the real KV arena, including graph fallback and stale slot isolation."""
from pathlib import Path

from serve import load_scheduler


def main():
    scheduler = load_scheduler(Path("models/qwen"), 4, graphs=True)
    import torch
    from runtime import Session

    pool = scheduler.pool
    ptr = pool.kv.data_ptr()
    # Cross the 128-token capture boundary with unequal positions. Teacher-force
    # identical inputs through isolated sessions to keep errors attributable.
    for cycle in range(3):
        refs = []
        for j, n in enumerate([122, 45, 126, 73]):
            ids = list(range(100 + cycle + j, 100 + cycle + j + n))
            session = Session(pool.engine, 1, n + 10)
            x = torch.tensor([ids], device="cuda")
            assert pool.admit(ids) == session.step(x).argmax(-1).item()
            refs.append(session)
        for step in range(10):
            if step == 4:
                pool.release(1)
                refs[1] = refs.pop()
            ids = [200 + 10 * step + i for i in range(len(refs))]
            expected = [r.step(torch.tensor([[token]], device="cuda"))[0]
                        for r, token in zip(refs, ids)]
            # An argmax may differ under near-ties. Check the selected score too.
            actual = pool.decode(ids)
            for logits, chosen in zip(expected, actual):
                if (logits.max() - logits[chosen]).item() > 0.125:
                    raise RuntimeError(f"bad decode in cycle {cycle}, step {step}")
            for row, ref in enumerate(refs):
                assert pool.lengths[row] == ref.length
                torch.testing.assert_close(pool.kv[:, :, row, :, ref.length-1],
                                           ref.kv[:, :, 0, :, ref.length-1],
                                           atol=0.125, rtol=0.005)
        while pool.lengths:
            pool.release(0)
        assert pool.kv.data_ptr() == ptr
        print(f"Cycle {cycle + 1}: KV rows, fallback, compaction and reuse passed", flush=True)


if __name__ == "__main__":
    main()
