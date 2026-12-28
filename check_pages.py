"""Page isolation, real CUDA graph boundary and backpressure regression checks."""
import argparse
from pathlib import Path
from serve import load_scheduler


def main():
    # 24 pages allow a deliberate exhaustion test on a small workload.
    parser = argparse.ArgumentParser()
    parser.add_argument("--attention", choices=["torch", "cuda"], default="torch")
    backend = parser.parse_args().attention
    s = load_scheduler(Path("models/qwen"), 4, graphs=True, paged=True, page_count=24,
                       attention=backend)
    import torch
    from runtime import Session
    pool = s.pool
    ptr = pool.kv.data_ptr()

    def verify(row, ref):
        blocks = pool.table.rows[row]
        assert len(blocks) == pool.table.pages(ref.length)
        assert pool.lengths[row] == ref.length
        assert pool.mapping[row, :len(blocks)].tolist() == blocks
        positions = [p*16 + j for p in blocks for j in range(16)][:ref.length]
        actual = pool.kv[:, :, positions].transpose(2, 3)
        torch.testing.assert_close(actual, ref.kv[:, :, 0, :, :ref.length],
                                   atol=0.125, rtol=0.005)

    for cycle in range(3):
        refs = []

        def admit(n, limit):
            ids = list(range(100+cycle, 100+cycle+n))
            ref = Session(pool.engine, 1, limit)
            logits = ref.step(torch.tensor([ids], device="cuda"))[0]
            assert pool.admit(ids, limit) == logits.argmax().item()
            verify(len(refs), ref)
            refs.append(ref)

        admit(31, 48)
        admit(125, 144)
        admit(62, 80)
        admit(14, 32)
        # Remove two nonadjacent requests, including the new last row.
        before = list(pool.table.rows[3])
        pool.release(0)
        refs[0] = refs.pop()
        assert pool.table.rows[0] == before
        pool.release(2)
        refs.pop()
        admit(96, 112)
        assert len(set(b-a for a, b in zip(pool.table.rows[2], pool.table.rows[2][1:]))) > 1
        admit(67, 96)
        assert pool.table.reserved == 24 and not pool.can_admit(1)
        for step in range(12):
            ids = [200 + i + step for i in range(4)]
            tokens = pool.decode(ids)
            for row, ref in enumerate(refs):
                logits = ref.step(torch.tensor([[ids[row]]], device="cuda"))[0]
                assert (logits.max() - logits[tokens[row]]).item() <= .125
                if step in (0, 2, 3, 11):
                    verify(row, ref)
        while pool.lengths:
            pool.release(0)
        assert set(pool.table.free) == set(range(24))
        assert pool.kv.data_ptr() == ptr
        print("Fragmented reuse and 128-token boundary passed", cycle+1, flush=True)

    for key in "abc":
        s.submit(key, "Write a long story about a fox.", 256)
    s.tick()
    s.tick()
    s.tick()
    assert list(s.pending) == ["b", "c"]
    s.cancel("a")
    assert s.tick()[0]["id"] == "b"
    s.cancel("b")
    s.cancel("c")
    assert not s and len(pool.table.free) == 24 and pool.table.reserved == 0
    print("Pressure, cancellation and complete reclamation passed")

    # Reproduce worst-case reservations at the default 120 MiB budget.
    from paged import PagedPool
    full = PagedPool(pool.engine, slots=16, attention=backend)
    assert full.kv.nbytes == 120 * 2**20
    for i in range(4):
        full.admit(list(range(100+i, 2148+i)), 2559)
    assert not full.can_admit(1)
    assert full.table.reserved == 640 and len(full.table.free) == 128
    assert len(full.decode([31, 32, 33, 34])) == 4
    full.release(1)
    assert full.can_admit(2559)
    full.admit(list(range(110, 2158)), 2559)
    assert len(full.decode([41, 42, 43, 44])) == 4
    while full.lengths:
        full.release(0)
    assert len(set(full.table.free)) == 640
    print("Four 2048-token prefills, long decode, replacement and release passed")


if __name__ == "__main__":
    main()
