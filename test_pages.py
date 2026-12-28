import random
import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from pages import PageTable
from scheduler import Scheduler
from test_scheduler import Pool, Tokenizer
from verify_pages import verify


class TestPageResults(unittest.TestCase):
    def test_saved_bursts_and_corruption(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            folder = Path(tmp)
            for path in Path("results/pages").glob("*.json"):
                (folder / path.name).write_bytes(path.read_bytes())
            verify(folder)
            path = folder / "paged16.json"
            report = json.loads(path.read_text())
            row = report["rows"][0]
            row["samples"][0]["free_pages"] += 1
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "page accounting"):
                verify(folder)
            row["samples"][0]["free_pages"] -= 1
            row["ids"][0][0] += 1
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "output mismatch"):
                verify(folder)


class SmallPool(Pool):
    def __init__(self):
        super().__init__()
        self.table = PageTable(4, 4)

    def can_admit(self, limit):
        return self.table.fits(limit)

    def admit(self, tokens, limit):
        self.table.admit(len(tokens), limit)
        return super().admit(tokens)

    def release(self, row):
        self.table.release(row)
        super().release(row)


class TestPages(unittest.TestCase):
    def test_boundaries(self):
        t = PageTable(3)
        t.admit(16, 33)
        self.assertEqual(t.stats([16])["tail_tokens"], 0)
        self.assertEqual(t.reserved, 3)
        self.assertFalse(t.fits(1))
        t.grow(0, 17)
        self.assertEqual(t.stats([17])["tail_tokens"], 15)
        t.grow(0, 33)
        self.assertEqual(t.free, [])
        with self.assertRaises(ValueError):
            t.grow(0, 34)
        t.release(0)
        self.assertEqual(len(t.free), 3)
        with self.assertRaises(IndexError):
            t.release(0)

    def test_noncontiguous_reuse(self):
        t = PageTable(8)
        for _ in range(8):
            t.admit(16, 16)
        for row in [6, 4, 2, 0]:
            t.release(row)
        t.admit(64, 64)
        self.assertEqual(set(t.rows[-1]), {0, 2, 4, 6})
        self.assertEqual(t.free, [])

    def test_failed_admission_atomic(self):
        t = PageTable(2)
        for n, limit in [(0, 1), (10, 9), (1, 33)]:
            with self.assertRaises(ValueError):
                t.admit(n, limit)
        self.assertEqual((t.rows, t.reserved, t.free), ([], 0, [1, 0]))

    def test_pressure_and_cancellation(self):
        s = Scheduler(SmallPool(), Tokenizer())
        for key in "123":
            s.submit(key, key, 10)
        s.tick()
        s.tick()
        self.assertEqual(s.tick()[0]["id"], "1")
        self.assertEqual(list(s.pending), ["2", "3"])
        s.cancel("1")
        self.assertEqual(s.tick()[0]["id"], "2")
        while s:
            s.tick()
        self.assertEqual(s.pool.table.reserved, 0)

    def test_churn(self):
        rng = random.Random(15)
        t = PageTable(64)
        lengths = []
        for _ in range(10000):
            limit = rng.randint(1, 256)
            if not lengths or (rng.random() < .5 and t.fits(limit)):
                n = rng.randint(1, limit)
                t.admit(n, limit)
                lengths.append(n)
            else:
                row = rng.randrange(len(lengths))
                if rng.random() < .5:
                    t.release(row)
                    lengths[row] = lengths[-1]
                    lengths.pop()
                else:
                    lengths[row] = rng.randint(lengths[row], t.limits[row])
                    t.grow(row, lengths[row])
            owned = [p for row in t.rows for p in row]
            self.assertEqual(sorted(owned + t.free), list(range(t.count)))
            self.assertEqual(t.reserved, sum(map(t.pages, t.limits)))
            self.assertLessEqual(len(owned), t.reserved)
            self.assertLessEqual(t.reserved, t.count)
            self.assertEqual(list(map(len, t.rows)), list(map(t.pages, lengths)))
            self.assertLessEqual(t.stats(lengths)["tail_tokens"], len(lengths) * 15)
