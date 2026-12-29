import json
from pathlib import Path
import unittest
import subprocess
import sys

from policy import Policy
from scheduler import Scheduler
from test_scheduler import Pool, Tokenizer
from verify_schedule import validate


class ChunkPool(Pool):
    capacity = 4096
    partial = 0

    def can_admit(self, limit):
        return not self.partial

    def prefill(self, tokens, limit, final):
        self.partial += len(tokens)
        if final:
            self.partial = 0
            return self.admit(tokens)
        return None

    def abort_prefill(self):
        self.partial = 0


class TestPolicy(unittest.TestCase):
    def test_cli_rejects_incompatible_options(self):
        for flags in (("--cache", "dense", "--policy", "adaptive"),
                      ("--chunk", "32"), ("--target-ms", "nan"),
                      ("--policy", "fixed", "--chunk", "0")):
            proc = subprocess.run([sys.executable, "serve.py", *flags],
                                  capture_output=True, timeout=15)
            self.assertEqual(proc.returncode, 2)
            self.assertIn(b"error:", proc.stderr)

    def test_feedback(self):
        p = Policy()
        cold = p.choose(2048, True)
        p.observe_prefill(cold, 150)
        self.assertLess(p.choose(2048, True), cold)
        p.observe_decode(300)
        self.assertEqual(p.choose(2048, True), 192)
        for _ in range(12):
            p.observe_prefill(128, 10)
            p.observe_decode(10)
        self.assertEqual(p.choose(2048, True), 512)
        self.assertEqual(p.choose(2048, False), 2048)
        self.assertEqual(p.choose(12, True), 12)

    def test_progress_under_overload(self):
        p = Policy()
        p.observe_decode(500)
        for total in range(1, 2049):
            remaining = total
            turns = 0
            while remaining:
                size = p.choose(remaining, True, turns, total)
                self.assertTrue(0 < size <= min(512, remaining))
                remaining -= size
                turns += 1
            self.assertLessEqual(turns, (total+191)//192)

    def test_settings(self):
        self.assertEqual(Policy("fixed", 128).choose(1000, True), 128)
        self.assertEqual(Policy("full").choose(1000, True), 1000)
        for target in (float("nan"), float("inf"), -2, 0):
            with self.assertRaises(ValueError):
                Policy(target_ms=target)

    def scheduler(self):
        s = Scheduler(ChunkPool(), Tokenizer(), policy=Policy("fixed", 128))
        for key in "123":
            s.submit(key, key if key == "1" else key*512, 10)
        self.assertEqual(s.tick()[0]["id"], "1")
        self.assertEqual(s.tick()[0]["id"], "1")
        self.assertEqual(s.tick(), [])
        self.assertEqual(s.pool.partial, 128)
        return s

    def test_cancel_waiter_and_partial(self):
        s = self.scheduler()
        s.cancel("3")
        self.assertEqual(s.pool.partial, 128)
        s.cancel("2")
        self.assertEqual(s.pool.partial, 0)
        self.assertEqual(s.tick()[0]["id"], "1")

    def test_cancel_incumbent(self):
        s = self.scheduler()
        s.cancel("1")
        self.assertEqual(s.tick()[0]["id"], "2")
        self.assertEqual(s.last_chunk, 384)

    def test_fairness(self):
        s = self.scheduler()
        for i in (256, 384):
            self.assertEqual(s.tick()[0]["id"], "1")
            self.assertEqual(s.tick(), [])
            self.assertEqual(s.pool.partial, i)
        self.assertEqual(s.tick()[0]["id"], "1")
        self.assertEqual(s.tick()[0]["id"], "2")

    def test_result_integrity(self):
        for name in ("bounded", "bounded_logs", "schedule_logs"):
            meta, *rows = map(json.loads, Path(f"results/{name}.jsonl").read_text().splitlines())
            validate(meta, rows)
        meta, *rows = map(json.loads, Path("results/schedule.jsonl").read_text().splitlines())
        validate(meta, rows)
        with self.assertRaises(ValueError):
            validate(meta, rows[:-1])
        rows[3]["ids"][0][0] += 1
        with self.assertRaises(ValueError):
            validate(meta, rows)

    def test_reported_results_require_bounded_controller(self):
        meta, *rows = map(json.loads, Path("results/bounded.jsonl").read_text().splitlines())
        validate(meta, rows, require_bounded=True)
        # Removing the key used to switch off the turn-cap check silently.
        meta.pop("controller")
        with self.assertRaisesRegex(ValueError, "bounded"):
            validate(meta, rows, require_bounded=True)
