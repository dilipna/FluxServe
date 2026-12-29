import json
from pathlib import Path
import unittest

from baseline import FILES, MODEL, REVISION, SHAPES, WEIGHTS, make_inputs, schedule
from metrics import percentile, summarize
from verify import reconstruct

INPUTS = json.loads(Path('results/seed42/environment.json').read_text())['input_ids_sha256']


class Fixture:
    def encode(self, text, add_special_tokens):
        return [int(text.split()[1]), 2, 3]


class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.meta = dict(model=MODEL, revision=REVISION, weights_sha256=WEIGHTS,
                         verified_shapes=SHAPES, seed=42, rounds=2, warmups=1, tokens=3,
                         config_sha256=FILES["config.json"], dtype="float16", attention="sdpa",
                         input_ids_sha256=dict(INPUTS))
        self.rows = [
            dict(round=i, batch=b, prompt=p, step_ms=[10, 2, 3],
                 peak_bytes=2**20, reserved_bytes=2**21, ids=[[1, 2, 3] for _ in range(b)])
            for i, b, p in schedule(2, 42, SHAPES)]

    def test_shapes(self):
        for b, p in SHAPES:
            ids = make_inputs(Fixture(), b, p)
            self.assertEqual(len({tuple(seq) for seq in ids}), b)
            self.assertTrue(all(len(seq) == p for seq in ids))

    def test_rounds(self):
        for i in range(2):
            self.assertCountEqual([(r["batch"], r["prompt"]) for r in self.rows
                                   if r["round"] == i], SHAPES)

    def test_accounting(self):
        result = reconstruct(self.meta, self.rows)["4x512"]
        self.assertEqual(result["output_tokens"], 24)
        self.assertEqual(result["output_tok_s"], 800)
        self.assertEqual(result["decode_tok_s"], 1600)
        self.assertEqual(result["peak_allocated_mib"], 1)
        self.assertEqual(result["ttft_p50_ms"], 10)
        self.assertEqual(result["itl_p95_ms"], 3)

    def test_weighted_rates(self):
        row = dict(self.rows[0], batch=1)
        slower = dict(row, step_ms=[30, 5, 10])
        self.assertEqual(summarize([row, slower])["output_tok_s"], 100)

    def test_quantile(self):
        self.assertEqual(percentile(list(range(1, 21)), .95), 19)
        with self.assertRaises(ValueError):
            percentile([], .5)

    def test_reject_missing(self):
        with self.assertRaises(ValueError):
            reconstruct(self.meta, self.rows[1:])

    def test_reject_duplicate(self):
        self.rows[1] = self.rows[0]
        with self.assertRaises(ValueError):
            reconstruct(self.meta, self.rows)

    def test_reject_drift(self):
        self.rows[-1]["ids"][0][0] = 4
        with self.assertRaises(ValueError):
            reconstruct(self.meta, self.rows)

    def test_reject_invalid_timings(self):
        for invalid in [0, -1, float("nan"), float("inf")]:
            self.rows[0]["step_ms"][1] = invalid
            with self.assertRaises(ValueError):
                reconstruct(self.meta, self.rows)

    def test_reject_mixed_shapes(self):
        with self.assertRaises(ValueError):
            summarize(self.rows[:2])


    def test_reject_changed_configuration(self):
        # Audit mutations that verify.py used to accept silently.
        for key, value in (("config_sha256", "0" * 64), ("dtype", "float32"), ("attention", "eager")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "configuration"):
                reconstruct(dict(self.meta, **{key: value}), self.rows)
        broken = dict(self.meta, input_ids_sha256={"1x128": "0" * 64})
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            reconstruct(broken, self.rows)
        changed = dict(self.meta, input_ids_sha256=dict(INPUTS, **{"1x512": "0" * 64}))
        with self.assertRaisesRegex(ValueError, "unexpected input fingerprints"):
            reconstruct(changed, self.rows)


if __name__ == "__main__":
    unittest.main()
