"""Audit saved CUDA traces and CLI choices without GPU dependencies."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

from verify_cuda import attention, decode


class TestCudaReports(unittest.TestCase):
    def data(self, name):
        return json.loads(Path(f"results/cuda_{name}.json").read_text())

    def test_attention_metadata(self):
        d = self.data("attention")
        with redirect_stdout(io.StringIO()):
            attention(d)
            d["timings"][0]["cuda_us"][1] = 0
            with self.assertRaisesRegex(ValueError, "timing"):
                attention(d)

    def test_decode_trace(self):
        with redirect_stdout(io.StringIO()):
            for name, cutoff in (("decode", 128), ("replay", 2560)):
                d = self.data(name)
                self.assertEqual(decode(d, cutoff), sum(
                    c["outside"] for case in d["cases"] for c in case["checks"]))
                d["cases"][-1]["rows"][1]["ids"][0][0] += 1
                with self.assertRaisesRegex(ValueError, "tokens differ"):
                    decode(d, cutoff)

    def test_strict_mode_reports_tolerance_misses(self):
        result = subprocess.run([sys.executable, "verify_cuda.py", "--strict"],
                                text=True, capture_output=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Strict logit parity failed", result.stderr)

    def test_dense_rejects_direct(self):
        result = subprocess.run([sys.executable, "serve.py", "--attention", "cuda",
                                 "--cache", "dense"], text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires paged", result.stderr)

    def test_decode_provenance(self):
        out = io.StringIO()
        with redirect_stdout(out):
            decode(self.data("decode"), 128)
        self.assertIn("Provenance not recorded", out.getvalue())
        d = self.data("replay")
        d["source"] = "0" * 64
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "kernel source"):
            decode(d, 2560)

    def test_replay_requires_graph_limit(self):
        d = self.data("replay")
        del d["cuda_graph"]
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "replay limits"):
            decode(d, 2560)
