"""Exercise user-facing commands in separate processes without a GPU."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class TestCLI(unittest.TestCase):
    def invoke(self, script, *args, success=False):
        result = subprocess.run([sys.executable, script, *args], text=True,
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result.stdout if success else result.stderr

    def test_help(self):
        for script in ["chat.py", "baseline.py", "verify.py", "compare.py"]:
            self.assertIn("usage", self.invoke(script, "--help", success=True))

    def test_invalid_prompt(self):
        self.assertIn("nonempty", self.invoke("chat.py", " "))
        self.assertIn("512", self.invoke("chat.py", "hello", "--tokens", "513"))

    def test_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("fetch_model", self.invoke("chat.py", "hello", "--model", folder))
            self.assertIn("fetch_model", self.invoke("baseline.py", "--model", folder,
                                                     "--out", str(Path(folder) / "test")))

    def test_protect_results(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("new output", self.invoke("baseline.py", "--model", folder,
                                                     "--out", folder))

    def test_bad_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "environment.json").write_text(json.dumps({}))
            self.assertIn("Invalid run", self.invoke("verify.py", folder))
            self.assertIn("Invalid run", self.invoke("compare.py", folder, folder))

    def test_chat_preflight_before_engine(self):
        from unittest.mock import Mock, patch
        import chat
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [1] * 2049
        engine = Mock(side_effect=AssertionError("weights loaded before validation"))
        modules = {"torch": Mock(), "runtime": Mock(Engine=engine),
                   "transformers": Mock(AutoTokenizer=Mock(from_pretrained=Mock(return_value=tokenizer)))}
        with (
            patch.dict(sys.modules, modules), patch.dict(os.environ),
            patch("pathlib.Path.is_file", return_value=True),
            patch.object(sys, "argv", ["chat.py", "long"]),
            patch.object(sys, "stderr", new_callable=io.StringIO) as err,
        ):
            with self.assertRaises(SystemExit) as exc:
                chat.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("2048", err.getvalue())
            engine.assert_not_called()

    def test_stream_inspect_counts_pairs(self):
        report = json.loads(Path("results/graphs.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "graphs.json"
            path.write_text(json.dumps(dict(report, pairs=4)))
            self.invoke("bench_stream.py", "--inspect", str(path), success=True)
            report["rows"] = report["rows"][:-2]
            path.write_text(json.dumps(dict(report, pairs=4)))
            self.assertIn("missing pairs", self.invoke("bench_stream.py", "--inspect", str(path)))

    def test_explicit_bounded_trace_requires_controller(self):
        lines = Path("results/bounded.jsonl").read_text().splitlines()
        meta = json.loads(lines[0])
        del meta["controller"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            path.write_text("\n".join([json.dumps(meta), *lines[1:]]))
            self.assertIn("controller", self.invoke("verify_schedule.py", str(path)))

    def test_missing_legacy_pair(self):
        report = json.loads(Path("results/graphs.json").read_text())
        report["rows"] = report["rows"][:-2]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            path.write_text(json.dumps(report))
            self.assertIn("pairs", self.invoke("bench_stream.py", "--inspect", str(path)))
