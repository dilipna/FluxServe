"""Exercise user-facing commands in separate processes without a GPU."""
import json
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
