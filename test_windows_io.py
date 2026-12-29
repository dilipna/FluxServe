"""Windows pipe and malformed JSON regression checks, no GPU needed."""
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import Mock

from serve import command


class TestWindowsIO(unittest.TestCase):
    def test_redirected_chat_is_utf8(self):
        script = """
import chat, serve, sys
class Demo:
    def submit(self, *args):
        self.active = True
    def __bool__(self):
        return self.active
    def tick(self):
        self.active = False
        return [{'delta': '\\u4f60'}, {'delta': '\\u597d\\U0001f680'}]
serve.load_scheduler = lambda *args, **kwargs: Demo()
sys.argv = ['chat.py', 'hello']
chat.main()
"""
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        proc = subprocess.run([sys.executable, "-c", script], env=env,
                              capture_output=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.decode("utf-8").strip(), "你好🚀")

    def test_invalid_id_and_cancel_never_reach_scheduler(self):
        scheduler = Mock()
        for obj in ({"id": "\ud800", "prompt": "hello"},
                    {"cancel": "\ud800"}):
            error = command(scheduler, json.dumps(obj).encode())
            self.assertIn("invalid Unicode", error["error"])
            self.assertIsNone(error["id"])
        self.assertFalse(scheduler.mock_calls)
        valid = {"id": "test🚀", "prompt": "こんにちは"}
        self.assertTrue(command(scheduler, json.dumps(valid).encode())["accepted"])
        scheduler.submit.assert_called_once_with("test🚀", "こんにちは", 64)

    def test_bad_bytes_are_recoverable(self):
        scheduler = Mock()
        for line in (b"\xff", b"{", b"null", b"[1]", b""):
            self.assertIn("error", command(scheduler, line))
        self.assertFalse(scheduler.mock_calls)
