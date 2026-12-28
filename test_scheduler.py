import unittest
from scheduler import Scheduler
from serve import command


class Tokenizer:
    eos_token_id = 99
    pad_token_id = 100

    def apply_chat_template(self, messages, **kwargs):
        return [int(x) for x in messages[0]["content"]]

    def decode(self, tokens, **kwargs):
        return "".join(map(str, tokens))


class Pool:
    batch = 3
    capacity = 16

    def __init__(self):
        self.rows = []

    def admit(self, tokens):
        self.rows.append(tokens[0])
        return tokens[0]

    def decode(self, tokens):
        assert tokens == self.rows
        return tokens

    def release(self, i):
        self.rows[i] = self.rows[-1]
        self.rows.pop()


class TestScheduler(unittest.TestCase):
    def setUp(self):
        self.s = Scheduler(Pool(), Tokenizer(), 4)

    def test_join_cancel_and_compact(self):
        s = self.s
        for key in "1234":
            s.submit(key, key, 12)
        for _ in range(5):
            s.tick()
        self.assertEqual(s.pool.rows, [1, 2, 3])
        self.assertEqual(s.cancel("2")["finish"], "cancelled")
        self.assertEqual(s.pool.rows, [1, 3])
        self.assertEqual([e["id"] for e in s.tick()], ["1", "3"])
        self.assertEqual(s.tick()[0]["id"], "4")
        while s:
            for e in s.tick():
                self.assertEqual(e["id"], e["delta"])
        self.assertFalse(s.pool.rows)

    def test_queued_cancel_and_id_reuse(self):
        self.s.submit("q", "1", 1)
        self.s.cancel("q")
        self.s.submit("q", "2", 1)
        self.assertEqual(self.s.tick()[0]["finish"], "length")
        self.assertFalse(self.s)
        self.assertEqual(self.s.tick(), [])

    def test_simultaneous_completion(self):
        for key, n in zip("123", [4, 3, 2]):
            self.s.submit(key, key, n)
        for _ in range(6):
            events = self.s.tick()
        self.assertEqual([e["finish"] for e in events], ["length"] * 3)
        self.assertFalse(self.s.pool.rows)

    def test_end_token(self):
        self.s.tok.eos_token_id = 1
        self.s.submit("a", "1", 3)
        event = self.s.tick()[0]
        self.assertEqual((event["delta"], event["finish"]), ("", "stop"))
        self.assertFalse(self.s)

    def test_unicode(self):
        self.s.tok.decode = lambda ids, **kw: "é" if len(ids) == 2 else "\ufffd"
        self.s.submit("x", "2", 2)
        self.assertEqual(self.s.tick()[0]["delta"], "")
        self.assertEqual(self.s.tick()[0]["delta"], "é")

    def test_reject_invalid(self):
        for raw in ['{', '[]', '{"cancel":"none"}', '{"id":1}', '{"id":"a","prompt":"1","tokens":true}']:
            self.assertIn("error", command(self.s, raw))
        self.s.submit("a", "1", 2)
        with self.assertRaises(ValueError):
            self.s.submit("a", "1", 2)
        with self.assertRaises(ValueError):
            self.s.submit("b", "123", 15)
        for key in "bcd":
            self.s.submit(key, "1", 2)
        with self.assertRaisesRegex(ValueError, "queue full"):
            self.s.submit("e", "1", 2)
