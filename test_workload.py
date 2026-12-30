import json
import unittest
from workload import counts


class Tokenizer:
    def apply_chat_template(self, messages, add_generation_prompt):
        return [1] * (len(messages[0]['content']) + int(add_generation_prompt))


class WorkloadTests(unittest.TestCase):
    def test_counts_only(self):
        lines = [json.dumps(dict(id="private", prompt="hello")),
                 json.dumps(dict(id="second", prompt="example", tokens=12))]
        self.assertEqual(counts(lines, Tokenizer()),
                         "input_tokens,max_new_tokens\n6,64\n8,12\n")

    def test_reject_invalid_bursts(self):
        row = '{"id":"1","prompt":"test"}'
        for lines in ([], ["{}"], [row, row], ['{"stats":true}'], ["bad"],
                      ['{"id":"a","prompt":"test","tokens":true}'],
                      [json.dumps(dict(id=str(i), prompt="x")) for i in range(17)]):
            with self.assertRaises(ValueError):
                counts(lines, Tokenizer())
