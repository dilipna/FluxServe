"""Black-box Windows user checks through stdin and stdout, with local GPU."""
import argparse
import json
import queue
import subprocess
import sys
import threading
from pathlib import Path


def exercise(proc):
    lines = queue.Queue()

    def reader():
        for raw in proc.stdout:
            lines.put(raw)
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()

    def receive():
        line = lines.get(timeout=240)
        if line is None:
            raise RuntimeError("unexpected EOF")
        event = json.loads(line.decode("utf-8"))
        if "fatal" in event:
            raise RuntimeError(event["fatal"])
        return event

    def send(payload):
        raw = payload if isinstance(payload, bytes) else json.dumps(
            payload, ensure_ascii=False).encode("utf-8")
        proc.stdin.write(raw + b"\n")
        proc.stdin.flush()

    def idle():
        send({"stats": True})
        stats = receive()["stats"]
        for key in ("active", "pending", "assigned_pages", "committed_pages", "prefill_tokens"):
            if stats.get(key, 0):
                raise RuntimeError(f"leak in {key}")
        if stats.get("free_pages") != stats.get("total_pages"):
            raise RuntimeError("pages missing")

    ready = receive()
    print("Ready", ready, flush=True)
    assert ready["ready"]
    idle()
    for invalid in [b'{"id":"\\ud800","prompt":"hello"}', b'{"cancel":"\\udfff"}',
                    b"{", b"[]", b"\xff", b"a"*262145, b'{"id":"x","prompt":"\\ud800"}',
                    {"id": "x", "prompt": " "}, {"id": "x", "prompt": "hello", "tokens": 513},
                    {"id": "x", "prompt": " hello"*3000}, {"cancel": "missing"}]:
        send(invalid)
        assert "error" in receive()
    idle()
    # Cancel before admission, and ensure failed duplicates don't replace the first request.
    proc.stdin.write(b'{"id":"dup","prompt":"count to 20","tokens":64}\n'
                     b'{"id":"dup","prompt":"replace"}\n{"cancel":"dup"}\n')
    proc.stdin.flush()
    assert receive()["accepted"]
    errors = 0
    while True:
        event = receive()
        if "error" in event:
            assert "duplicate" in event["error"]
            errors += 1
        if event.get("finish"):
            assert event["finish"] == "cancelled"
            break
    assert errors == 1
    idle()
    expected = {}
    prompts = ["What is the capital of France?", "What is 2 + 2?",
               "你好，用中文回答。", "Écris un mot en français.",
               "Translate cat to Japanese.", "Name one color."]
    for cycle in range(10):
        ids = {f"{i}-测试🚀": prompts[i%len(prompts)] for i in range(12)}
        for key, prompt in ids.items():
            send({"id": key, "prompt": prompt, "tokens": 10})
        accepted, done = set(), set()
        outputs = {key: [] for key in ids}
        while len(done) != len(ids):
            event = receive()
            key = event["id"]
            assert key in ids and key not in done and "error" not in event, event
            if "accepted" in event:
                assert key not in accepted
                accepted.add(key)
                continue
            assert key in accepted
            outputs[key].append(event["delta"])
            if event["finish"]:
                assert event["finish"] in ("length", "stop")
                done.add(key)
        idle()
        answers = {key: "".join(values) for key, values in outputs.items()}
        assert "Paris" in answers["0-测试🚀"]
        if not expected:
            expected = answers
        print(f"Cycle {cycle+1}: {len(done)} finished, all pages free, "
              f"{sum(answers[k] != expected[k] for k in answers)} text changes vs first batch",
              flush=True)
    send({"id": "last", "prompt": "Say hello", "tokens": 3})
    proc.stdin.close()
    assert receive()["accepted"]
    while not receive()["finish"]:
        pass
    assert lines.get(timeout=120) is None
    assert proc.wait(timeout=60) == 0
    print("PASS: 120 completions plus EOF drain, duplicate rejection and cancellation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attention", choices=["torch", "cuda"], default="torch")
    parser.add_argument("--model", type=Path, default=Path("models/qwen"))
    args = parser.parse_args()
    with subprocess.Popen([sys.executable, "serve.py", "--attention", args.attention,
                           "--model", str(args.model)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as worker:
        try:
            exercise(worker)
        finally:
            if worker.poll() is None:
                worker.kill()
