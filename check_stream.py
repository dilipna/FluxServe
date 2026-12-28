"""Black-box streaming test. Starts a real worker and drives it through pipes."""
import json
from queue import Queue, Empty
import subprocess
import sys
from threading import Thread


def check(proc):
    lines = Queue()

    def reader():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    Thread(target=reader, daemon=True).start()

    def receive():
        try:
            line = lines.get(timeout=180)
        except Empty:
            raise TimeoutError("worker stopped responding") from None
        if not line:
            raise RuntimeError("worker stopped early")
        event = json.loads(line)
        if "fatal" in event:
            raise RuntimeError(event)
        return event

    def submit(**obj):
        print(json.dumps(obj), file=proc.stdin, flush=True)

    assert receive()["ready"]
    submit(id="bad", prompt="")
    assert "error" in receive()
    submit(id="a", prompt="List all the numbers from one to one hundred.", tokens=128)
    assert receive()["accepted"]
    assert receive()["delta"]
    prompt = "What is the capital of France?"
    submit(id="b", prompt=prompt, tokens=16)
    result = []
    cancelled = False
    interleaved = False
    while True:
        event = receive()
        assert "error" not in event, event
        if event["id"] == "a":
            assert not cancelled
            if event.get("finish") == "cancelled":
                cancelled = True
            else:
                assert not event.get("finish")
                if result:
                    interleaved = True
            continue
        if "delta" in event:
            result.append(event)
            if len(result) == 2:
                submit(cancel="a")
            if event["finish"]:
                break
    assert cancelled and interleaved
    submit(id="b", prompt=prompt, tokens=16)
    proc.stdin.close()
    assert receive()["accepted"]
    replay = [receive() for _ in result]
    assert replay == result, (result, replay)
    assert proc.wait(timeout=90) == 0
    assert lines.get(timeout=10) is None
    print("Overlapping streams, cancellation, slot reuse and EOF drain passed.")
    print("Replayed answer:", "".join(e["delta"] for e in result))


if __name__ == "__main__":
    with subprocess.Popen([sys.executable, "serve.py", "--slots", "2", *sys.argv[1:]],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as worker:
        try:
            check(worker)
        finally:
            if worker.poll() is None:
                worker.kill()
