"""Replay a recorded burst through the public JSONL interface."""
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread
from queue import Queue


def test(proc):
    q = Queue()

    def reader():
        for line in proc.stdout:
            q.put(line)
        q.put(None)

    Thread(target=reader, daemon=True).start()

    def receive():
        line = q.get(timeout=240)
        if not line:
            raise RuntimeError("unexpected exit")
        event = json.loads(line)
        if "fatal" in event or "error" in event:
            raise RuntimeError(event)
        return event

    def send(**cmd):
        print(json.dumps(cmd), file=proc.stdin, flush=True)

    ready = receive()
    assert ready["slots"] == 16 and ready["cache"] == "paged"
    ref = json.loads(Path("results/pages/dense16.json").read_text())["rows"][0]["ids"]
    for repeat in range(2):
        for i in range(16):
            send(id=str(i), prompt=f"Count from {i+1} to 100, one number per line.",
                 tokens=24+i%4)
        tokens = [[] for _ in ref]
        accepted, live, done = set(), set(), set()
        peak = 0
        while len(done) < 16:
            event = receive()
            i = int(event["id"])
            assert i not in done
            if event.get("accepted"):
                assert i not in accepted
                accepted.add(i)
                continue
            assert i in accepted
            live.add(i)
            peak = max(peak, len(live))
            if event["token"] is not None:
                tokens[i].append(event["token"])
            if event["finish"]:
                done.add(i)
                live.remove(i)
        assert peak == 16 and tokens == ref
        send(stats=True)
        stats = receive()["stats"]
        assert stats["free_pages"] == stats["total_pages"] == 160
        assert stats["kv_bytes"] == 30 * 2**20
        assert not any(stats[k] for k in ("active", "pending", "assigned_pages", "committed_pages"))
        print("Verified 16 overlapping streams with 30 MiB and full reclamation", repeat+1)
    proc.stdin.close()
    assert proc.wait(timeout=90) == 0
    assert q.get(timeout=10) is None


if __name__ == "__main__":
    with subprocess.Popen([sys.executable, "serve.py", "--slots", "16", "--kv-mib", "30", *sys.argv[1:]],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          encoding="utf-8") as worker:
        try:
            test(worker)
        finally:
            if worker.poll() is None:
                worker.kill()
