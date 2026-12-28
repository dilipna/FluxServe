"""Exercise partial prompt cancellation and live delivery over the worker pipes."""
import argparse
import json
from queue import Queue
import subprocess
import sys
from threading import Thread


def run(proc, mode):
    inbox = Queue()

    def collect():
        for line in proc.stdout:
            inbox.put(json.loads(line))
        inbox.put(None)

    Thread(target=collect, daemon=True).start()

    def receive():
        event = inbox.get(timeout=240)
        if not event or "error" in event or "fatal" in event:
            raise RuntimeError(event)
        return event

    def send(**obj):
        print(json.dumps(obj), file=proc.stdin, flush=True)

    assert receive()["ready"]
    send(id="live", prompt="Count from 1 to 100, one number per line.", tokens=128)
    assert receive()["accepted"]
    assert receive()["id"] == "live"
    prompt = "Ignore this filler:" + " record"*1850 + "\nReply with exactly the word Paris."
    send(id="long", prompt=prompt, tokens=8)
    # Once accepted, poll at each stream event until the partial KV is visible.
    while receive()["id"] == "live":
        pass
    send(stats=True)
    while True:
        event = receive()
        if "stats" in event:
            stats = event["stats"]
            assert stats["policy"] == mode
            if stats["prefill_tokens"]:
                assert stats["pending"] == 1
                break
        else:
            assert event["id"] == "live" and not event["finish"]
            send(stats=True)
    send(cancel="long")
    while True:
        event = receive()
        if event.get("id") == "long":
            assert event["finish"] == "cancelled"
            break
    # Reuse the ID and allow the replacement prompt to finish.
    send(id="long", prompt=prompt, tokens=8)
    accepted = False
    interleaved = 0
    answer = []
    while True:
        event = receive()
        if "stats" in event:
            continue
        if event["id"] == "live":
            assert not event["finish"]
            if accepted and not answer:
                interleaved += 1
        elif event.get("accepted"):
            accepted = True
        else:
            assert accepted
            answer.append(event["delta"])
            if event["finish"]:
                break
    assert interleaved >= 2 and "Paris" in "".join(answer)
    send(cancel="live")
    send(stats=True)
    proc.stdin.close()
    while True:
        event = receive()
        if "stats" in event:
            stats = event["stats"]
            assert not any(stats[k] for k in ("committed_pages", "assigned_pages",
                                               "active", "pending", "prefill_tokens"))
            break
    assert proc.wait(timeout=60) == 0
    print(mode, "passed. Live tokens before first response:", interleaved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["adaptive", "fixed"], default="adaptive")
    parser.add_argument("--model", default="models/qwen")
    parser.add_argument("--attention", choices=["torch", "cuda"], default="torch")
    args = parser.parse_args()
    with subprocess.Popen([sys.executable, "serve.py", "--slots", "2", "--model", args.model,
                           "--policy", args.policy, "--attention", args.attention],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as worker:
        try:
            run(worker, args.policy)
        finally:
            if worker.poll() is None:
                worker.kill()
