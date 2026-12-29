"""Single-owner, FIFO continuous batching. No torch dependency."""
from dataclasses import dataclass, field
from time import perf_counter

from policy import Policy


@dataclass
class Request:
    key: str
    prompt: list
    limit: int
    output: list = field(default_factory=list)
    sent: str = ""
    turns: int = 0


class Scheduler:
    def __init__(self, pool, tokenizer, queue_limit=32, policy=None):
        self.pool = pool
        self.tok = tokenizer
        self.active = []
        self.pending = {}
        self.queue_limit = queue_limit
        self.decode_due = False
        self.policy = policy or Policy("adaptive" if hasattr(pool, "prefill") else "full")
        self.last_chunk = 0

    def __bool__(self):
        return bool(self.pending or self.active)

    def submit(self, key, prompt, limit=64):
        if not isinstance(key, str) or not key.strip() or len(key) > 64:
            raise ValueError("id must be a nonempty string up to 64 characters")
        if key in self.pending or any(r.key == key for r in self.active):
            raise ValueError("duplicate live id")
        if len(self.pending) >= self.queue_limit:
            raise ValueError("queue full")
        if type(limit) is not int or not 1 <= limit <= 512:
            raise ValueError("tokens must be an integer between 1 and 512")
        ids = self.encode_prompt(self.tok, prompt)
        if len(ids) + limit - 1 > self.pool.capacity:
            raise ValueError("prompt exceeds context capacity (2048 input tokens)")
        self.pending[key] = Request(key, ids, limit)

    @staticmethod
    def encode_prompt(tokenizer, prompt):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32768:
            raise ValueError("expected a nonempty prompt up to 32768 characters")
        try:
            # JSON can carry unpaired surrogates (e.g. "\ud800"). The Rust tokenizer raises TypeError on
            # them, which would otherwise escape command() and end the worker with every active stream.
            prompt.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("prompt must be valid Unicode text (unpaired surrogate)") from None
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                           add_generation_prompt=True)
        if len(ids) > 2048:
            raise ValueError("prompt exceeds context capacity (2048 input tokens)")
        return ids

    def _release(self, i):
        self.pool.release(i)
        self.active[i] = self.active[-1]
        self.active.pop()

    def cancel(self, key):
        if not isinstance(key, str):
            raise ValueError("expected a string id")
        if key in self.pending:
            if key == next(iter(self.pending)) and getattr(self.pool, "partial", 0):
                self.pool.abort_prefill()
            del self.pending[key]
        else:
            for i, req in enumerate(self.active):
                if req.key == key:
                    self._release(i)
                    break
            else:
                raise ValueError("unknown live id")
        return dict(id=key, finish="cancelled")

    def _emit(self, req, token):
        stop = token in (self.tok.eos_token_id, self.tok.pad_token_id)
        if not stop:
            req.output.append(token)
        reason = "stop" if stop else "length" if len(req.output) == req.limit else None
        # A BPE token can be only part of a UTF-8 character.
        text = self.tok.decode(req.output, skip_special_tokens=True,
                               clean_up_tokenization_spaces=False)
        if not reason:
            text = text.rstrip("\ufffd")
        delta = text[len(req.sent):]
        req.sent = text
        return dict(id=req.key, delta=delta, token=None if stop else token, finish=reason)

    def tick(self):
        """One GPU forward pass. Yield decode events before the next prefill."""
        self.last_chunk = 0
        if self.pending and len(self.active) < self.pool.batch and (not self.decode_due or not self.active):
            key = next(iter(self.pending))
            req = self.pending[key]
            if hasattr(self.pool, "can_admit"):
                limit = len(req.prompt) + req.limit - 1
                start = getattr(self.pool, "partial", 0)
                if not start and not self.pool.can_admit(limit):
                    return self._decode()
                if hasattr(self.pool, "prefill"):
                    size = self.policy.choose(len(req.prompt) - start, bool(self.active),
                                              req.turns, len(req.prompt))
                    end = start + size
                    self.last_chunk = size
                    begin = perf_counter()
                    token = self.pool.prefill(req.prompt[start:end], limit, end == len(req.prompt))
                    self.policy.observe_prefill(size, (perf_counter() - begin) * 1000)
                    if token is None:
                        req.turns += 1
                        self.decode_due = True
                        return []
                else:
                    token = self.pool.admit(req.prompt, limit)
            else:
                token = self.pool.admit(req.prompt)
            del self.pending[key]
            self.active.append(req)
            event = self._emit(req, token)
            if event["finish"]:
                self._release(len(self.active) - 1)
            self.decode_due = bool(self.active)
            return [event]
        return self._decode()

    def _decode(self):
        self.decode_due = False
        if not self.active:
            return []
        begin = perf_counter()
        tokens = self.pool.decode([r.output[-1] for r in self.active])
        events = [self._emit(r, t) for r, t in zip(self.active, tokens, strict=True)]
        for i in reversed(range(len(events))):
            if events[i]["finish"]:
                self._release(i)
        self.policy.observe_decode((perf_counter() - begin) * 1000)
        return events
