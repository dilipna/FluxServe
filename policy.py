"""A soft inter-token latency budget for prefill between decode steps."""
from math import isfinite


class Policy:
    def __init__(self, mode="adaptive", chunk=256, target_ms=80):
        if mode not in ("full", "fixed", "adaptive"):
            raise ValueError("unknown scheduling policy")
        if not 1 <= chunk <= 2048 or not isfinite(target_ms) or target_ms <= 0:
            raise ValueError("invalid chunk size or latency budget")
        self.mode = mode
        self.chunk = chunk
        self.target_ms = target_ms
        self.decode_ms = 12.0
        self.ms_per_token = 0.22

    def choose(self, remaining, streaming, turns=0, total=None):
        if not streaming or self.mode == "full":
            return remaining
        if self.mode == "fixed":
            return min(remaining, self.chunk)
        # Bound progress even when host overhead alone exhausts the budget.
        # Spread any outstanding work over at most ceil(total / 192) turns.
        total = remaining if total is None else total
        left = max(1, (total + 191) // 192 - turns)
        quantum = 64
        floor = ((remaining + left * quantum - 1) // (left * quantum)) * quantum
        budget = self.target_ms - self.decode_ms
        estimate = min(512., max(0., budget / self.ms_per_token))
        size = round(estimate / quantum) * quantum
        return min(remaining, max(floor, size))

    def observe_decode(self, ms):
        self.decode_ms = .7 * self.decode_ms + .3 * ms

    def observe_prefill(self, tokens, ms):
        # Short prompts are dominated by launch overhead.
        if tokens >= 64 and ms > 0:
            self.ms_per_token = .5 * self.ms_per_token + .5 * ms / tokens
