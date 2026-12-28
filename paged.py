"""Paged KV storage with PyTorch SDPA and optional direct CUDA decoding."""
import torch

from pages import PageTable
from runtime import BatchPool


class PagedPool(BatchPool):
    def __init__(self, engine, slots=8, page_count=640, capacity=2560, attention="torch"):
        self.engine = engine
        self.table = PageTable(page_count)
        self.batch = slots
        self.capacity = min(capacity, page_count * self.table.size)
        if not 1 <= slots <= page_count or not 1 <= self.capacity <= engine.limit:
            raise ValueError("invalid pool geometry")
        self.lengths = []
        self.partial = 0
        self.graphs = {}
        self.kv = engine.embedding.new_zeros(
            (engine.layers, 2, page_count * self.table.size, engine.kv_heads, engine.width))
        self.rows = torch.arange(slots, device=self.kv.device)
        self.columns = torch.arange(self.capacity, device=self.kv.device)
        self.blocks = self.columns // self.table.size
        self.within = self.columns % self.table.size
        # Fixed addresses let captured graphs follow a changing page table.
        # Distinct initial offsets keep warmup writes disjoint.
        self.mapping = self.rows[:, None].expand(-1, self.table.pages(self.capacity)).clone()
        if attention not in ("torch", "cuda"):
            raise ValueError("unknown attention backend")
        self.kernel = None
        if attention == "cuda":
            from cuda_decode import PagedAttention
            self.kernel = PagedAttention(self.kv.device)
            # No padded context gather. Only the score buffer needs an upper bound.
            self.capture_limit = self.capacity

    def can_admit(self, limit):
        return (not self.partial and len(self.lengths) < self.batch and limit <= self.capacity
                and self.table.fits(limit))

    def admit(self, tokens, limit=None):
        if self.partial:
            raise ValueError("prefill in progress")
        return self.prefill(tokens, self.capacity if limit is None else limit, True)

    def abort_prefill(self):
        if self.partial:
            self.table.release(len(self.lengths))
            self.partial = 0

    @torch.inference_mode()
    def prefill(self, tokens, limit, final):
        row, start = len(self.lengths), self.partial
        n = start + len(tokens)
        if not tokens or n > limit or (not final and n == limit):
            raise ValueError("invalid prefill chunk")
        if start:
            if self.table.limits[row] != limit:
                raise ValueError("changed KV reservation")
            self.table.grow(row, n)
        else:
            if not self.can_admit(limit):
                raise ValueError("no space for prompt")
            self.table.admit(n, limit)
        try:
            ids = torch.tensor([tokens], device=self.kv.device)
            blocks = self.table.rows[row]
            self.mapping[row, :len(blocks)] = self.rows.new_tensor(blocks)
            locations = self.mapping[row, self.blocks[:n]] * self.table.size + self.within[:n]
            mask = None
            if start:
                mask = self.columns[:n] <= self.columns[start:n, None]
            e = self.engine
            logits = self._forward(ids, self.kv, e.cos[start:n], e.sin[start:n],
                                   mask, start, n, pages=(locations[start:], locations if start else None),
                                   project_logits=final)
            if not final:
                # Measure completed work, not just asynchronous launch time.
                torch.cuda.current_stream(self.kv.device).synchronize()
                self.partial = n
                return None
            token = logits.argmax(-1).item()
        except Exception:
            self.table.release(row)
            self.partial = 0
            raise
        self.partial = 0
        self.lengths.append(n)
        return token

    @torch.inference_mode()
    def decode(self, tokens):
        self._reserve_step(tokens)
        return super().decode(tokens)

    def _reserve_step(self, tokens):
        if not tokens or len(tokens) != len(self.lengths) or any(
                n >= self.table.limits[i] for i, n in enumerate(self.lengths)):
            raise ValueError("invalid decode batch or KV reservation exceeded")
        for row, n in enumerate(self.lengths):
            if n % self.table.size == 0:
                self.table.grow(row, n + 1)
                self.mapping[row, n // self.table.size] = self.table.rows[row][-1]

    def _decode_tensor(self, inputs, end):
        return self._decode_logits(inputs, end).argmax(-1)

    def _decode_logits(self, inputs, end):
        ids, pos = inputs
        n = ids.size(0)
        e = self.engine
        if self.kernel is not None:
            writes = self.mapping[self.rows[:n], pos // 16] * 16 + pos % 16
            return self._forward(ids[:, None], self.kv, e.cos[pos][:, None, None, :],
                                 e.sin[pos][:, None, None, :], None, 0, end,
                                 pages=(writes, None), direct=(self.kernel, self.mapping, pos))
        valid = self.columns[:end] <= pos[:, None]
        locations = self.mapping[:n, self.blocks[:end]] * self.table.size + self.within[:end]
        # Redirect masked positions to each request's own first token.
        reads = torch.where(valid, locations, locations[:, :1]).flatten()
        writes = locations[self.rows[:n], pos]
        return self._forward(ids[:, None], self.kv, e.cos[pos][:, None, None, :],
                             e.sin[pos][:, None, None, :], valid[:, None, None, :],
                             0, end, pages=(writes, reads))

    @torch.inference_mode()
    def release(self, row):
        self.table.release(row, keep_last=bool(self.partial))
        if row != len(self.lengths) - 1:
            self.mapping[row].copy_(self.mapping[len(self.lengths) - 1])
            self.lengths[row] = self.lengths[-1]
        self.lengths.pop()
