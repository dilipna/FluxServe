"""Paged KV storage with a per-layer gather for PyTorch SDPA."""
import torch

from pages import PageTable
from runtime import BatchPool


class PagedPool(BatchPool):
    def __init__(self, engine, slots=8, page_count=640, capacity=2560):
        self.engine = engine
        self.table = PageTable(page_count)
        self.batch = slots
        self.capacity = min(capacity, page_count * self.table.size)
        if not 1 <= slots <= page_count or not 1 <= self.capacity <= engine.limit:
            raise ValueError("invalid pool geometry")
        self.lengths = []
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

    def can_admit(self, limit):
        return (len(self.lengths) < self.batch and limit <= self.capacity
                and self.table.fits(limit))

    @torch.inference_mode()
    def admit(self, tokens, limit=None):
        row, n = len(self.lengths), len(tokens)
        if limit is None:
            limit = self.capacity
        if not self.can_admit(limit):
            raise ValueError("no space for prompt")
        self.table.admit(n, limit)
        try:
            ids = torch.tensor([tokens], device=self.kv.device)
            blocks = self.table.rows[row]
            self.mapping[row, :len(blocks)] = self.rows.new_tensor(blocks)
            writes = self.mapping[row, self.blocks[:n]] * self.table.size + self.within[:n]
            e = self.engine
            logits = self._forward(ids, self.kv, e.cos[:n], e.sin[:n],
                                   None, 0, n, pages=(writes, None))
            token = logits.argmax(-1).item()
        except Exception:
            self.table.release(row)
            raise
        self.lengths.append(n)
        return token

    @torch.inference_mode()
    def decode(self, tokens):
        if not tokens or len(tokens) != len(self.lengths) or any(
                n >= limit for n, limit in zip(self.lengths, self.table.limits, strict=True)):
            raise ValueError("invalid decode batch or KV reservation exceeded")
        for row, n in enumerate(self.lengths):
            if n % self.table.size == 0:
                self.table.grow(row, n + 1)
                self.mapping[row, n // self.table.size] = self.table.rows[row][-1]
        return super().decode(tokens)

    def _decode_tensor(self, inputs, end):
        ids, pos = inputs
        n = ids.size(0)
        e = self.engine
        valid = self.columns[:end] <= pos[:, None]
        locations = self.mapping[:n, self.blocks[:end]] * self.table.size + self.within[:end]
        # Redirect masked positions to each request's own first token.
        reads = torch.where(valid, locations, locations[:, :1]).flatten()
        writes = locations[self.rows[:n], pos]
        logits = self._forward(ids[:, None], self.kv, e.cos[pos][:, None, None, :],
                               e.sin[pos][:, None, None, :], valid[:, None, None, :],
                               0, end, pages=(writes, reads))
        return logits.argmax(-1)

    @torch.inference_mode()
    def release(self, row):
        self.table.release(row)
        if row != len(self.lengths) - 1:
            self.mapping[row].copy_(self.mapping[len(self.lengths) - 1])
            self.lengths[row] = self.lengths[-1]
        self.lengths.pop()
