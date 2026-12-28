"""CPU ownership ledger for fixed-size GPU KV pages."""


class PageTable:
    def __init__(self, count, size=16):
        if count < 1 or size < 1:
            raise ValueError("positive page count and size required")
        self.count = count
        self.size = size
        self.free = list(reversed(range(count)))
        self.rows = []
        self.limits = []
        self.reserved = 0

    def pages(self, length):
        return (length + self.size - 1) // self.size

    def fits(self, limit):
        return 0 < limit and self.reserved + self.pages(limit) <= self.count

    def admit(self, length, limit):
        if not 0 < length <= limit or not self.fits(limit):
            raise ValueError("insufficient KV capacity")
        self.reserved += self.pages(limit)
        self.limits.append(limit)
        self.rows.append([])
        self.grow(len(self.rows) - 1, length)

    def grow(self, row, length):
        if not 0 <= row < len(self.rows) or not 0 < length <= self.limits[row]:
            raise ValueError("KV reservation exceeded")
        ids = self.rows[row]
        while len(ids) < self.pages(length):
            ids.append(self.free.pop())

    def release(self, row, keep_last=False):
        # A partially processed prompt stays behind all decode rows.
        last = len(self.rows) - 1 - int(keep_last)
        if not 0 <= row <= last:
            raise IndexError(row)
        self.free.extend(self.rows[row])
        self.reserved -= self.pages(self.limits[row])
        for items in (self.rows, self.limits):
            items[row] = items[last]
            items.pop(last)

    def stats(self, lengths):
        used = self.count - len(self.free)
        return dict(total_pages=self.count, assigned_pages=used,
                    free_pages=len(self.free), committed_pages=self.reserved,
                    live_tokens=sum(lengths), tail_tokens=used * self.size - sum(lengths))
