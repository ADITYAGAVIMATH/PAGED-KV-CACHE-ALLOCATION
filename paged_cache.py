"""Method 2: fixed-size blocks, allocated only when needed."""
from math import ceil


class PagedAllocator:
    name = "Paged"

    def __init__(self, capacity, block_size=4):
        self.capacity = capacity
        self.block_size = block_size
        self.n_blocks = capacity // block_size
        self.free_blocks = list(range(self.n_blocks - 1, -1, -1))  # stack of free block ids
        self.tables = {}    # rid -> [physical block ids, in logical order]
        self.length = {}    # rid -> tokens stored

    def admit(self, req):
        need = ceil(req.prompt / self.block_size)
        if need > len(self.free_blocks):
            return False
        self.tables[req.rid] = [self.free_blocks.pop() for _ in range(need)]
        self.length[req.rid] = req.prompt
        return True

    def grow(self, rid):
        """Add one token. Returns False if a new block is needed and none is free."""
        if self.length[rid] % self.block_size == 0:    # last block is full
            if not self.free_blocks:
                return False
            self.tables[rid].append(self.free_blocks.pop())
        self.length[rid] += 1
        return True

    def free(self, rid):
        self.free_blocks.extend(reversed(self.tables.pop(rid)))
        del self.length[rid]

    def translate(self, rid, position):
        """Logical token position -> physical slot, like a page table."""
        block, offset = divmod(position, self.block_size)
        return self.tables[rid][block] * self.block_size + offset

    def used(self):
        return sum(self.length.values())

    def allocated(self):
        return sum(len(t) for t in self.tables.values()) * self.block_size

    def external_fragmentation(self):
        return 0.0          # every free block can serve any request

    def blocked_by_fragmentation(self, req):
        return False

    def table_entries(self):
        return sum(len(t) for t in self.tables.values())

    def memory_map(self):
        cells = [0] * self.capacity
        for rid, table in self.tables.items():
            left = self.length[rid]
            for b in table:
                n = min(left, self.block_size)
                start = b * self.block_size
                cells[start:start + self.block_size] = [rid + 2] * n + [1] * (self.block_size - n)
                left -= n
        return cells
