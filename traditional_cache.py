"""Method 1: one continuous region per request, sized for the worst case."""


class TraditionalAllocator:
    name = "Traditional"

    def __init__(self, capacity):
        self.capacity = capacity
        self.regions = {}   # rid -> [start, reserved, used]

    def free_regions(self):
        """Return the gaps as (start, size) pairs."""
        gaps, pos = [], 0
        for start, size, _ in sorted(self.regions.values()):
            if start > pos:
                gaps.append((pos, start - pos))
            pos = start + size
        if pos < self.capacity:
            gaps.append((pos, self.capacity - pos))
        return gaps

    def admit(self, req):
        for start, size in self.free_regions():        # first fit
            if size >= req.reservation:
                self.regions[req.rid] = [start, req.reservation, req.prompt]
                return True
        return False

    def grow(self, rid):
        self.regions[rid][2] += 1                      # space is already reserved
        return True

    def free(self, rid):
        del self.regions[rid]                          # neighbouring gaps merge by themselves

    def used(self):
        return sum(r[2] for r in self.regions.values())

    def allocated(self):
        return sum(r[1] for r in self.regions.values())

    def external_fragmentation(self):
        sizes = [s for _, s in self.free_regions()]
        return 1 - max(sizes) / sum(sizes) if sizes else 0.0

    def blocked_by_fragmentation(self, req):
        """Enough free memory in total, but no single gap is large enough."""
        sizes = [s for _, s in self.free_regions()]
        return sum(sizes) >= req.reservation > max(sizes, default=0)

    def table_entries(self):
        return len(self.regions)

    def memory_map(self):
        """0 = free, 1 = reserved but unused, rid + 2 = used."""
        cells = [0] * self.capacity
        for rid, (start, size, used) in self.regions.items():
            cells[start:start + size] = [rid + 2] * used + [1] * (size - used)
        return cells
