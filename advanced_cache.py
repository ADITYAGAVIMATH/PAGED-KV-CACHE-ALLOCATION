"""Advanced Paged KV-Cache extensions:
1. SharedPagedAllocator: Automatic Prefix Caching + Copy-on-Write (CoW) forking.
2. simulate_with_swap: CPU-RAM swap preemption vs. recomputation preemption.
"""
from collections import deque
from math import ceil
from paged_cache import PagedAllocator


class SharedPagedAllocator(PagedAllocator):
    """Paged allocator with reference-counted prefix sharing and Copy-on-Write."""

    name = "Paged + Prefix/CoW"

    def __init__(self, capacity, block_size=4):
        super().__init__(capacity, block_size)
        self.ref_count = [0] * self.n_blocks
        self.prefix_cache = {}       # prefix_key -> list[int] of pinned full physical blocks
        self.pinned_blocks = set()   # blocks held in prefix_cache
        self.cow_copies = 0
        self.prefix_hits = 0

    def _pop_block(self):
        """Pop a free block, evicting an unused cached prefix if needed."""
        if not self.free_blocks:
            self._evict_unused_prefix()
        if not self.free_blocks:
            return None
        b = self.free_blocks.pop()
        self.ref_count[b] = 1
        return b

    def _evict_unused_prefix(self):
        for key, blocks in list(self.prefix_cache.items()):
            if all(self.ref_count[b] == 0 for b in blocks):
                del self.prefix_cache[key]
                for b in reversed(blocks):
                    self.pinned_blocks.discard(b)
                    self.free_blocks.append(b)
                return True
        return False

    def available_blocks(self, exclude_key=None):
        reclaimable = sum(
            len(blocks) for k, blocks in self.prefix_cache.items()
            if k != exclude_key and all(self.ref_count[b] == 0 for b in blocks)
        )
        return len(self.free_blocks) + reclaimable

    def admit(self, req, prefix_key=None, prefix_len=0):
        """Admit a request, reusing cached full prefix blocks when available."""
        n_full_prefix = (prefix_len // self.block_size) if prefix_key else 0
        cached = self.prefix_cache.get(prefix_key) if prefix_key else None

        if cached and len(cached) == n_full_prefix:
            total_blocks = ceil(req.prompt / self.block_size)
            new_need = max(0, total_blocks - n_full_prefix)
            if new_need > self.available_blocks(exclude_key=prefix_key):
                return False
            table = []
            for b in cached:
                self.ref_count[b] += 1
                table.append(b)
            for _ in range(new_need):
                b = self._pop_block()
                assert b is not None
                table.append(b)
            self.tables[req.rid] = table
            self.length[req.rid] = req.prompt
            self.prefix_hits += n_full_prefix
            return True

        need = ceil(req.prompt / self.block_size)
        if need > self.available_blocks():
            return False
        table = [self._pop_block() for _ in range(need)]
        self.tables[req.rid] = table
        self.length[req.rid] = req.prompt

        if prefix_key and n_full_prefix > 0:
            prefix_blocks = list(table[:n_full_prefix])
            self.prefix_cache[prefix_key] = prefix_blocks
            self.pinned_blocks.update(prefix_blocks)
        return True

    def admit_resumed(self, rid, saved_length):
        """Re-admit a swapped-out request with its exact saved token length."""
        need = ceil(saved_length / self.block_size)
        if need > self.available_blocks():
            return False
        self.tables[rid] = [self._pop_block() for _ in range(need)]
        self.length[rid] = saved_length
        return True

    def fork(self, src_rid, dst_rid):
        """Fork a running sequence (e.g. parallel sampling) via Copy-on-Write."""
        table = list(self.tables[src_rid])
        for b in table:
            self.ref_count[b] += 1
        self.tables[dst_rid] = table
        self.length[dst_rid] = self.length[src_rid]

    def grow(self, rid):
        """Append 1 token, performing Copy-on-Write if the tail block is shared."""
        if self.length[rid] % self.block_size == 0:
            b = self._pop_block()
            if b is None:
                return False
            self.tables[rid].append(b)
        else:
            last_b = self.tables[rid][-1]
            if self.ref_count[last_b] > 1:
                new_b = self._pop_block()
                if new_b is None:
                    return False
                self.ref_count[last_b] -= 1
                if self.ref_count[last_b] == 0 and last_b not in self.pinned_blocks:
                    self.free_blocks.append(last_b)
                self.tables[rid][-1] = new_b
                self.cow_copies += 1
        self.length[rid] += 1
        return True

    def free(self, rid):
        for b in reversed(self.tables.pop(rid)):
            self.ref_count[b] -= 1
            if self.ref_count[b] == 0 and b not in self.pinned_blocks:
                self.free_blocks.append(b)
        del self.length[rid]

    def release_prefix_cache(self):
        """Flush all unused prefix-cache blocks back to free_blocks."""
        while self._evict_unused_prefix():
            pass

    def physical_blocks_used(self):
        return len({b for t in self.tables.values() for b in t})

    def logical_blocks_used(self):
        return sum(len(t) for t in self.tables.values())

    def allocated(self):
        return self.physical_blocks_used() * self.block_size


def simulate_with_swap(requests, capacity=2048, block_size=4, mode="swap", prefix_len=0):
    """Compare preemption policies ('swap' to CPU RAM vs 'recompute') and prefix sharing."""
    alloc = SharedPagedAllocator(capacity, block_size)
    pending = deque(requests)
    queue, swapped, running = deque(), deque(), []
    generated, first_start = {}, {}
    history = []
    preemptions = swap_outs = swap_ins = recomputed_tokens = rejected = completed = 0
    step = 0

    while pending or queue or swapped or running:
        while pending and pending[0].arrival <= step:
            req = pending.popleft()
            if req.reservation > alloc.capacity:
                rejected += 1
            else:
                queue.append(req)

        # Resume swapped requests before admitting brand-new ones
        while swapped:
            v_req, v_gen, v_len = swapped[0]
            if alloc.admit_resumed(v_req.rid, v_len):
                swapped.popleft()
                running.append(v_req)
                generated[v_req.rid] = v_gen
                swap_ins += 1
            else:
                break

        while queue:
            req = queue[0]
            pk = "sys_prompt" if (prefix_len > 0 and req.prompt >= prefix_len) else None
            if alloc.admit(req, prefix_key=pk, prefix_len=prefix_len if pk else 0):
                queue.popleft()
                running.append(req)
                generated[req.rid] = 0
                first_start.setdefault(req.rid, step)
            else:
                break

        finished = []
        for req in list(running):
            if req not in running:
                continue
            while not alloc.grow(req.rid):
                victim = running.pop()
                preemptions += 1
                if mode == "swap":
                    v_len = alloc.length[victim.rid]
                    v_gen = generated[victim.rid]
                    alloc.free(victim.rid)
                    swapped.appendleft((victim, v_gen, v_len))
                    swap_outs += 1
                else:
                    recomputed_tokens += generated[victim.rid]
                    alloc.free(victim.rid)
                    queue.appendleft(victim)
                if victim is req:
                    break
            else:
                generated[req.rid] += 1
                if generated[req.rid] == req.out:
                    finished.append(req)

        history.append({
            "used": alloc.used(),
            "allocated": alloc.allocated(),
            "running": len(running),
            "swapped": len(swapped),
            "physical_blocks": alloc.physical_blocks_used(),
            "logical_blocks": alloc.logical_blocks_used(),
        })
        for req in finished:
            alloc.free(req.rid)
            running.remove(req)
            completed += 1
        step += 1

    alloc.release_prefix_cache()
    waits = [first_start[r.rid] - r.arrival for r in requests if r.rid in first_start]
    return {
        "mode": mode,
        "steps": step,
        "completed": completed,
        "rejected": rejected,
        "preemptions": preemptions,
        "swap_outs": swap_outs,
        "swap_ins": swap_ins,
        "recomputed_tokens": recomputed_tokens,
        "prefix_block_hits": alloc.prefix_hits,
        "cow_copies": alloc.cow_copies,
        "avg_wait": round(sum(waits) / len(waits), 1) if waits else 0.0,
        "peak_running": max((x["running"] for x in history), default=0),
        "peak_swapped": max((x["swapped"] for x in history), default=0),
        "avg_util": round(100 * sum(x["used"] / capacity for x in history) / len(history), 1) if history else 0.0,
        "history": history,
        "free_blocks_end": len(alloc.free_blocks),
        "n_blocks": alloc.n_blocks,
    }
