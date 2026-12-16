"""Step-by-step serving loop. The same loop drives both allocators."""
from collections import deque


def simulate(requests, alloc, record_maps=False):
    pending = deque(requests)
    queue, running = deque(), []
    generated, first_start = {}, {}
    history, maps = [], []
    preemptions = rejected = completed = frag_blocks = 0
    step = 0
    while pending or queue or running:
        while pending and pending[0].arrival <= step:
            req = pending.popleft()
            if req.reservation > alloc.capacity:       # can never fit
                rejected += 1
            else:
                queue.append(req)
        while queue and alloc.admit(queue[0]):         # first come, first served
            req = queue.popleft()
            running.append(req)
            generated[req.rid] = 0
            first_start.setdefault(req.rid, step)
        if queue and alloc.blocked_by_fragmentation(queue[0]):
            frag_blocks += 1
        finished = []
        for req in list(running):
            if req not in running:                     # preempted earlier in this step
                continue
            while not alloc.grow(req.rid):
                victim = running.pop()                 # most recently admitted
                alloc.free(victim.rid)
                queue.appendleft(victim)               # it restarts later
                preemptions += 1
                if victim is req:
                    break
            else:
                generated[req.rid] += 1
                if generated[req.rid] == req.out:
                    finished.append(req)
        history.append({
            "used": alloc.used(), "allocated": alloc.allocated(),
            "running": len(running), "external": alloc.external_fragmentation(),
            "table": alloc.table_entries(),
        })
        if record_maps:
            maps.append(alloc.memory_map())
        for req in finished:
            alloc.free(req.rid)
            running.remove(req)
            completed += 1
        step += 1
    waits = [first_start[r.rid] - r.arrival for r in requests if r.rid in first_start]
    return {
        "history": history, "maps": maps, "steps": step, "completed": completed,
        "rejected": rejected, "preemptions": preemptions, "frag_blocks": frag_blocks,
        "waits": waits, "capacity": alloc.capacity,
    }
