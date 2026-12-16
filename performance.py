"""Turns a simulation result into the numbers shown in the report."""
from paged_cache import PagedAllocator
from simulator import simulate
from traditional_cache import TraditionalAllocator

KB_PER_TOKEN = 128      # Llama-3-8B, 16-bit: 2 x 32 layers x 8 KV heads x 128 x 2 bytes


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def summarise(res):
    h, cap = res["history"], res["capacity"]
    allocated = sum(x["allocated"] for x in h)
    wasted = [x["allocated"] - x["used"] for x in h]
    return {
        "Utilisation %": round(100 * mean([x["used"] / cap for x in h]), 1),
        "Wasted tokens (avg)": round(mean(wasted), 1),
        "Wasted MB (avg)": round(mean(wasted) * KB_PER_TOKEN / 1024, 1),
        "Internal fragmentation %": round(100 * sum(wasted) / allocated, 1) if allocated else 0,
        "External fragmentation %": round(100 * mean([x["external"] for x in h]), 1),
        "Steps blocked by fragmentation": res["frag_blocks"],
        "Running requests (avg)": round(mean([x["running"] for x in h]), 2),
        "Running requests (peak)": max(x["running"] for x in h),
        "Total steps": res["steps"],
        "Requests per 100 steps": round(100 * res["completed"] / res["steps"], 2),
        "Waiting steps (avg)": round(mean(res["waits"]), 1),
        "Admitted without waiting %": round(100 * mean([w == 0 for w in res["waits"]]), 1),
        "Preemptions": res["preemptions"],
        "Completed": res["completed"],
        "Rejected": res["rejected"],
        "Table entries (peak)": max(x["table"] for x in h),
    }


def compare(requests, capacity=2048, block_size=4, record_maps=False):
    allocs = [TraditionalAllocator(capacity), PagedAllocator(capacity, block_size)]
    return {a.name: simulate(requests, a, record_maps) for a in allocs}
