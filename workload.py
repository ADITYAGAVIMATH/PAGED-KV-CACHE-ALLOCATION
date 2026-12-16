"""Creates the list of LLM requests used by both allocators."""
import random
from dataclasses import dataclass

SCENARIOS = {"small": 10, "medium": 50, "heavy": 200}


@dataclass
class Request:
    rid: int
    arrival: int      # step at which the request arrives
    prompt: int       # prompt tokens
    max_out: int      # output limit asked for by the user
    out: int          # tokens really generated (unknown to the allocator)

    @property
    def reservation(self):
        return self.prompt + self.max_out


def generate(n, seed=42):
    rng = random.Random(seed)
    reqs = []
    for rid in range(n):
        max_out = rng.choice([128, 256, 512])
        reqs.append(Request(rid, rng.randint(0, 2 * n), rng.randint(20, 200),
                            max_out, rng.randint(10, max_out)))
    return sorted(reqs, key=lambda r: (r.arrival, r.rid))
