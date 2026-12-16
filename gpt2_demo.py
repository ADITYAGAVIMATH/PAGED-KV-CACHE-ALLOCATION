"""Optional: GPT-2 greedy decoding with the KV cache stored in paged blocks.
python gpt2_demo.py            real GPT-2 weights (needs internet the first time)
python gpt2_demo.py --random   tiny random model, offline correctness check
"""
import sys
import torch
from transformers import AutoTokenizer, DynamicCache, GPT2Config, GPT2LMHeadModel
from paged_cache import PagedAllocator
from workload import Request


class PagedKVPool:
    def __init__(self, cfg, capacity=512, block_size=16):
        self.alloc = PagedAllocator(capacity, block_size)
        shape = (cfg.n_layer, cfg.n_head, capacity, cfg.n_embd // cfg.n_head)
        self.k, self.v = torch.zeros(shape), torch.zeros(shape)

    def slots(self, rid, start, end):
        return torch.tensor([self.alloc.translate(rid, p) for p in range(start, end)], dtype=torch.long)

    def load(self, rid):
        """Gather this request's scattered blocks into the layout the model expects."""
        cache = DynamicCache()
        n = self.alloc.length.get(rid, 0)
        if n:
            idx = self.slots(rid, 0, n)
            for layer in range(self.k.shape[0]):
                cache.update(self.k[layer][:, idx].unsqueeze(0),
                             self.v[layer][:, idx].unsqueeze(0), layer)
        return cache

    def store(self, rid, cache, old, new):
        idx = self.slots(rid, old, new)
        for layer in range(self.k.shape[0]):
            self.k[layer][:, idx] = cache.layers[layer].keys[0, :, old:new]
            self.v[layer][:, idx] = cache.layers[layer].values[0, :, old:new]


@torch.no_grad()
def paged_generate(model, ids, n_new, pool, rid=0):
    assert pool.alloc.admit(Request(rid, 0, ids.shape[1], n_new, n_new)), "pool is full"
    pool.alloc.length[rid] = 0          # blocks are reserved, nothing written yet
    inp, out = ids, []
    for _ in range(n_new):
        old = pool.alloc.length[rid]
        new = old + inp.shape[1]
        res = model(inp, past_key_values=pool.load(rid), use_cache=True)
        if old == 0:
            pool.alloc.length[rid] = new                 # prompt blocks already exist
        else:
            assert pool.alloc.grow(rid), "pool is full"  # one decoded token
        pool.store(rid, res.past_key_values, old, new)
        inp = res.logits[:, -1].argmax(-1, keepdim=True)
        out.append(inp.item())
    blocks = list(pool.alloc.tables[rid])
    pool.alloc.free(rid)
    return out, blocks


@torch.no_grad()
def normal_generate(model, ids, n_new):
    inp, past, out = ids, None, []
    for _ in range(n_new):
        res = model(inp, past_key_values=past, use_cache=True)
        past = res.past_key_values
        inp = res.logits[:, -1].argmax(-1, keepdim=True)
        out.append(inp.item())
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    if "--random" in sys.argv:
        cfg = GPT2Config(n_layer=2, n_head=4, n_embd=64, vocab_size=1000)
        model, tok = GPT2LMHeadModel(cfg).eval(), None
        ids = torch.randint(0, 1000, (1, 21))
    else:
        model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
        tok = AutoTokenizer.from_pretrained("gpt2")
        ids = tok("Operating systems use paging because", return_tensors="pt").input_ids
    pool = PagedKVPool(model.config)
    paged, blocks = paged_generate(model, ids, 40, pool)
    normal = normal_generate(model, ids, 40)
    if tok:
        print(tok.decode(paged))
    print("Physical blocks used:", blocks)
    print("Same tokens as the normal cache:", paged == normal)
