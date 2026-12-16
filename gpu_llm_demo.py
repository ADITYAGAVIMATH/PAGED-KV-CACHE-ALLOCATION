"""GPU Paged KV-Cache Demo with Grouped-Query Attention (GQA) & concurrent requests.

Examples:
    python gpu_llm_demo.py --random               # instant offline CUDA/CPU GQA check
    python gpu_llm_demo.py                        # runs Qwen/Qwen3-8B on CUDA GPU
    python gpu_llm_demo.py --model Qwen/Qwen3-4B  # specify any HuggingFace CausalLM
"""
import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, Qwen3Config, Qwen3ForCausalLM
from paged_cache import PagedAllocator
from workload import Request


def kv_shape_from_config(cfg):
    """Extract (n_layers, n_kv_heads, head_dim) for GPT-2, Llama, and Qwen configs."""
    n_layers = getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", None))
    n_heads = getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", None))
    n_kv_heads = getattr(cfg, "num_key_value_heads", n_heads)
    head_dim = getattr(cfg, "head_dim", None)
    if head_dim is None:
        hidden = getattr(cfg, "hidden_size", getattr(cfg, "n_embd"))
        head_dim = hidden // n_heads
    return n_layers, n_kv_heads, head_dim


class GPUPagedKVPool:
    """Shared GPU physical KV-cache pool managed by PagedAllocator."""

    def __init__(self, cfg, capacity=1024, block_size=16, device="cuda", dtype=torch.bfloat16):
        self.alloc = PagedAllocator(capacity, block_size)
        self.device = torch.device(device)
        self.dtype = dtype
        n_layers, n_kv_heads, head_dim = kv_shape_from_config(cfg)
        shape = (n_layers, n_kv_heads, capacity, head_dim)
        self.k = torch.zeros(shape, device=self.device, dtype=dtype)
        self.v = torch.zeros(shape, device=self.device, dtype=dtype)
        self.bytes_per_token = 2 * n_layers * n_kv_heads * head_dim * self.k.element_size()

    def slots(self, rid, start, end):
        return torch.tensor(
            [self.alloc.translate(rid, p) for p in range(start, end)],
            device=self.device,
            dtype=torch.long,
        )

    def load(self, rid):
        """Gather this request's scattered GPU blocks into DynamicCache."""
        cache = DynamicCache()
        n = self.alloc.length.get(rid, 0)
        if n:
            idx = self.slots(rid, 0, n)
            for layer in range(self.k.shape[0]):
                cache.update(
                    self.k[layer][:, idx].unsqueeze(0),
                    self.v[layer][:, idx].unsqueeze(0),
                    layer,
                )
        return cache

    def store(self, rid, cache, old, new):
        idx = self.slots(rid, old, new)
        for layer in range(self.k.shape[0]):
            self.k[layer][:, idx] = cache.layers[layer].keys[0, :, old:new]
            self.v[layer][:, idx] = cache.layers[layer].values[0, :, old:new]


@torch.no_grad()
def normal_generate(model, ids, n_new):
    inp, past, out = ids, None, []
    for _ in range(n_new):
        res = model(inp, past_key_values=past, use_cache=True)
        past = res.past_key_values
        inp = res.logits[:, -1].argmax(-1, keepdim=True)
        out.append(inp.item())
    return out


@torch.no_grad()
def paged_generate_concurrent(model, prompt_ids_list, n_new_list, max_out_list, pool):
    """Serve multiple requests concurrently, interleaving their block allocations."""
    state = {}
    for rid, (ids, n_new, max_out) in enumerate(zip(prompt_ids_list, n_new_list, max_out_list)):
        req = Request(rid, 0, ids.shape[1], max_out, n_new)
        assert pool.alloc.admit(req), f"Pool full admitting request {rid}"
        pool.alloc.length[rid] = 0
        state[rid] = {"inp": ids, "out": [], "target": n_new, "prompt_len": ids.shape[1]}

    peak_allocated_tokens = 0
    final_blocks = {}

    # Round-robin token step across active requests so physical blocks interleave
    while any(len(s["out"]) < s["target"] for s in state.values()):
        for rid, s in state.items():
            if len(s["out"]) >= s["target"]:
                continue
            old = pool.alloc.length[rid]
            new = old + s["inp"].shape[1]
            res = model(s["inp"], past_key_values=pool.load(rid), use_cache=True)
            if old == 0:
                pool.alloc.length[rid] = new
            else:
                assert pool.alloc.grow(rid), f"Pool full growing request {rid}"
            pool.store(rid, res.past_key_values, old, new)
            peak_allocated_tokens = max(peak_allocated_tokens, pool.alloc.allocated())
            nxt = res.logits[:, -1].argmax(-1, keepdim=True)
            s["inp"] = nxt
            s["out"].append(nxt.item())
            if len(s["out"]) == s["target"]:
                final_blocks[rid] = list(pool.alloc.tables[rid])

    for rid in list(state):
        pool.alloc.free(rid)

    return {rid: s["out"] for rid, s in state.items()}, final_blocks, peak_allocated_tokens


def format_prompt(tok, text):
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        try:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return tok(rendered, return_tensors="pt").input_ids
    return tok(text, return_tensors="pt").input_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--random", action="store_true", help="Run tiny offline random GQA model")
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--capacity", type=int, default=1024)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    torch.manual_seed(0)

    if args.random:
        cfg = Qwen3Config(
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,  # GQA: 2 KV heads shared across 4 query heads
            head_dim=32,
        )
        model, tok = Qwen3ForCausalLM(cfg).to(device=device, dtype=dtype).eval(), None
        prompt_ids = [
            torch.randint(0, 1000, (1, 14), device=device),
            torch.randint(0, 1000, (1, 22), device=device),
            torch.randint(0, 1000, (1, 10), device=device),
        ]
        n_new_list = [18, 25, 15]
        max_out_list = [256, 512, 256]
        label = "Random GQA Qwen3 (offline)"
    else:
        print(f"Loading {args.model} on {device} ({dtype})...")
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
        print(f"Loaded in {time.perf_counter() - t0:.1f}s")
        prompts = [
            "Explain in 2 sentences why operating systems use memory paging.",
            "What is a KV cache in large language models? Answer concisely.",
            "Give one advantage of fixed-size memory blocks over contiguous allocation.",
        ]
        prompt_ids = [format_prompt(tok, p).to(device) for p in prompts]
        n_new_list = [36, 40, 32]
        max_out_list = [256, 512, 256]
        label = args.model

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    pool = GPUPagedKVPool(model.config, capacity=args.capacity, block_size=args.block_size, device=device, dtype=dtype)
    n_layers, n_kv_heads, head_dim = kv_shape_from_config(model.config)
    print(f"\nModel: {label} | Device: {device} | KV shape: ({n_layers} layers, {n_kv_heads} KV heads, head_dim={head_dim})")
    print(f"KV size per token: {pool.bytes_per_token / 1024:.1f} KB | Block size: {args.block_size} tokens")

    t1 = time.perf_counter()
    paged_outs, blocks, peak_alloc_tokens = paged_generate_concurrent(
        model, prompt_ids, n_new_list, max_out_list, pool
    )
    paged_time = time.perf_counter() - t1

    trad_reserved_tokens = sum(p.shape[1] + m for p, m in zip(prompt_ids, max_out_list))
    trad_mb = trad_reserved_tokens * pool.bytes_per_token / (1024 ** 2)
    paged_mb = peak_alloc_tokens * pool.bytes_per_token / (1024 ** 2)
    saved_pct = 100.0 * (1.0 - peak_alloc_tokens / trad_reserved_tokens)

    all_match = True
    for rid, (ids, n_new) in enumerate(zip(prompt_ids, n_new_list)):
        normal_out = normal_generate(model, ids, n_new)
        match = paged_outs[rid] == normal_out
        all_match = all_match and match
        print(f"\n--- Request {rid} (prompt={ids.shape[1]}, generated={n_new}, max_out={max_out_list[rid]}) ---")
        print(f"Physical blocks: {blocks[rid]}")
        print(f"Exact match with normal cache: {match}")
        if tok:
            print("Output:", tok.decode(paged_outs[rid], skip_special_tokens=True).strip())

    print("\n=== Memory Comparison (3 concurrent requests) ===")
    print(f"Traditional worst-case KV reservation: {trad_reserved_tokens} tokens ({trad_mb:.2f} MB)")
    print(f"Paged peak KV allocated:               {peak_alloc_tokens} tokens ({paged_mb:.2f} MB)")
    print(f"KV memory saved by paging:             {saved_pct:.1f}%")
    print(f"Paged concurrent decode time:          {paged_time:.2f}s")
    if device == "cuda":
        print(f"Peak GPU VRAM allocated (model+pool):  {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB")
    print(f"ALL REQUESTS MATCH NORMAL CACHE: {all_match}")


if __name__ == "__main__":
    main()
