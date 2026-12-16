"""Interactive query/chat CLI using Qwen/Qwen3-8B and GPUPagedKVPool.

Usage:
    python chat_paged.py                               # interactive chat loop
    python chat_paged.py --prompt "Explain OS paging"  # single query
    python chat_paged.py --thinking                    # enable Qwen3 thinking mode
"""
import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from gpu_llm_demo import GPUPagedKVPool
from workload import Request


def get_eos_ids(model, tok):
    ids = set()
    for src in (getattr(tok, "eos_token_id", None), getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(src, (list, tuple, set)):
            ids.update(int(x) for x in src)
        elif src is not None:
            ids.add(int(src))
    return ids


def encode_messages(tok, messages, thinking=False):
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        try:
            text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
            )
        except TypeError:
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = messages[-1]["content"]
    return tok(text, return_tensors="pt").input_ids


@torch.no_grad()
def answer_query(model, tok, pool, messages, max_new_tokens=512, thinking=False, rid=0):
    ids = encode_messages(tok, messages, thinking=thinking).to(pool.device)
    prompt_len = ids.shape[1]
    if prompt_len + max_new_tokens > pool.alloc.capacity:
        raise ValueError(
            f"Prompt ({prompt_len}) + max_new_tokens ({max_new_tokens}) exceeds pool capacity ({pool.alloc.capacity})."
        )

    assert pool.alloc.admit(Request(rid, 0, prompt_len, max_new_tokens, max_new_tokens)), "KV pool is full"
    pool.alloc.length[rid] = 0
    eos_ids = get_eos_ids(model, tok)

    inp, out = ids, []
    prev_text = ""
    t0 = time.perf_counter()

    for _ in range(max_new_tokens):
        old = pool.alloc.length[rid]
        new = old + inp.shape[1]
        res = model(inp, past_key_values=pool.load(rid), use_cache=True)
        if old == 0:
            pool.alloc.length[rid] = new
        else:
            assert pool.alloc.grow(rid), "KV pool is full"
        pool.store(rid, res.past_key_values, old, new)

        nxt = res.logits[:, -1].argmax(-1, keepdim=True)
        tok_id = nxt.item()
        if tok_id in eos_ids:
            break
        out.append(tok_id)
        inp = nxt

        full_text = tok.decode(out, skip_special_tokens=True)
        print(full_text[len(prev_text):], end="", flush=True)
        prev_text = full_text

    elapsed = time.perf_counter() - t0
    blocks = list(pool.alloc.tables[rid])
    alloc_toks = pool.alloc.allocated()
    pool.alloc.free(rid)
    print()

    trad_mb = (prompt_len + max_new_tokens) * pool.bytes_per_token / (1024 ** 2)
    paged_mb = alloc_toks * pool.bytes_per_token / (1024 ** 2)
    print(
        f"[tokens: prompt={prompt_len}, gen={len(out)} | blocks={len(blocks)}x{pool.alloc.block_size} | "
        f"KV: {paged_mb:.2f} MB vs trad {trad_mb:.2f} MB | {elapsed:.2f}s]"
    )
    return prev_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--prompt", default=None, help="Run a single query and exit")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--capacity", type=int, default=4096)
    ap.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking mode")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Loading {args.model} on {device} ({dtype})...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    pool = GPUPagedKVPool(
        model.config, capacity=args.capacity, block_size=args.block_size, device=device, dtype=dtype
    )
    print(f"Ready in {time.perf_counter() - t0:.1f}s! Type /clear to reset chat, /quit to exit.\n")

    if args.prompt:
        print("Qwen> ", end="", flush=True)
        answer_query(
            model, tok, pool, [{"role": "user", "content": args.prompt}],
            max_new_tokens=args.max_tokens, thinking=args.thinking,
        )
        return

    history = []
    rid = 0
    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"/quit", "/exit", "exit", "quit"}:
            break
        if q.lower() == "/clear":
            history.clear()
            print("[Conversation cleared]\n")
            continue

        history.append({"role": "user", "content": q})
        print("Qwen> ", end="", flush=True)
        reply = answer_query(
            model, tok, pool, history, max_new_tokens=args.max_tokens, thinking=args.thinking, rid=rid
        )
        history.append({"role": "assistant", "content": reply})
        rid += 1
        print()


if __name__ == "__main__":
    main()
