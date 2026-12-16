# Paged KV-Cache Project Overview & System Walkthrough

**Team 2:** Manasa B Vasare, Renuka Kagadal, Aditya Gavimath  
**Core Reference:** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023)

This document explains **what this project is**, **why the problem exists**, and **exactly what happens inside every file and runtime flow**—both in the simulator and on the real **RTX 4500 Ada GPU (`Qwen/Qwen3-8B`)**.

---

## 1. The Core Concept (Why We Need Paged KV Caching)

### What is a KV Cache?
An LLM generates text **one token at a time** (autoregressive decoding). At each step, self-attention needs the **Key (`K`)** and **Value (`V`)** vectors for *all previous tokens* in the sequence.
* Instead of recomputing `K` and `V` for the entire prompt + previous output at every token, the serving engine caches them in GPU VRAM (**KV Cache**).
* **Size per token:**
  * Llama-3-8B (16-bit, 32 layers, 8 KV heads, head_dim 128): **`128 KB/token`**
  * Qwen3-8B (16-bit, 36 layers, 8 KV heads, head_dim 128): **`144 KB/token`**

### Why Traditional Contiguous Allocation Fails
When a request arrives, the user provides a prompt (`prompt`) and an upper limit (`max_out`), **but the actual output length (`out`) is unknown until the model finishes**.

`TraditionalAllocator` reserves **one continuous block** of `prompt + max_out` upfront:
1. **Internal Fragmentation (`53.3%` in heavy test):** If `max_out = 512` is reserved but the model stops at `80` tokens, `432` token slots sit unused and locked.
2. **External Fragmentation (`29.8%` in heavy test):** As requests finish, free memory splits into small scattered gaps. Even when total free memory is large enough for the next request, it is blocked if no *single contiguous gap* fits `prompt + max_out`.

### How Paged KV Caching Solves It
Inspired by **Operating System virtual memory paging**:
1. Memory is divided into **fixed-size blocks (pages)** of `B` tokens (e.g., `B = 4` or `8`).
2. Each request has a **block table** (`tables[rid]`) mapping logical block indices to physical block IDs.
3. On arrival, we allocate **only** `ceil(prompt / B)` blocks for the prompt—**nothing** for `max_out`.
4. As tokens generate one by one, a new block is allocated **only when the current last block becomes full** (`length % B == 0`).
5. **Address translation** maps logical token index `p` to a physical memory slot:
   ```text
   block, offset = divmod(p, B)
   physical_slot = tables[rid][block] * B + offset
   ```
Because all blocks are the same size, blocks do **not** need to be adjacent in physical memory → **0% external fragmentation**, and at most `B - 1` wasted slots in the very last block!

---

## 2. System Architecture & How Files Connect

```text
  workload.py (Request generator: small=10, medium=50, heavy=200)
       │
       ▼
  ┌──────────────────────────┬─────────────────────────────┬──────────────────────────┐
  │  traditional_cache.py    │  paged_cache.py             │  advanced_cache.py       │
  │  TraditionalAllocator    │  PagedAllocator             │  SharedPagedAllocator    │
  │  (contiguous + gaps)     │  (fixed blocks + translate) │  (Prefix CoW + CPU Swap) │
  └────────────┬─────────────┴──────────────┬──────────────┴──────────────┬───────────┘
               │                            │                             │
               ▼                            ▼                             ▼
             simulator.py (simulate)                               simulate_with_swap
               │                                                          │
               ▼                                                          │
         performance.py (summarise, compare) ◄────────────────────────────┘
               │
       ┌───────┴────────────────────────┐
       ▼                                ▼
  experiments.py                     app.py
  (saves CSVs & PNGs in results/)    (3-tab Streamlit Web Dashboard)

  Real Neural Network Path (GPU / PyTorch):
  paged_cache.py ──► gpu_llm_demo.py (GPUPagedKVPool + Qwen/Qwen3-8B concurrent CUDA)
                 ├──► chat_paged.py   (Interactive Q&A CLI with live token streaming)
                 └──► gpt2_demo.py    (Baseline GPT-2 correctness check)
```

---

## 3. What Happens Step-by-Step Inside Each Component

### A. Workload Generation (`workload.py`)
`generate(n, seed=42)` creates `n` `Request` objects sorted by `(arrival, rid)`:
* `arrival`: step when request enters (`0 .. 2*n`)
* `prompt`: prompt tokens (`20 .. 200`)
* `max_out`: user's maximum output budget (`128`, `256`, or `512`)
* `out`: true generated tokens (`10 .. max_out`) — **hidden from the allocators**, just like real LLM serving.

### B. Allocators (`traditional_cache.py` vs. `paged_cache.py`)
* **`TraditionalAllocator`**:
  * `admit(req)`: scans `free_regions()` (first-fit) for a contiguous gap `>= req.reservation` (`prompt + max_out`).
  * `grow(rid)`: increments `used` (already reserved).
  * `blocked_by_fragmentation(req)`: checks if total free space `>= req.reservation` while the largest contiguous gap is `< req.reservation`.
* **`PagedAllocator`**:
  * `admit(req)`: pops `ceil(req.prompt / block_size)` physical block IDs from `free_blocks` stack.
  * `grow(rid)`: if `length[rid] % block_size == 0`, pops 1 new block (returns `False` if pool is empty); otherwise uses the remaining space in the current block.
  * `free(rid)`: returns all physical blocks back to `free_blocks`.

### C. Step-by-Step Serving Loop (`simulator.py`)
Every tick (`step = 0, 1, 2, ...`):
1. **Arrivals:** Move newly arrived requests into `queue` (rejecting any whose `reservation > capacity`).
2. **Admission (FCFS):** Admit from the front of `queue` while `alloc.admit(...)` succeeds.
3. **Token Generation:** Each running request advances **1 token** (`alloc.grow(rid)`).
   * If `PagedAllocator` runs out of free blocks, it **preempts the newest running request** (`victim = running.pop()`), frees its blocks, and puts it back at the front of `queue` (in baseline `simulate()`, it restarts from 0; in `simulate_with_swap()`, its state moves to CPU RAM).
4. **Metrics & Cleanup:** Records `used`, `allocated`, `running`, `external`, and `table` entries (plus optional `memory_map()`), then frees finished requests (`generated[rid] == req.out`).

### D. Advanced Extensions (`advanced_cache.py`)
1. **Automatic Prefix Sharing & Copy-on-Write (`SharedPagedAllocator`):**
   * Maintains `ref_count[block_id]` for every physical block.
   * Requests sharing the same system prompt (`prefix_key`) reuse the same full physical prefix blocks (`ref_count += 1`), saving VRAM and reducing queue waiting times.
   * `fork(src_rid, dst_rid)` shares all blocks between sequences (e.g., parallel sampling). If a forked sequence writes into a shared partial tail block (`ref_count[last_b] > 1`), `grow()` automatically performs **Copy-on-Write**: allocates a fresh private block, decrements the shared block's `ref_count`, and isolates the write.
   * Unused cached prefix blocks are automatically evicted when memory pressure occurs.
2. **CPU Swap Preemption (`simulate_with_swap`):**
   * Instead of throwing away a preempted request's KV cache (`recompute` mode wasted `5,515` tokens in the heavy test), `mode="swap"` saves the request's progress (`v_gen`, `v_len`) to simulated CPU RAM and prioritizes resuming swapped requests when GPU blocks free up (`0` wasted recomputed tokens).

### E. Real GPU LLM Execution (`gpu_llm_demo.py` & `chat_paged.py`)
On the **RTX 4500 Ada (24 GB VRAM)** with **`Qwen/Qwen3-8B`** (`torch.bfloat16`):
1. `GPUPagedKVPool` pre-allocates two physical GPU tensors:
   * `self.k` and `self.v` with shape `(36 layers, 8 KV heads, capacity, 128 head_dim)` (**144.0 KB/token**).
2. During `paged_generate_concurrent()` (3 concurrent prompts decoded round-robin):
   * **Prefill (step 0):** Computes `K`/`V` for all prompt tokens and `store()`s them into the request's physical blocks.
   * **Decode (each token):**
     1. `load(rid)` translates logical positions `[0 .. old)` via `alloc.translate()` and gathers the request's scattered GPU blocks into a `DynamicCache`.
     2. Runs `model(next_token, past_key_values=cache, use_cache=True)`.
     3. Calls `alloc.grow(rid)` (allocating a new physical block only every `block_size` tokens).
     4. `store()` writes the new token's `K` and `V` back into its translated physical GPU slot.
   * Because the 3 requests interleave step-by-step, their physical block IDs alternate cleanly (e.g., `[0, 1, 2, 3, 13, 16, 19, 22]`, `[4, 5, 6, 7, 12, 15, 18, 21, 23]`, `[8, 9, 10, 11, 14, 17, 20]`) while producing **100% identical tokens** to standard HuggingFace caching and saving **`82.5%` KV memory** (`27.00 MB` vs. `154.69 MB`).

### F. Interactive Web Dashboard (`app.py`)
Running `streamlit run app.py` launches 3 tabs:
1. **Allocator Simulator:** Interactive sliders for request count, memory capacity, block size (`1`–`256`), and step slider showing the live physical memory map (dark = free, grey = wasted, colour = active tokens) + utilisation/concurrency/waste charts.
2. **Advanced: Prefix Sharing & CPU Swap:** Side-by-side table and chart comparing Recompute vs. CPU Swap vs. Swap + Prefix Sharing.
3. **GPU LLM Status (`Qwen3-8B`):** Live `nvidia-smi` GPU readout and one-click button to run the 3-request concurrent GPU demo.

---

## 4. Verified Results Summary

* **Unit Tests (`pytest -v`):** **`15 / 15 passed`** (`10` in `test_cache.py` + `5` in `test_advanced.py`).
* **Heavy Simulation (200 requests, `capacity=2048`, `block_size=4`):**
  * Traditional: `35.5%` utilisation, `53.3%` internal frag, `29.8%` external frag, `9837` steps, `4482.2` avg wait.
  * Paged (Baseline): `93.7%` utilisation, `0.7%` internal frag, `0.0%` external frag, `4072` steps, `1549.5` avg wait.
  * Paged + CPU Swap: `3816` steps, `0` recomputed tokens wasted, `1248.1` avg wait.
  * Paged + CPU Swap + Prefix(`64`): `3655` steps, `2112` prefix blocks reused, `363.3` avg wait, `23` peak running, `95.6%` utilisation.
* **Real GPU (`Qwen/Qwen3-8B` on RTX 4500 Ada):** `82.5%` KV memory saved, `15.43 GB` peak VRAM, exact token match = `True`.
