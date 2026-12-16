# Project Report & Viva Preparation Guide
**Title:** Paged KV-Cache Allocation for Memory-Efficient LLM Serving  
**Team 2:** Manasa B Vasare, Renuka Kagadal, Aditya Gavimath  
**Reference:** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023

---

## 1. Report Outline & Key Content

### Abstract
Large Language Models (LLMs) generate text autoregressively and cache Key (`K`) and Value (`V`) tensors for all past tokens to avoid recomputation. Because output length is unknown ahead of time, traditional allocators reserve one contiguous worst-case block (`prompt + max_out`), causing severe internal and external fragmentation. Inspired by OS virtual memory paging, this project implements a Paged KV-Cache allocator, compares it against traditional contiguous allocation across small/medium/heavy workloads, extends it with **Copy-on-Write Prefix Sharing** and **CPU Swap Preemption**, and validates token-for-token correctness on an NVIDIA RTX 4500 Ada GPU using **`Qwen/Qwen3-8B`**.

### Problem Statement & Background
* **KV Cache:** Stores past attention Keys and Values so each new token only computes its own `K`/`V`.
* **Memory Cost:** `128 KB/token` for Llama-3-8B (`2 × 32 layers × 8 KV heads × 128 dim × 2 bytes`) and `144 KB/token` for Qwen3-8B (`2 × 36 layers × 8 KV heads × 128 dim × 2 bytes`).
* **Internal Fragmentation:** Memory reserved up to `max_out` that is never actually generated (`53.3%` in heavy test).
* **External Fragmentation:** Free memory split into small non-adjacent gaps too small for the next request (`29.8%` in heavy test).

### System Design
* **Traditional (`TraditionalAllocator`):** First-fit contiguous region of size `prompt + max_out`.
* **Paged (`PagedAllocator`):** Fixed-size blocks of `B` tokens; allocates `ceil(prompt / B)` blocks initially and grows 1 block on demand (`length % B == 0`). Address translation: `slot = table[p // B] * B + (p % B)`.
* **Prefix Sharing & Copy-on-Write (`SharedPagedAllocator`):** Reference-counted blocks (`ref_count`) allow requests sharing a common system prompt to reuse identical physical blocks; `fork()` + `grow()` isolates divergent writes via CoW.
* **CPU Swap Preemption (`simulate_with_swap`):** Saves preempted requests' KV progress to simulated CPU RAM and resumes them without discarding generated tokens.

### Verified Experimental Results (`capacity=2048`, `block_size=4`, `seed=42`)
1. **Heavy Workload (200 requests):**
   * **Traditional:** `35.5%` utilisation, `53.3%` internal frag, `29.8%` external frag, `3.25` avg running (`6` peak), `9837` total steps, `4482.2` avg wait.
   * **Paged (Baseline):** `93.7%` utilisation, `0.7%` internal frag, `0.0%` external frag, `9.20` avg running (`19` peak), `4072` total steps, `1549.5` avg wait, `507` preemptions.
   * **Paged + CPU Swap:** `3816` steps, `0` recomputed tokens wasted (vs. `5515` in baseline), `1248.1` avg wait.
   * **Paged + CPU Swap + Prefix(64):** `3655` steps, `2112` prefix blocks reused, `363.3` avg wait, `23` peak running, `95.6%` utilisation.
2. **Real GPU Verification (`Qwen/Qwen3-8B` on RTX 4500 Ada 24 GB, `bfloat16`):**
   * 3 concurrent requests (`max_out` 256/512/256) reserved `192` tokens (`27.00 MB`) with paging vs. `1100` tokens (`154.69 MB`) traditional → **`82.5%` KV memory saved**.
   * Peak GPU VRAM allocated: **`15.43 GB`**; **`100%` exact token match** with standard HuggingFace caching.

### Limitations & Future Work
* The PyTorch GPU demo gathers scattered blocks into a contiguous `DynamicCache` before each forward pass (testing functional correctness and memory layout rather than custom CUDA PagedAttention kernel speed).
* Future work: custom Triton/CUDA PagedAttention kernel for zero-copy attention directly over non-contiguous blocks.

---

## 2. Viva Questions & Short Answers

1. **Why is a KV cache needed?**  
   To store Key and Value vectors of past tokens so the LLM doesn't recompute them on every generated token.
2. **Why does traditional allocation waste so much memory?**  
   Because output length is unknown upfront, reserving `prompt + max_out` contiguously creates internal fragmentation (unused tail space) and external fragmentation (scattered small gaps).
3. **How is paged KV cache like OS virtual memory?**  
   Physical memory is split into fixed-size blocks (pages), and each request has a block table (page table) translating logical token indices via `table[p // B] * B + (p % B)`.
4. **Why is external fragmentation 0% with paging?**  
   All blocks are equal in size, so any free physical block can serve any request.
5. **What is the only memory waste left in paging?**  
   At most `B - 1` token slots in each request's last block.
6. **Why not always use `block_size = 1`?**  
   `block_size = 1` gives zero waste, but the block table grows to one entry per token (`2048` entries vs `512` at `block=4`), increasing lookup and metadata overhead.
7. **What is Grouped-Query Attention (GQA) and why does it help KV cache?**  
   In models like Qwen3-8B (`32` query heads, `8` KV heads), multiple query heads share the same K/V heads—shrinking KV cache memory by 4×.
8. **How does Copy-on-Write prefix sharing work?**  
   Multiple requests sharing a system prompt point to the same physical blocks (`ref_count > 1`). Only when a request modifies a shared partial block does it copy that block privately.
9. **Why is CPU swap preemption better than restarting from 0?**  
   Under memory pressure, swapping preserves already-generated KV state (`0` recomputed tokens wasted instead of `5515` in the heavy test), reducing total completion steps from `4072` to `3816`.
10. **How does `gpu_llm_demo.py` differ from production vLLM?**  
    vLLM uses custom CUDA kernels that read scattered physical blocks directly during attention, whereas `gpu_llm_demo.py` gathers blocks into `DynamicCache` per step to verify exactness on standard HuggingFace models.
