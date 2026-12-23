# Paged KV-Cache Allocation for LLM Serving

Course project by **Team 2** (Manasa B Vasare, Renuka Kagadal, Aditya Gavimath).

This project implements and evaluates fixed-size paged KV-cache allocation against traditional contiguous reservation for LLM inference, following the paging idea from PagedAttention / vLLM (Kwon et al., SOSP 2023). It covers a serving simulator, Copy-on-Write prefix sharing, CPU swap preemption, a live browser dashboard with streaming prompt comparison, and a PyTorch CUDA test on `Qwen/Qwen3-8B`.

## What We Built

1. **Contiguous baseline vs. paged allocator** (`traditional_cache.py`, `paged_cache.py`, `simulator.py`, `workload.py`):
   Both allocators run through the same discrete-step FCFS serving loop. `TraditionalAllocator` uses first-fit contiguous reservation sized for `prompt + max_out`. `PagedAllocator` splits memory into fixed-size blocks of `B` tokens, allocates `ceil(prompt / B)` blocks on admission, grows one block only when the last block fills, and translates logical token positions with:
   ```text
   physical_slot = tables[rid][position // B] * B + (position % B)
   ```
   Because all blocks are the same size, external fragmentation is always `0.0%`, and unused tail space per active request is strictly less than `B` slots.

2. **Prefix sharing and CPU swap preemption** (`advanced_cache.py`):
   - `SharedPagedAllocator` indexes full system-prompt blocks with reference counts (`ref_count > 1`) so incoming requests reuse existing physical blocks instead of duplicating them. When a request diverges inside a shared partial tail block, it allocates a private copy (Copy-on-Write).
   - `simulate_with_swap` saves evicted requests' KV state to simulated host RAM when the GPU pool fills up and resumes them from where they paused, instead of discarding generated tokens and recomputing from scratch.

3. **Benchmark scripts and metrics** (`performance.py`, `experiments.py`):
   Computes utilisation %, internal and external fragmentation %, wasted tokens/MB, queue waiting steps, total completion steps, preemptions, and peak page-table entries across small (10), medium (50), and heavy (200) workloads plus a block-size sweep (`B = 1, 4, 16, 64, 256`).

4. **Real GPU validation on `Qwen/Qwen3-8B`** (`gpu_llm_demo.py`, `chat_paged.py`, `gpt2_demo.py`):
   `GPUPagedKVPool` stores K and V tensors in a shared CUDA pool in `bfloat16` (`36` layers, `8` KV heads via GQA, `head_dim = 128`, `144.0 KB/token`). Concurrent requests interleave physical blocks in VRAM, and outputs are verified token-for-token against HuggingFace `DynamicCache`.

5. **Interactive live dashboard** (`dashboard_server.py`, `live_dashboard.html`, `app.py`):
   - Tab 1 (`Allocation Simulator`): 1D linear memory rulers, 2D block matrices, live utilisation chart, clickable page tables, token address translator, and step event log.
   - Tab 2 (`Prefix Sharing & CPU Swap`): inline workload, block size, and shared prefix controls with refresh feedback comparing recompute, CPU swap, and prefix sharing.
   - Tab 3 (`GPU Validation & Multi-User Prompt Lab`): displays verified RTX 4500 Ada results and lets you enter `N = 1..10` custom prompts (streamed token-by-token over NDJSON with live Traditional vs. Paged VRAM comparisons up to `max_out = 512`) or `N > 10` to auto-generate a multi-user contention workload.
   - Also includes a Streamlit version in `app.py`.

6. **Automated tests and documentation** (`test_cache.py`, `test_advanced.py`):
   20 pytest tests checking allocator invariants, zero block collisions, zero leaks across block sizes 1 to 256, Copy-on-Write isolation, swap integrity, GQA tensor shapes, dashboard RLE traces, `max_out` scaling, and NDJSON streaming. Reports, slides, and annotated walkthrough guides are stored directly in the repo.

## Architecture and Design Diagrams

### System Architecture

![System Architecture](results/figures/fig2_system_architecture.png)

### Traditional Contiguous Allocation vs. Fixed-Size Paging

![Traditional vs Paged KV-Cache](results/figures/fig1_fragmentation_vs_paging.png)

### Prefix Sharing (Copy-on-Write) and CPU Swap Preemption

![Copy-on-Write Prefix Sharing and CPU Swap](results/figures/fig3_cow_and_swap.png)

## Results

### 1. Traditional vs. Paged Across Workloads

Parameters: `capacity = 2048` tokens, `block_size = 4`, `seed = 42`.

| Workload | Method | Utilisation | Internal Frag | External Frag | Blocked Steps | Total Steps | Avg Wait | Peak Running |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small (10 reqs) | Traditional | 33.5% | 54.2% | 17.8% | 355 | 856 | 352.2 | 4 |
| Small (10 reqs) | Paged (B=4) | 70.7% | 0.5% | 0.0% | 0 | 406 | 0.0 | 10 |
| Medium (50 reqs) | Traditional | 34.7% | 53.8% | 31.1% | 1195 | 2720 | 1173.3 | 5 |
| Medium (50 reqs) | Paged (B=4) | 79.5% | 0.7% | 0.0% | 0 | 1266 | 296.1 | 16 |
| Heavy (200 reqs) | Traditional | 35.5% | 53.3% | 29.8% | 4035 | 9837 | 4482.2 | 6 |
| Heavy (200 reqs) | Paged (B=4) | 93.7% | 0.7% | 0.0% | 0 | 4072 | 1549.5 | 19 |

On the heavy workload, paging raises utilisation from 35.5% to 93.7%, removes external fragmentation (29.8% to 0.0%), lifts peak concurrency from 6 to 19 active requests, and finishes in 4072 steps instead of 9837 (2.4x fewer steps).

![Memory Utilisation Over Time](results/utilisation.png)

### 2. Block Size Trade-Off (heavy workload, 200 reqs)

| Block Size | Utilisation | Avg Wasted Tokens | Internal Frag | Total Steps | Preemptions | Peak Table Entries |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 94.4% | 0.0 | 0.0% | 4107 | 578 | 2048 |
| 4 | 93.7% | 13.8 | 0.7% | 4072 | 507 | 512 |
| 16 | 91.6% | 67.0 | 3.4% | 4153 | 461 | 128 |
| 64 | 83.5% | 254.6 | 13.0% | 4575 | 388 | 32 |
| 256 | 62.3% | 727.1 | 36.3% | 5992 | 105 | 8 |

`B = 1` gives zero tail waste but increases page-table entries 4x compared to `B = 4` (2048 vs 512). Large blocks (`B = 256`) shrink the page table to 8 entries but push internal waste to 36.3%. `B = 4` to `16` balances utilisation and metadata overhead.

![Block Size Sweep](results/block_sizes.png)

### 3. CPU Swap Preemption and Prefix Sharing (heavy workload, 200 reqs)

| Variant | Total Steps | Avg Wait (steps) | Peak Running | Utilisation | Recomputed Waste | CPU Swap Ops | Prefix Blocks Reused |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paged (Recompute) | 4072 | 1549.5 | 19 | 93.7% | 5515 | 0 | 0 |
| Paged + CPU Swap | 3816 | 1248.1 | 18 | 91.6% | 0 | 386 | 0 |
| Swap + Prefix (64 tok) | 3655 | 363.3 | 23 | 95.6% | 0 | 399 | 2112 |

CPU swap removes all 5515 wasted recomputed tokens. Adding 64-token prefix sharing reuses 2112 physical blocks, raises peak concurrent requests to 23, and cuts average wait time from 1549.5 to 363.3 steps.

![Advanced Comparison Chart](results/advanced_comparison.png)

### 4. Real GPU Validation (`Qwen/Qwen3-8B` on NVIDIA RTX 4500 Ada 24 GB)

Model KV geometry: 36 layers, 8 KV heads (GQA), `head_dim = 128`, `bfloat16` (`144.0 KB/token`), `block_size = 8`.

- 3 concurrent requests (prompts: 25 / 27 / 24 tok, generated: 36 / 40 / 32 tok, `max_out`: 256 / 512 / 256):
  - Traditional worst-case reservation: `1100` tokens (`154.69 MB`)
  - Paged peak allocation: `192` tokens (`27.00 MB`) - **82.5% KV memory saved**
  - Physical block tables:
    - Request 0: `[0, 1, 2, 3, 13, 16, 19, 22]`
    - Request 1: `[4, 5, 6, 7, 12, 15, 18, 21, 23]`
    - Request 2: `[8, 9, 10, 11, 14, 17, 20]`
  - Output match vs. standard HuggingFace `DynamicCache`: exact match (`True`)
  - Peak GPU VRAM (model + pool): `15.43 GB`

![GPU Qwen3-8B Interleaved Blocks and Memory Reduction](results/figures/fig4_gpu_qwen3_blocks.png)

Additional live single-prompt streaming check (`"Explain in 20 sentences why operating systems use memory paging."`, `block_size = 8`, RTX 4500 Ada):
- At `max_out = 128`: generated 128 tokens across 20 blocks (`22.50 MB` paged vs `21.66 MB` traditional), exact match `True`.
- At `max_out = 512`: generated 404 tokens across 54 blocks (`60.75 MB` paged vs `75.66 MB` traditional), exact match `True`.

## Dashboard Screenshots

### Allocation Simulator Overview (50 requests, B = 4, Step 110, Req #13 selected)

![Dashboard Overview](results/demo_screenshots/shot1_annotated_overview.png)

### Block Size Trade-Off View (200 requests, B = 256, Step 240)

![Dashboard Block Size 256](results/demo_screenshots/shot2_annotated_block256.png)

### Prefix Sharing (Copy-on-Write) and CPU Swap Tab

![Dashboard Prefix Sharing and CPU Swap](results/demo_screenshots/shot3_annotated_advanced.png)

### GPU Validation Tab (`Qwen/Qwen3-8B`)

![Dashboard GPU Validation](results/demo_screenshots/shot4_annotated_gpu.png)

## Files

| File | Description |
| :--- | :--- |
| `workload.py` | Synthetic request generator (`small=10`, `medium=50`, `heavy=200`). |
| `traditional_cache.py` | `TraditionalAllocator` (first-fit contiguous allocation). |
| `paged_cache.py` | `PagedAllocator` (fixed-size blocks, page tables, `translate()`). |
| `simulator.py` | Shared FCFS serving loop driving both allocators. |
| `performance.py` | Summary metric calculations. |
| `advanced_cache.py` | `SharedPagedAllocator` (prefix sharing + CoW) and `simulate_with_swap`. |
| `experiments.py` | Runs benchmarks and saves CSVs/PNGs to `results/`. |
| `dashboard_server.py`, `live_dashboard.html` | HTTP server (`http://127.0.0.1:8502`) with live rulers, 2D grids, page tables, and streaming single/multi-user prompt lab. |
| `app.py` | Streamlit version of the dashboard. |
| `gpu_llm_demo.py` | Concurrent `Qwen/Qwen3-8B` (or offline random GQA) CUDA validation script. |
| `chat_paged.py` | Interactive terminal chat backed by `GPUPagedKVPool`. |
| `gpt2_demo.py` | Baseline offline/online GPT-2 verification script. |
| `test_cache.py`, `test_advanced.py` | 20 pytest unit and integration tests. |
| `Paged_KV_Cache_Report.docx` / `.pdf` | 9-page course project report. |
| `Paged_KV_Cache_Presentation.pptx` | Review slide deck (10 slides). |
| `DEMO_GUIDE.md`, `DEMO_WALKTHROUGH_AND_GUIDE.docx` / `.pdf` | Step-by-step demo guide with annotated screenshots. |
| `REPORT_AND_VIVA_GUIDE.md`, `PROJECT_OVERVIEW.md` | Short summary notes and viva Q&A. |

## Setup and Running

```bash
python -m venv venv
# Linux/macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate

pip install -r requirements.txt
```

On Windows, use `python` instead of `python3`.

```bash
python dashboard_server.py       # Start live dashboard at http://127.0.0.1:8502
python -m pytest -v              # Run all 20 tests
python experiments.py            # Regenerate CSVs and charts under results/
streamlit run app.py             # Launch Streamlit dashboard
```

Optional dashboard flags: `--port 8502`, `--no-browser`.

LLM demos:

```bash
python gpu_llm_demo.py --random  # offline random GQA check
python gpu_llm_demo.py           # Qwen/Qwen3-8B on CUDA (3 concurrent requests)
python chat_paged.py             # interactive terminal chat
python gpt2_demo.py --random     # offline GPT-2 check
```

## Limitations

- The discrete-step simulator does not model prefill compute time or PCIe swap transfer latency.
- `GPUPagedKVPool` gathers scattered physical blocks into HuggingFace `DynamicCache` before each forward pass to validate layout and exactness on `Qwen/Qwen3-8B`, instead of running a custom fused CUDA/Triton PagedAttention kernel.
- Multi-GPU scheduling (Data-Parallel KV-aware routing or Tensor Parallelism) is not implemented; the GPU demo targets a single CUDA device.

## References

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, ACM SOSP, 2023.
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS, 2022.
- Sheng et al., *FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU*, ICML, 2023.
- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*, NeurIPS, 2023.
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, NeurIPS, 2024.
