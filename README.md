# Paged KV-Cache Allocation for LLM Serving

Course project by **Team 2** (Manasa B Vasare, Renuka Kagadal, Aditya Gavimath).

This repository implements and compares traditional contiguous KV-cache reservation against fixed-size paged block allocation (following the idea of PagedAttention / vLLM, Kwon et al., SOSP 2023). It includes a discrete-step serving simulator, Copy-on-Write prefix sharing, CPU swap preemption, a live browser dashboard, and a PyTorch CUDA demo tested on `Qwen/Qwen3-8B`.

## Background

During autoregressive decoding, an LLM stores Key (K) and Value (V) tensors for past tokens in GPU VRAM so they do not have to be recomputed on every step. Because the final output length is not known when a request arrives, traditional allocators reserve one contiguous slice sized for `prompt + max_out`. If generation finishes early, the unused space stays locked (internal fragmentation), and freeing requests out of order leaves unusable gaps between active slices (external fragmentation).

In `PagedAllocator`, the KV pool is split into fixed-size blocks of `B` tokens. Each request starts with `ceil(prompt / B)` blocks, allocates one extra block only when its last block fills up, and tracks its physical blocks through a page table:

```text
physical_slot = tables[rid][position // B] * B + (position % B)
```

External fragmentation drops to `0.0%`, and unused tail space per active request is limited to fewer than `B` slots.

## Main Results

### Simulation (capacity = 2048 tokens, block size B = 4, seed = 42)

| Workload | Method | Utilisation | Internal Frag | External Frag | Total Steps | Avg Wait (steps) | Peak Running |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small (10 reqs) | Traditional | 33.5% | 54.2% | 17.8% | 856 | 352.2 | 4 |
| Small (10 reqs) | Paged (B=4) | 70.7% | 0.5% | 0.0% | 406 | 0.0 | 10 |
| Medium (50 reqs) | Traditional | 34.7% | 53.8% | 31.1% | 2720 | 1173.3 | 5 |
| Medium (50 reqs) | Paged (B=4) | 79.5% | 0.7% | 0.0% | 1266 | 296.1 | 16 |
| Heavy (200 reqs) | Traditional | 35.5% | 53.3% | 29.8% | 9837 | 4482.2 | 6 |
| Heavy (200 reqs) | Paged (B=4) | 93.7% | 0.7% | 0.0% | 4072 | 1549.5 | 19 |

### CPU Swap and Prefix Sharing (heavy workload, 200 reqs)

| Variant | Total Steps | Avg Wait | Peak Running | Utilisation | Recomputed Waste | Prefix Blocks Reused |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paged (Recompute) | 4072 | 1549.5 | 19 | 93.7% | 5515 | 0 |
| Paged + CPU Swap | 3816 | 1248.1 | 18 | 91.6% | 0 | 0 |
| Swap + Prefix (64 tok) | 3655 | 363.3 | 23 | 95.6% | 0 | 2112 |

### Block Size Sweep (heavy workload, 200 reqs)

| Block Size | Utilisation | Avg Wasted Tokens | Total Steps | Peak Table Entries |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 94.4% | 0.0 | 4107 | 2048 |
| 4 | 93.7% | 13.8 | 4072 | 512 |
| 16 | 91.6% | 67.0 | 4153 | 128 |
| 64 | 83.5% | 254.6 | 4575 | 32 |
| 256 | 62.3% | 727.1 | 5992 | 8 |

### Hardware Check (`Qwen/Qwen3-8B`, RTX 4500 Ada 24 GB, bfloat16, B = 8)

- KV size per token: `144.0 KB` (36 layers, 8 KV heads, `head_dim = 128`, GQA)
- 3 concurrent requests (`max_out` 256 / 512 / 256):
  - Traditional worst-case reservation: `1100` tokens (`154.69 MB`)
  - Paged peak allocation: `192` tokens (`27.00 MB`), **82.5% KV memory saved**
  - Token-for-token parity against standard HuggingFace `DynamicCache`: exact match (`True`)
  - Peak GPU VRAM (model + pool): `15.43 GB`

## Files

- `workload.py` - synthetic request generator (`small=10`, `medium=50`, `heavy=200`).
- `traditional_cache.py` - `TraditionalAllocator` (first-fit contiguous allocation).
- `paged_cache.py` - `PagedAllocator` (fixed-size blocks, page tables, `translate()`).
- `simulator.py` - shared FCFS serving loop driving both allocators.
- `performance.py` - summary metric calculations.
- `advanced_cache.py` - `SharedPagedAllocator` (prefix sharing with Copy-on-Write) and `simulate_with_swap`.
- `experiments.py` - runs the sweeps and saves CSVs and plots under `results/`.
- `dashboard_server.py` and `live_dashboard.html` - local HTTP server (`http://127.0.0.1:8502`) with live memory rulers, 2D block grids, page-table address inspector, prefix/swap comparison, and streaming single/multi-user prompt lab (`N = 1..10` custom prompts, `N > 10` auto-generated workload).
- `app.py` - Streamlit version of the dashboard.
- `gpu_llm_demo.py` - concurrent `Qwen/Qwen3-8B` (or offline random GQA) CUDA demo.
- `chat_paged.py` - terminal chat backed by `GPUPagedKVPool`.
- `gpt2_demo.py` - smaller GPT-2 baseline verification script.
- `test_cache.py` and `test_advanced.py` - 20 pytest unit and integration tests.
- `Paged_KV_Cache_Report.docx` / `.pdf` - course project report (9 pages).
- `Paged_KV_Cache_Presentation.pptx` - review slide deck.
- `DEMO_GUIDE.md`, `DEMO_WALKTHROUGH_AND_GUIDE.docx` / `.pdf`, `results/demo_screenshots/` - demo guide with annotated dashboard screenshots.
- `REPORT_AND_VIVA_GUIDE.md` and `PROJECT_OVERVIEW.md` - short notes and viva Q&A.

## Setup

```bash
python -m venv venv
# Linux/macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate

pip install -r requirements.txt
```

Note: on Windows use `python` instead of `python3`.

## Running

Start the live dashboard (runs on both CPU-only laptops and CUDA GPUs):

```bash
python dashboard_server.py
```

Open `http://127.0.0.1:8502`. Optional flags: `--port 8502`, `--no-browser`.

Run tests, benchmarks, and Streamlit UI:

```bash
python -m pytest -v
python experiments.py
streamlit run app.py
```

Run LLM scripts:

```bash
python gpu_llm_demo.py --random   # offline random GQA test
python gpu_llm_demo.py            # Qwen/Qwen3-8B on CUDA (3 concurrent requests)
python chat_paged.py              # interactive terminal chat
python gpt2_demo.py --random      # offline GPT-2 check
```

## Notes and Limitations

- The simulator models discrete decode steps and does not include prefill compute time or PCIe transfer latency.
- `GPUPagedKVPool` gathers scattered physical blocks into HuggingFace `DynamicCache` before each forward pass to validate layout and exactness on `Qwen/Qwen3-8B`, rather than calling a custom fused CUDA/Triton PagedAttention kernel.

## References

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, ACM SOSP, 2023.
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS, 2022.
- Sheng et al., *FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU*, ICML, 2023.
- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*, NeurIPS, 2023.
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, NeurIPS, 2024.
