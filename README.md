# Paged KV-Cache Allocation for Memory-Efficient LLM Serving

**Team 2:** Manasa B Vasare, Renuka Kagadal, Aditya Gavimath

An OS-inspired **Paged KV-Cache** simulator and GPU proof-of-concept comparing traditional contiguous KV-cache reservation against fixed-size paged block allocation (inspired by vLLM / PagedAttention), extended with **Automatic Prefix Caching + Copy-on-Write**, **CPU Swap Preemption**, and a **CUDA Grouped-Query Attention (GQA) demo using `Qwen/Qwen3-8B`**.

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| `workload.py` | Generates synthetic LLM serving workloads (`small=10`, `medium=50`, `heavy=200`). |
| `traditional_cache.py` | `TraditionalAllocator`: contiguous `prompt + max_out` reservation using first-fit. |
| `paged_cache.py` | `PagedAllocator`: fixed-size block paging with per-request block tables and `translate()`. |
| `simulator.py` | Step-by-step serving loop (`simulate`) driving both allocators fairly. |
| `performance.py` | Computes utilisation, internal/external fragmentation, wait times, and wasted MB. |
| `advanced_cache.py` | `SharedPagedAllocator` (prefix sharing + Copy-on-Write) and `simulate_with_swap` (CPU RAM swap preemption). |
| `experiments.py` | Generates CSV tables and PNG charts in `results/`. |
| `dashboard_server.py` + `live_dashboard.html` | **Zero-dependency real-time streaming visualizer** (`http://127.0.0.1:8502`) with Allocation Simulator, Prefix Sharing & CPU Swap controls, and Multi-User Streaming Prompt & Auto-Workload Lab (`N=1..10` custom, `N>10` auto-generated). |
| `DEMO_GUIDE.md` / `DEMO_WALKTHROUGH_AND_GUIDE.docx` (`.pdf`) | Complete project overview, 6-minute presentation script, 4 annotated UI screenshots (`results/demo_screenshots/`), and parameter-sensitivity manual. |
| `app.py` | 3-tab Streamlit dashboard (Simulator, Prefix Sharing & CPU Swap, GPU LLM Status). |
| `Paged_KV_Cache_Report.docx` / `.pdf` | Standard academic report covering Review 1 & Review 2 deliverables. |
| `Paged_KV_Cache_Presentation.pptx` | Presentation deck for project review. |
| `gpt2_demo.py` | Baseline GPT-2 paged KV-cache correctness check. |
| `gpu_llm_demo.py` | CUDA + GQA multi-request concurrent `Qwen/Qwen3-8B` demo comparing paged vs. contiguous VRAM. |
| `chat_paged.py` | Interactive terminal Q&A powered by `Qwen/Qwen3-8B` and `GPUPagedKVPool`. |
| `test_cache.py` | 10 baseline unit tests for traditional & paged allocators. |
| `test_advanced.py` | 10 unit & integration tests for prefix sharing, Copy-on-Write, CPU swap, GQA shapes, dashboard traces, max_out scaling, and NDJSON streaming. |
| `REPORT_AND_VIVA_GUIDE.md` | Complete project report outline, verified results, and viva Q&A notes. |

---

## Setup & Commands

```bash
python -m venv venv
# Linux/macOS: source venv/bin/activate
# Windows:     venv\Scripts\activate
pip install -r requirements.txt
```

### Run Tests, Live Dashboard & Experiments
```bash
python dashboard_server.py      # Launches live animated HTML5 visualizer (works everywhere, zero extra installs)
pytest -v                       # Runs all 20 unit tests (baseline + advanced + streaming/batch dashboard)
python experiments.py           # Saves CSVs & PNG charts in results/
streamlit run app.py            # Launches the interactive 3-tab Streamlit dashboard
```

### Run LLM Demos
```bash
python gpu_llm_demo.py --random # Instant offline CUDA/CPU GQA check
python gpu_llm_demo.py          # 3 concurrent Qwen/Qwen3-8B requests on GPU
python chat_paged.py            # Interactive Qwen/Qwen3-8B Q&A using Paged KV Cache
python gpt2_demo.py --random    # Baseline offline GPT-2 check
```
