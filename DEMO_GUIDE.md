# Paged KV-Cache Memory Allocator — Project & Live Dashboard Walkthrough Guide

> **Step-by-step project explanation, professor demo script, annotated dashboard reference, and parameter-sensitivity manual.**  
> Works identically on the Linux laptop replica (`python3 dashboard_server.py`) and the Windows CUDA workstation (`python dashboard_server.py` on **NVIDIA RTX 4500 Ada 24 GB**, `Qwen/Qwen3-8B`).

---

## 1. The Whole Project in Plain English (and Technically)

### Plain-English Analogy
When an LLM generates text word by word, it caches each conversation's intermediate Key/Value attention state (**KV-Cache**) so it does not recompute earlier tokens on every new output token. The memory challenge is that the final reply length is **unknown in advance**:

* **Traditional Contiguous Reservation (`TraditionalAllocator`):** Reserves one unbroken region sized for the worst-case limit (`req.reservation = prompt + max_out`). If a user asks for `max_out = 512` but finishes in `30` tokens, the unused slots stay locked until completion (**internal fragmentation**, `53.3%–54.2%` across benchmarks). When requests finish out of order, empty memory breaks into small unusable holes (**external fragmentation**, `17.8%–31.1%`).
* **Paged Block Allocation (`PagedAllocator`):** Splits KV memory into fixed-size pages (`block_size = B`, e.g., `4` or `8` tokens). Each request acquires blocks lazily as tokens arrive (`grow()`), storing block IDs in a per-request **Page Table** (`tables[rid]`). Physical blocks can live anywhere in VRAM and are stitched seamlessly using:

```text
physical_slot = tables[rid][position // B] * B + (position % B)
```

External fragmentation becomes **0.0%**, internal tail waste is bounded to `< B` tokens per active user, and under full memory pressure **CPU Swap Preemption** (`simulate_with_swap`) + **Automatic Prefix Sharing / Copy-on-Write** (`SharedPagedAllocator`) eliminate wasted recomputation (`5,515 -> 0` tokens) while reusing shared system prompts (`ref_count > 1`).

### Core Results Snapshot

| Benchmark / Hardware Run | Utilisation % | Wasted (Avg) | Ext. Frag % | Avg Wait / Outcome |
| --- | ---: | ---: | ---: | --- |
| Medium (`50` reqs) — Traditional | `34.7%` | `826.8 tok (103.4 MB)` | `31.1%` | `1,173.3 steps` |
| Medium (`50` reqs) — Paged (`B=4`) | `79.5%` | `10.9 tok (1.4 MB)` | `0.0%` | `296.1 steps` |
| Heavy (`200` reqs) — Traditional | `35.5%` | `831.7 tok (104.0 MB)` | `29.8%` | `4,482.2 steps` |
| Heavy (`200` reqs) — Paged (`B=4`) | `93.7%` | `13.8 tok (1.7 MB)` | `0.0%` | `1,549.5 steps` |
| Heavy + CPU Swap + Prefix (`64`) | `95.6%` | `0 recomputed` | `0.0%` | `363.3 steps` (`2,112` blocks reused) |
| **RTX 4500 Ada (`Qwen/Qwen3-8B`)** | **`82.5% VRAM saved`** | `154.69 MB -> 27.00 MB` | **`0.0%`** | **`100% Exact Match`** (`3` concurrent reqs) |

---

## 2. How to Launch & Present to the Professor (6-Minute Demo Flow)

Start the dashboard server and open `http://127.0.0.1:8502`:

```bash
python dashboard_server.py       # Windows CUDA workstation
python3 dashboard_server.py      # Linux laptop replica
```

Quick direct presets:
* Overview at Step 110 (`Req #13` spotlighted): `http://127.0.0.1:8502/?n=50&capacity=2048&block=4&step=110&select=13`
* Oversized Block Trade-off (`B=256`): `http://127.0.0.1:8502/?n=200&capacity=2048&block=256&step=240`
* Prefix Sharing & CPU Swap Tab: `http://127.0.0.1:8502/?tab=adv&n=200&capacity=2048&block=4&prefix_len=64`
* Real GPU Validation Tab: `http://127.0.0.1:8502/?tab=gpu`

### Presentation Steps
1. **0:00–1:00 — Traditional Waste vs. Paged Packing:** Open `Allocation Simulator` (`50` reqs, `B=4`, Step `110`). Point out Traditional holds only `3` active users at `34.5% Used` / `50.1% Ext. Frag` / `706 Wasted`, while Paged packs `9` users at `92.6% Used` / `0.0% Ext. Frag` / `8 Wasted`.
2. **1:00–2:00 — Live Execution & Preemption:** Hit `Play` or `->` Step. Point out block flash animations in Paged Matrix and the event stream (`[Step 104] Admitted Req #21 ... Preempted Req #21 (pool full)`).
3. **2:00–3:00 — Proof of Address Translation:** Click `Req #13` (`243 tokens across 61 blocks`), scrub `Token p=242`, read `tables[13][242 // 4] x 4 + (242 mod 4) = Blk 286 x 4 + 2 = Slot 1146`, and show the amber box in Paged Matrix.
4. **3:00–4:00 — Block-Size Trade-off (`B=4` vs `B=256`):** Switch to `200` reqs and `Block = 256` to show Paged utilisation drop to `58.9%` (`842` wasted tail slots), then revert to `Block = 4` (`93.7%`).
5. **4:00–5:00 — Prefix Sharing & CPU Swap:** Switch to Tab 2 (`Prefix Sharing & CPU Swap`), use inline `Workload = 200` + `Prefix = 64` + `Refresh Table` to highlight `5,515 -> 0` recomputed tokens and wait latency dropping `1549.5 -> 363.3` steps with `2,112` reused prefix blocks.
6. **5:00–6:00 — Live Streaming GPU & Multi-User Prompt Lab:** Switch to Tab 3 (`GPU Validation`), highlight `154.69 MB -> 27.00 MB` (`82.5%` saved) and `100% Exact Match`. Then use the **Multi-User Prompt & Resource Allocation Lab** directly below: set `N = 1` to stream a custom prompt token-by-token (expanding cleanly up to `Max Out = 512`), set `N = 5` to stream 5 concurrent user boxes simultaneously, or enter `N > 10` (e.g., `25` or `50`) to auto-generate workloads and scrub resource contention.

---

## 3. Annotated Dashboard Screens & Individual Element Guide

### 3.1 Allocation Simulator Overview (`Workload=50`, `Block=4`, `Step=110`, `Req #13`)

![Allocation Simulator Overview](results/demo_screenshots/shot1_annotated_overview.png)

| # | UI Element | What It Shows Live | What to Explain |
| :---: | --- | --- | --- |
| **1** | Navigation Tabs | `Allocation Simulator`, `Prefix Sharing & CPU Swap`, `GPU Validation (Qwen3-8B)` | Organises core mechanics, system optimisations, and real CUDA verification. |
| **2** | Playback & Scrubber | `Play`, `<-`, `->`, `Reset`, speed (`3x`), step slider (`Step 110 / 2719`) | Freeze exact fragmentation moments or advance token-by-token. |
| **3** | Traditional Linear Ruler | Colored = real tokens; hatched grey = reserved empty waste; white = trapped gaps | 3 users hold 1,413 slots, locking 706 empty slots while 45 users wait in queue. |
| **4** | Paged Linear Ruler | Compact edge-to-edge 4-slot blocks | 9 users packed cleanly (`92.6% Used`, `8 Wasted`, `0.0% Ext. Frag`). |
| **5** | Traditional 2D Matrix | Full 2,048-slot grid (dark = free, grey = tail waste, colour = active) | Shows why trapped free gaps cannot fit contiguous reservations. |
| **6** | Live Utilisation Chart | Rolling Traditional (red) vs. Paged (teal) real-token % curve | Shows immediate widening gap (`~93%` vs `~34%`). |
| **7** | Runtime Status Badge | Host Python & CUDA device detection badge | Automatically identifies Laptop Replica vs. RTX 4500 Ada CUDA PC. |
| **8** | View Mode & Controls | `Both Views / Memory Ruler / Block Matrix`, `Workload`, `Capacity`, `Block`, `Seed` | Lets you run live sensitivity checks on demand. |
| **9** | Live Inline Counters | `Used %`, `Wasted`, `Ext. Frag %`, `Active / Queue`, `Finished` | Summarises allocator health numerically at every step. |
| **10** | Paged Matrix & Spotlight | Non-contiguous block matrix + amber highlight box for `Token p` | Shows `Req #13` blocks highlighted and pinpoints `Slot 1146`. |
| **11** | Interactive Page Tables | Clickable active request pills with physical block lists | Click any request to isolate its physical blocks visually. |
| **12** | Token Address Translator | Live slider computing `slot = tables[rid][p//B]*B + p%B` | Proves non-contiguous addressing deterministically (`Blk 286 x 4 + 2 = 1146`). |
| **13** | Step Event Stream | Live admit / block allocate / preemption event feed | Makes dynamic pool preemption observable in real time. |

---

### 3.2 Effect of Changing Controls (`Workload=200`, `Block=256`, `Step=240`)

![Effect of Block Size 256](results/demo_screenshots/shot2_annotated_block256.png)

| # | UI Element | Effect Observed When Changed | Engineering Explanation |
| :---: | --- | --- | --- |
| **1** | Changed Controls | `Workload = 200 requests`, `Block = 256` | Immediately re-runs the full simulation with coarse 256-slot blocks. |
| **2** | Traditional Bottleneck | `120` users queued, `1018` wasted slots (`9.0%` ext. frag) | Heavy load starves the Traditional contiguous queue (`4` active users). |
| **3** | Large Block Tail Waste | Hatched grey waste expands inside Paged (`842` wasted slots) | Each active user wastes up to `B - 1 = 255` slots in its final block. |
| **4** | Utilisation Drops | Paged Used % falls from `~93%` (`B=4`) to `58.9%` (`Step 240`) | Proves oversized blocks sacrifice Paged efficiency via internal waste. |
| **5** | 2D Matrix Tail Bands | Large grey waste strips appear in Paged Matrix | Mirrors Traditional internal waste when blocks are too big. |
| **6** | Compact Page Tables | Requests need only `1–2` block IDs (`Req #50 -> [5, 3]`) | Shows the classic OS paging trade-off: metadata size vs. internal waste. |

---

### 3.3 Prefix Sharing (Copy-on-Write) & CPU Swap Preemption Tab

![Prefix Sharing and CPU Swap](results/demo_screenshots/shot3_annotated_advanced.png)

| # | UI Element | Measured Value Shown | Explanation |
| :---: | --- | --- | --- |
| **1** | Shared Prompt Length | `64 tokens` + `Refresh Table` | Simulates shared chatbot system prompts across all 200 arrivals. |
| **2** | Baseline (Recompute) | `4072 steps \| 1549.5 wait \| 5515 recomputed` | Evicting victims discards KV progress, wasting `5,515` generated tokens. |
| **3** | CPU Swap + Prefix (`64`) | `3655 steps \| 363.3 wait \| 95.6% util \| 0 recompute` | Eliminates recomputation waste and cuts wait time nearly `4.3x`. |
| **4** | `2,112` Prefix Blocks Reused | Shared blocks pinned once (`ref_count > 1`) | Saves duplicate prompt memory across 200 users via Copy-on-Write. |
| **5** | Concept Cards | Plain-English Prefix & CPU Swap cards | Provides clean viva talking points directly on screen. |

---

### 3.4 Real GPU Validation Tab (`Qwen/Qwen3-8B` on RTX 4500 Ada 24 GB)

![Real GPU Validation](results/demo_screenshots/shot4_annotated_gpu.png)

| # | UI Element | Verified Hardware Reading | Explanation |
| :---: | --- | --- | --- |
| **1** | GPU Run Trigger | `Run Live on CUDA GPU` (or `Load Verified Data` on CPU laptop) | Benchmarks real `Qwen/Qwen3-8B` (`BFloat16`, `GQA 36 layers x 8 KV heads`). |
| **2** | Traditional GPU Cost | `154.69 MB (1100 tok)` | Upfront worst-case reservation across 3 concurrent user limits. |
| **3** | Paged GPU Cost | `27.00 MB (192 tok)` (**`82.5%` VRAM saved**) | Dynamically allocates only 24 blocks (`B=8`) as tokens generate. |
| **4** | `100% Exact Match` | Exact parity vs. unpaged HuggingFace `DynamicCache` | Zero accuracy compromise — attention values are bit-identical. |
| **5** | Interleaved GPU Blocks | `Req 0: [0..3,13,16,19,22]`, `Req 1: [4..7,12,15,18,21,23]` | Concurrent decode requests safely interleave non-contiguous VRAM blocks. |

---

## 4. Parameter Sensitivity Quick Reference

| Control Changed | What Happens to Performance Metrics |
| --- | --- |
| **Increase `Block Size` (`4 -> 64 -> 256`)** | Internal frag rises (`0.7% -> 13.0% -> 36.3%`); Heavy utilisation drops (`93.7% -> 83.5% -> 62.3%`); peak table entries fall (`512 -> 32 -> 8`). |
| **Decrease `Block Size` (`4 -> 1`)** | Tail waste becomes `0.0%` (`94.4%` util), but table entries jump `4x` (`512 -> 2,048`) adding lookup overhead. |
| **Increase `Workload` (`10 -> 50 -> 200`)** | Traditional external frag (`17.8% -> 31.1%`) blocks up to `4,035` steps; Paged improves utilisation (`70.7% -> 93.7%`) with `0.0%` external frag. |
| **Decrease `Capacity`** | Increases preemption frequency (`running.pop()`), testing CPU swap / recomputation recovery under tight VRAM. |
| **Increase `Shared Prefix Length` (`0 -> 64`)** | Reuses up to `2,112` prefix blocks, raising peak concurrency (`18 -> 23`) and reducing avg wait (`1,248.1 -> 363.3` steps). |
