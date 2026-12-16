"""Dashboard: streamlit run app.py"""
import subprocess
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.colors import ListedColormap
from advanced_cache import simulate_with_swap
from performance import compare, summarise
from workload import generate

st.set_page_config(page_title="Paged KV-Cache", layout="wide")
st.title("Paged KV-Cache Allocation Simulator")

tab_sim, tab_adv, tab_gpu = st.tabs([
    "Allocator Simulator",
    "Advanced: Prefix Sharing & CPU Swap",
    "GPU LLM Status (Qwen3-8B)",
])

with tab_sim:
    n = st.sidebar.slider("Number of requests", 5, 200, 50)
    capacity = st.sidebar.slider("Memory (tokens)", 1024, 8192, 2048, step=256)
    block = st.sidebar.select_slider("Block size", [1, 4, 16, 64, 256], value=4)
    seed = st.sidebar.number_input("Random seed", value=42)
    results = compare(generate(n, int(seed)), capacity, block, record_maps=True)
    table = {m: summarise(r) for m, r in results.items()}
    st.subheader("Summary")
    st.table({"Metric": list(table["Paged"]),
              **{m: [str(v) for v in s.values()] for m, s in table.items()}})
    st.subheader("Memory map (dark = free, grey = allocated but unused, colour = used)")
    last = max(r["steps"] for r in results.values()) - 1
    step = st.slider("Step", 0, last, min(100, last))
    colors = ["#222222", "#bbbbbb"] + [plt.cm.tab20(i) for i in range(20)]
    for method, res in results.items():
        cells = res["maps"][step] if step < res["steps"] else [0] * capacity
        shown = np.array([c if c < 2 else 2 + (c - 2) % 20 for c in cells])
        shown = np.pad(shown, (0, -len(shown) % 128)).reshape(-1, 128)
        fig, ax = plt.subplots(figsize=(12, 0.15 * shown.shape[0] + 0.5))
        ax.imshow(shown, cmap=ListedColormap(colors), vmin=0, vmax=21,
                  aspect="auto", interpolation="nearest")
        ax.set_title(method); ax.axis("off")
        st.pyplot(fig); plt.close(fig)
    st.subheader("Utilisation over time (%)")
    st.line_chart({m: [100 * x["used"] / capacity for x in r["history"]] +
                      [0.0] * (last + 1 - r["steps"]) for m, r in results.items()})
    st.subheader("Running requests over time")
    st.line_chart({m: [x["running"] for x in r["history"]] +
                      [0] * (last + 1 - r["steps"]) for m, r in results.items()})
    st.subheader("Wasted tokens over time")
    st.line_chart({m: [x["allocated"] - x["used"] for x in r["history"]] +
                      [0] * (last + 1 - r["steps"]) for m, r in results.items()})

with tab_adv:
    st.subheader("Preemption Policy: Recompute vs. CPU RAM Swap + Prefix Sharing")
    c1, c2, c3 = st.columns(3)
    adv_n = c1.slider("Requests (advanced)", 50, 200, 200)
    adv_cap = c2.slider("GPU KV Capacity (tokens)", 1024, 4096, 2048, step=256)
    prefix_len = c3.select_slider("Shared system prompt (tokens)", [0, 16, 32, 64], value=32)

    reqs_adv = generate(adv_n, int(seed))
    res_recompute = simulate_with_swap(reqs_adv, adv_cap, block, mode="recompute", prefix_len=0)
    res_swap = simulate_with_swap(reqs_adv, adv_cap, block, mode="swap", prefix_len=0)
    res_swap_prefix = simulate_with_swap(reqs_adv, adv_cap, block, mode="swap", prefix_len=prefix_len)

    adv_rows = [
        ("Paged (Recompute)", res_recompute),
        ("Paged + CPU Swap", res_swap),
        (f"Paged + Swap + Prefix({prefix_len})", res_swap_prefix),
    ]
    st.table({
        "Variant": [name for name, _ in adv_rows],
        "Total steps": [r["steps"] for _, r in adv_rows],
        "Avg wait (steps)": [r["avg_wait"] for _, r in adv_rows],
        "Peak running": [r["peak_running"] for _, r in adv_rows],
        "Utilisation %": [r["avg_util"] for _, r in adv_rows],
        "Preemptions": [r["preemptions"] for _, r in adv_rows],
        "Recomputed tokens wasted": [r["recomputed_tokens"] for _, r in adv_rows],
        "Swap outs / ins": [r["swap_outs"] for _, r in adv_rows],
        "Prefix blocks reused": [r["prefix_block_hits"] for _, r in adv_rows],
    })
    max_s = max(r["steps"] for _, r in adv_rows)
    st.subheader("Active & Swapped Requests Over Time (CPU Swap)")
    st.line_chart({
        "Running (GPU)": [x["running"] for x in res_swap_prefix["history"]] + [0] * (max_s - res_swap_prefix["steps"]),
        "Swapped (CPU RAM)": [x["swapped"] for x in res_swap_prefix["history"]] + [0] * (max_s - res_swap_prefix["steps"]),
    })

with tab_gpu:
    st.subheader("RTX 4500 Ada GPU & Live Qwen/Qwen3-8B Demo")
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True, timeout=3,
        ).strip()
        st.success(f"GPU Detected: {smi}")
    except Exception:
        st.info("No NVIDIA GPU detected on this host.")

    st.code(
        "python gpu_llm_demo.py    # 3 concurrent Qwen/Qwen3-8B requests on CUDA\n"
        "python chat_paged.py      # Interactive Qwen/Qwen3-8B Q&A with Paged KV Cache",
        language="bash",
    )
    if st.button("Run 3-Request Paged GPU Demo (Qwen/Qwen3-8B)"):
        with st.spinner("Running gpu_llm_demo.py on GPU..."):
            out = subprocess.check_output([sys.executable, "gpu_llm_demo.py"], text=True, stderr=subprocess.STDOUT)
        st.text(out)
