"""Runs every experiment and saves tables (CSV) and graphs (PNG) in results/."""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from advanced_cache import simulate_with_swap
from performance import compare, summarise
from workload import SCENARIOS, generate

os.makedirs("results", exist_ok=True)


def save_csv(name, rows):
    with open(f"results/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


rows = []
for scenario, n in SCENARIOS.items():
    for method, res in compare(generate(n)).items():
        rows.append({"Scenario": scenario, "Method": method, **summarise(res)})
        if scenario == "heavy":
            plt.plot([100 * x["used"] / 2048 for x in res["history"]], label=method)
save_csv("scenarios", rows)
plt.xlabel("Step"); plt.ylabel("Utilisation %"); plt.title("Heavy workload"); plt.legend()
plt.savefig("results/utilisation.png", dpi=150); plt.close()
for r in rows:
    print(f'{r["Scenario"]:7} {r["Method"]:12} util={r["Utilisation %"]:5} '
          f'avg_running={r["Running requests (avg)"]:5} peak={r["Running requests (peak)"]:3} '
          f'steps={r["Total steps"]:5} wait={r["Waiting steps (avg)"]:7} preempt={r["Preemptions"]}')

sweep = []
for bs in [1, 4, 16, 64, 256]:
    s = summarise(compare(generate(200), block_size=bs)["Paged"])
    sweep.append({"Block size": bs, **s})
    print(f'block={bs:3} util={s["Utilisation %"]} wasted={s["Wasted tokens (avg)"]} '
          f'steps={s["Total steps"]} preempt={s["Preemptions"]} table={s["Table entries (peak)"]}')
save_csv("block_sizes", sweep)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
labels = [str(r["Block size"]) for r in sweep]
for a, key in zip(ax, ["Wasted tokens (avg)", "Table entries (peak)"]):
    a.bar(labels, [r[key] for r in sweep]); a.set_title(key); a.set_xlabel("Block size")
plt.tight_layout(); plt.savefig("results/block_sizes.png", dpi=150); plt.close()

# Advanced comparison: Recompute vs CPU Swap vs CPU Swap + Prefix Sharing (Heavy, 200 reqs)
heavy_reqs = generate(200)
adv_variants = [
    ("Paged (Recompute)", simulate_with_swap(heavy_reqs, 2048, 4, mode="recompute", prefix_len=0)),
    ("Paged + CPU Swap", simulate_with_swap(heavy_reqs, 2048, 4, mode="swap", prefix_len=0)),
    ("Swap + Prefix(64)", simulate_with_swap(heavy_reqs, 2048, 4, mode="swap", prefix_len=64)),
]
adv_rows = [
    {
        "Variant": name,
        "Total steps": r["steps"],
        "Avg wait (steps)": r["avg_wait"],
        "Peak running": r["peak_running"],
        "Utilisation %": r["avg_util"],
        "Preemptions": r["preemptions"],
        "Recomputed tokens": r["recomputed_tokens"],
        "Swap ops": r["swap_outs"],
        "Prefix blocks reused": r["prefix_block_hits"],
    }
    for name, r in adv_variants
]
save_csv("advanced_comparison", adv_rows)
print("\nAdvanced comparison (heavy, 200 reqs):")
for r in adv_rows:
    print(r)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
v_labels = [r["Variant"] for r in adv_rows]
ax[0].bar(v_labels, [r["Total steps"] for r in adv_rows])
ax[0].set_title("Total Steps (Lower is Better)")
ax[0].tick_params(axis="x", rotation=15)
ax[1].bar(v_labels, [r["Avg wait (steps)"] for r in adv_rows])
ax[1].set_title("Avg Waiting Steps (Lower is Better)")
ax[1].tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.savefig("results/advanced_comparison.png", dpi=150); plt.close()
