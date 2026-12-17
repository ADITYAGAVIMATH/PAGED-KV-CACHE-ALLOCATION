"""Tests for SharedPagedAllocator (Prefix Sharing + CoW), CPU Swap, Dashboard, and GQA shapes."""
import pytest
from advanced_cache import SharedPagedAllocator, simulate_with_swap
from dashboard_server import rle_encode, run_trace
from paged_cache import PagedAllocator
from workload import Request, generate


def req(rid, prompt, max_out=32, out=16):
    return Request(rid, 0, prompt, max_out, out)


def test_prefix_sharing_reuses_physical_blocks():
    a = SharedPagedAllocator(64, block_size=4)
    assert a.admit(req(0, 10), prefix_key="sys", prefix_len=8)
    assert a.admit(req(1, 10), prefix_key="sys", prefix_len=8)
    # First 2 blocks (8 tokens) are shared; each request gets 1 private tail block
    assert a.tables[0][:2] == a.tables[1][:2]
    assert a.tables[0][2] != a.tables[1][2]
    assert a.logical_blocks_used() == 6
    assert a.physical_blocks_used() == 4
    assert a.prefix_hits == 2

    a.free(0)
    # Shared prefix blocks remain alive for request 1
    assert all(a.ref_count[b] >= 1 for b in a.tables[1])
    a.free(1)
    a.release_prefix_cache()
    assert sorted(a.free_blocks) == list(range(a.n_blocks))


def test_copy_on_write_fork_isolates_writes():
    a = SharedPagedAllocator(64, block_size=4)
    assert a.admit(req(0, 6))  # 2 blocks, last block has 2/4 used
    a.fork(0, 1)
    assert a.tables[0] == a.tables[1]
    shared_tail = a.tables[0][-1]
    assert a.ref_count[shared_tail] == 2

    assert a.grow(1)  # Triggers CoW on partial shared tail block
    assert a.cow_copies == 1
    assert a.tables[1][-1] != shared_tail
    assert a.ref_count[shared_tail] == 1
    assert a.ref_count[a.tables[1][-1]] == 1

    a.free(0); a.free(1)
    assert sorted(a.free_blocks) == list(range(a.n_blocks))


def test_swap_preemption_avoids_recomputation_and_leaks():
    reqs = generate(200, seed=42)
    recompute = simulate_with_swap(reqs, capacity=2048, block_size=4, mode="recompute")
    swap = simulate_with_swap(reqs, capacity=2048, block_size=4, mode="swap")

    assert recompute["completed"] == 200
    assert swap["completed"] == 200
    assert recompute["free_blocks_end"] == recompute["n_blocks"]
    assert swap["free_blocks_end"] == swap["n_blocks"]
    assert recompute["recomputed_tokens"] > 0
    assert swap["recomputed_tokens"] == 0
    assert swap["swap_outs"] == swap["swap_ins"] > 0
    assert swap["steps"] < recompute["steps"]


def test_prefix_sharing_improves_throughput_and_wait():
    reqs = generate(200, seed=42)
    no_prefix = simulate_with_swap(reqs, capacity=1024, block_size=8, mode="swap", prefix_len=0)
    with_prefix = simulate_with_swap(reqs, capacity=1024, block_size=8, mode="swap", prefix_len=32)

    assert with_prefix["completed"] == 200
    assert with_prefix["free_blocks_end"] == with_prefix["n_blocks"]
    assert with_prefix["prefix_block_hits"] > 0
    assert with_prefix["steps"] < no_prefix["steps"]
    assert with_prefix["avg_wait"] < no_prefix["avg_wait"]
    assert with_prefix["peak_running"] >= no_prefix["peak_running"]


def test_kv_shape_from_config_handles_gpt2_and_gqa():
    pytest.importorskip("transformers")
    from gpu_llm_demo import kv_shape_from_config
    from transformers import GPT2Config, Qwen3Config
    g = GPT2Config(n_layer=2, n_head=4, n_embd=64)
    assert kv_shape_from_config(g) == (2, 4, 16)
    q = Qwen3Config(num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128)
    assert kv_shape_from_config(q) == (36, 8, 128)


def test_dashboard_rle_roundtrip_and_trace():
    reqs = generate(10, seed=42)
    trace = run_trace(reqs, PagedAllocator(2048, 4))
    assert trace["summary"]["Completed"] == 10
    assert trace["total_requests"] == 10
    assert len(trace["maps"]) == trace["steps"]
    assert trace["frames"][-1]["completed"] == 10
    assert any(f["narrator"] and f["active_reqs"] for f in trace["frames"])
    for step_rle in trace["maps"]:
        decoded_len = sum(step_rle[1::2])
        assert decoded_len == 2048


def test_prompt_compare_metrics_and_blocks():
    from dashboard_server import run_prompt_compare
    res = run_prompt_compare(
        "Explain how memory paging helps GPU serving.",
        max_out=256,
        block_size=8,
        allow_cuda=False,
    )
    assert res["ok"] is True
    assert res["exact_match"] is True
    assert res["trad_reserved_tokens"] == res["prompt_len"] + 256
    assert res["paged_allocated_tokens"] == len(res["blocks"]) * 8
    assert res["paged_wasted_tokens"] < 8
    assert res["saved_pct"] > 50.0
    assert len(res["tokens"]) == res["used_tokens"]


def test_batch_compare_custom_and_auto_workload():
    from dashboard_server import run_batch_compare
    five = run_batch_compare(
        prompts=["Q0 paging?", "Q1 KV cache?", "Q2 GQA?", "Q3 CoW?", "Q4 swap?"],
        num_requests=5,
        max_outs=[256, 512, 256, 512, 256],
        capacity=1024,
        block_size=8,
        allow_cuda=False,
    )
    assert five["ok"] is True
    assert five["auto_mode"] is False
    assert len(five["requests"]) == 5
    assert five["paged"]["summary"]["Completed"] == 5
    assert five["saved_pct"] > 50.0

    auto25 = run_batch_compare(num_requests=25, capacity=1024, block_size=8, allow_cuda=False)
    assert auto25["ok"] is True
    assert auto25["auto_mode"] is True
    assert len(auto25["requests"]) == 25
    assert auto25["paged"]["summary"]["Completed"] == 25
    assert auto25["paged"]["steps"] <= auto25["traditional"]["steps"]


def test_long_prompt_scales_with_max_out():
    from dashboard_server import run_prompt_compare
    r128 = run_prompt_compare("Explain in 20 sentence why OS use memory paging.", max_out=128, block_size=8, allow_cuda=False)
    r512 = run_prompt_compare("Explain in 20 sentence why OS use memory paging.", max_out=512, block_size=8, allow_cuda=False)
    assert r128["gen_len"] == 128
    assert r512["gen_len"] > 300
    assert len(r512["blocks"]) > len(r128["blocks"])


def test_streaming_token_events_for_single_and_batch():
    from dashboard_server import iter_batch_stream, iter_prompt_compare
    single_evs = list(iter_prompt_compare(
        "Explain OS paging.", max_out=128, block_size=8, allow_cuda=False, stream_delay_ms=0
    ))
    tok_evs = [e for e in single_evs if e["type"] == "token"]
    assert len(tok_evs) == single_evs[-1]["result"]["gen_len"]
    assert [e["result"]["gen_len"] for e in tok_evs] == list(range(1, len(tok_evs) + 1))
    assert single_evs[-1]["type"] == "done"

    batch_evs = list(iter_batch_stream(
        prompts=["Q0 paging?", "Q1 KV?", "Q2 GQA?"], num_requests=3,
        max_outs=[128, 256, 128], capacity=1024, block_size=8, allow_cuda=False, stream_delay_ms=0
    ))
    assert any(e["type"] == "init" for e in batch_evs)
    assert any(e["type"] == "batch_token" for e in batch_evs)
    assert batch_evs[-1]["type"] == "done"
