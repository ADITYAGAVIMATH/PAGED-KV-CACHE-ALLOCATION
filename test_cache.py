"""Run with: pytest -q"""
import pytest
from paged_cache import PagedAllocator
from simulator import simulate
from traditional_cache import TraditionalAllocator
from workload import Request, generate


def req(rid, prompt, max_out=10):
    return Request(rid, 0, prompt, max_out, max_out)


def test_paged_uses_only_needed_blocks():
    a = PagedAllocator(64, 4)
    assert a.admit(req(0, 10))
    assert len(a.tables[0]) == 3 and a.allocated() - a.used() == 2


def test_blocks_need_not_be_adjacent():
    a = PagedAllocator(16, 4)
    a.admit(req(0, 4)); a.admit(req(1, 4)); a.admit(req(2, 4))
    a.free(1)
    assert a.admit(req(3, 8))
    assert a.tables[3] == [1, 3]
    assert a.translate(3, 5) == 13


def test_traditional_external_fragmentation():
    a = TraditionalAllocator(300)
    for i in range(3):
        assert a.admit(req(i, 90))          # reserves 100 each
    a.free(0); a.free(2)
    big = req(3, 140)                       # needs 150; 200 free but split in two
    assert not a.admit(big) and a.blocked_by_fragmentation(big)


@pytest.mark.parametrize("block", [1, 4, 16, 64, 256])
def test_all_requests_finish_and_memory_returns(block):
    a = PagedAllocator(2048, block)
    res = simulate(generate(200), a)
    assert res["completed"] == 200
    assert sorted(a.free_blocks) == list(range(a.n_blocks))


def test_no_block_has_two_owners():
    class Checked(PagedAllocator):
        def memory_map(self):
            owned = [b for t in self.tables.values() for b in t]
            assert len(owned) == len(set(owned))
            assert len(owned) + len(self.free_blocks) == self.n_blocks
            return []
    simulate(generate(100), Checked(2048, 4), record_maps=True)


def test_block_size_one_has_no_waste():
    res = simulate(generate(50), PagedAllocator(2048, 1))
    assert all(x["used"] == x["allocated"] for x in res["history"])
