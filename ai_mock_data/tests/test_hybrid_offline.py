"""Offline: RRF fusion and failure handling (vector DB failure is not an empty result)."""
from types import SimpleNamespace

import pytest

from app.core.errors import VectorStoreError
from app.retrieval.hybrid_search import hybrid_search, rrf_fuse
from app.retrieval.models import SearchFilters
from app.security.access import User


def m(i, level="internal"):
    data = {"doc_id": i.split("#")[0], "access_level": level, "text": "t"}
    return SimpleNamespace(id=i, get=lambda k, d=None: data.get(k, d))


def test_rrf_rewards_agreement_and_records_ranks():
    fused = rrf_fuse([m("A#0"), m("B#0")], [m("B#0"), m("C#0")], k=60, w_dense=1, w_bm25=1)
    assert [f[0].id for f in fused] == ["B#0", "A#0", "C#0"]
    assert fused[0][2:] == (2, 1)
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_weights_shift_the_order():
    fused = rrf_fuse([m("A#0")], [m("C#0")], k=60, w_dense=1, w_bm25=2)
    assert fused[0][0].id == "C#0"


class FakeStore:
    def __init__(self, dense=None, bm25=None):
        self.dense, self.bm25, self.calls = dense, bm25, 0

    async def _ret(self, value):
        self.calls += 1
        if isinstance(value, Exception):
            raise value
        return value

    async def dense_search(self, q, flt, k):
        return await self._ret(self.dense)

    async def bm25_search(self, q, flt, k):
        return await self._ret(self.bm25)


async def test_both_legs_failing_raises_not_empty():
    store = FakeStore(VectorStoreError("down"), VectorStoreError("down"))
    with pytest.raises(VectorStoreError):
        await hybrid_search("q", User("u", "admin"), store=store)


async def test_one_leg_failing_is_partial():
    store = FakeStore(VectorStoreError("down"), [m("A#0")])
    result = await hybrid_search("q", User("u", "admin"), store=store)
    assert result.status == "partial" and result.degraded == ["dense"]
    assert [h.chunk_id for h in result.hits] == ["A#0"]


async def test_denied_filter_never_calls_vector_db():
    store = FakeStore([], [])
    result = await hybrid_search("q", User("u", "viewer"),
                                 SearchFilters(access_levels=("restricted",)), store=store)
    assert result.hits == [] and store.calls == 0


async def test_leaked_result_is_dropped():
    store = FakeStore([m("X#0", "restricted"), m("A#0")], [])
    result = await hybrid_search("q", User("u", "viewer"), store=store)
    assert [h.chunk_id for h in result.hits] == ["A#0"]


@pytest.mark.parametrize("query,top_k", [("", 5), ("x" * 1001, 5), ("ok", 0), ("ok", 51)])
async def test_bad_inputs_rejected(query, top_k):
    with pytest.raises(ValueError):
        await hybrid_search(query, User("u", "admin"), top_k=top_k, store=FakeStore([], []))
