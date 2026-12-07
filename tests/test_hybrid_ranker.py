import pytest

from src.hybrid_ranker import HybridRanker

from .conftest import make_page


def _ids(pages):
    return [p.page_id for p in pages]


def test_rrf_scores_match_formula():
    ranker = HybridRanker(rrf_k=60)
    dense = [make_page("a", 1), make_page("b", 2)]
    bm25 = [make_page("b", 1, "bm25"), make_page("c", 2, "bm25")]

    fused = {p.page_id: p for p in ranker.fuse(dense, bm25, top_k=10)}

    assert fused["a"].score == pytest.approx(1 / 61)
    assert fused["b"].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"].score == pytest.approx(1 / 62)


def test_page_in_both_lists_ranks_first():
    ranker = HybridRanker()
    dense = [make_page("a", 1), make_page("b", 2)]
    bm25 = [make_page("b", 1, "bm25"), make_page("c", 2, "bm25")]

    fused = ranker.fuse(dense, bm25, top_k=3)

    assert _ids(fused) == ["b", "a", "c"]
    assert [p.rank for p in fused] == [1, 2, 3]
    assert {p.retriever for p in fused} == {"hybrid"}


def test_top_k_truncates():
    ranker = HybridRanker()
    dense = [make_page(f"d{i}", i) for i in range(1, 6)]

    assert len(ranker.fuse(dense, [], top_k=2)) == 2


def test_weights_change_ordering():
    dense = [make_page("a", 1)]
    bm25 = [make_page("b", 1, "bm25")]

    assert _ids(HybridRanker(dense_weight=2.0, bm25_weight=1.0).fuse(dense, bm25, 2)) == ["a", "b"]
    assert _ids(HybridRanker(dense_weight=1.0, bm25_weight=2.0).fuse(dense, bm25, 2)) == ["b", "a"]


def test_legacy_colpali_weight_alias_sets_dense_weight():
    assert HybridRanker(colpali_weight=0.5).dense_weight == 0.5


def test_fuse_multi_matches_fuse():
    ranker = HybridRanker(rrf_k=60)
    dense = [make_page("a", 1), make_page("b", 2)]
    bm25 = [make_page("b", 1, "bm25"), make_page("c", 2, "bm25")]

    two_way = ranker.fuse(dense, bm25, top_k=3)
    multi = ranker.fuse_multi([(dense, 1.0), (bm25, 1.0)], top_k=3)

    assert _ids(two_way) == _ids(multi)


def test_empty_inputs_raise():
    ranker = HybridRanker()
    with pytest.raises(ValueError):
        ranker.fuse([], [])
    with pytest.raises(ValueError):
        ranker.fuse_multi([])


def test_invalid_k_raises():
    with pytest.raises(ValueError):
        HybridRanker(rrf_k=0)


def test_negative_or_zero_top_k_is_rejected():
    ranker = HybridRanker()
    results = [make_page("a", 1), make_page("b", 2)]
    for bad in (0, -1):
        with pytest.raises(ValueError):
            ranker.fuse(results, [], top_k=bad)
        with pytest.raises(ValueError):
            ranker.fuse_multi([(results, 1.0)], top_k=bad)


def test_duplicate_ids_in_one_list_use_best_rank_only():
    ranker = HybridRanker(rrf_k=60)
    dup = [make_page("a", 1), make_page("a", 2), make_page("b", 3)]
    fused = {p.page_id: p for p in ranker.fuse(dup, [], top_k=5)}
    assert fused["a"].score == pytest.approx(1 / 61)
    assert fused["b"].score == pytest.approx(1 / 63)


def test_fuse_multi_rejects_all_empty_lists_like_fuse():
    ranker = HybridRanker()
    with pytest.raises(ValueError):
        ranker.fuse_multi([([], 1.0), ([], 0.5)])
