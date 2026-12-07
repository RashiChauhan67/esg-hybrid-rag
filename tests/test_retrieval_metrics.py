import math

import pytest

from src.retrieval_metrics import (
    average_precision,
    mean_average_precision,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_partial_hit():
    # 1 of 2 relevant pages is in the top 3
    assert recall_at_k(["p1", "p2", "p3"], ["p1", "p4"], k=3) == 0.5


def test_recall_at_k_respects_cutoff():
    assert recall_at_k(["p2", "p1"], ["p1"], k=1) == 0.0
    assert recall_at_k(["p2", "p1"], ["p1"], k=2) == 1.0


def test_empty_relevant_returns_zero():
    assert recall_at_k(["p1"], [], k=1) == 0.0
    assert ndcg_at_k(["p1"], [], k=1) == 0.0
    assert average_precision(["p1"], []) == 0.0
    assert reciprocal_rank(["p1"], []) == 0.0


def test_non_positive_k_raises():
    with pytest.raises(ValueError):
        recall_at_k(["p1"], ["p1"], k=0)
    with pytest.raises(ValueError):
        ndcg_at_k(["p1"], ["p1"], k=-1)


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["p1", "p2", "x"], ["p1", "p2"], k=3) == pytest.approx(1.0)


def test_ndcg_known_value():
    # One relevant page at rank 2: DCG = 1/log2(3), IDCG = 1/log2(2) = 1
    assert ndcg_at_k(["x", "p1"], ["p1"], k=2) == pytest.approx(1 / math.log2(3))


def test_average_precision_known_value():
    # Relevant at ranks 1 and 3 of 2 relevant: (1/1 + 2/3) / 2
    assert average_precision(["a", "x", "b"], ["a", "b"]) == pytest.approx((1 + 2 / 3) / 2)


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "a"], ["a"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], ["a"]) == 0.0


def test_map_is_mean_of_average_precisions():
    retrieved = [["a", "x"], ["x", "b"]]
    relevant = [["a"], ["b"]]
    assert mean_average_precision(retrieved, relevant) == pytest.approx((1.0 + 0.5) / 2)


def test_map_length_mismatch_raises():
    with pytest.raises(ValueError):
        mean_average_precision([["a"]], [])


def test_duplicate_retrieved_ids_do_not_inflate_scores():
    # A repeated relevant page must only be credited once, keeping scores within [0, 1].
    retrieved = ["p1", "p1", "p1"]
    assert average_precision(retrieved, ["p1"]) == pytest.approx(1.0)
    assert ndcg_at_k(retrieved, ["p1"], k=3) == pytest.approx(1.0)
    assert recall_at_k(retrieved, ["p1"], k=3) == 1.0


def test_duplicates_are_ignored_like_a_clean_ranking():
    clean = ["p1", "p2", "p3"]
    dup = ["p1", "p1", "p2", "p3"]
    assert average_precision(dup, ["p1", "p3"]) == pytest.approx(average_precision(clean, ["p1", "p3"]))
    assert ndcg_at_k(dup, ["p1", "p3"], k=4) == pytest.approx(ndcg_at_k(clean, ["p1", "p3"], k=4))
