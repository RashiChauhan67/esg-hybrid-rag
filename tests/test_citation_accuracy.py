from types import SimpleNamespace

import pytest

from src.generation_metrics import citation_accuracy

from .conftest import make_page


def _answer(text, *page_ids):
    return SimpleNamespace(answer=text, citations=[SimpleNamespace(page_id=p) for p in page_ids])


def test_supported_citation_counts_as_accurate():
    page = make_page("p1", 1, ocr_text="Sustainable palm oil sourcing reached ninety percent in 2020")
    answers = [_answer("Palm oil sourcing was sustainable for ninety percent", "p1")]

    result = citation_accuracy(answers, [{"relevant_pages": ["p1"]}], [[page]])

    assert result["citation_accuracy"] == 1.0
    assert result["hallucination_rate"] == 0.0


def test_citation_to_page_not_retrieved_is_flagged_as_hallucination():
    page = make_page("p1", 1, ocr_text="unrelated text")
    answers = [_answer("Some claim about emissions", "p99")]

    result = citation_accuracy(answers, [{"relevant_pages": ["p1"]}], [[page]])

    assert result["hallucination_rate"] == 1.0
    assert result["citation_accuracy"] == 0.0


def test_answer_without_citations_scores_zero():
    answers = [_answer("No citations here")]

    result = citation_accuracy(answers, [{"relevant_pages": []}], [[]])

    assert result["per_query"] == [0.0]
    assert result["avg_citations_per_answer"] == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        citation_accuracy([_answer("x")], [], [[]])
