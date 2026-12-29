"""Tests for :mod:`llm_forensic_timeline.rouge`."""

import random
import tracemalloc

import numpy as np
import pytest
from rouge_score import rouge_scorer, scoring

from llm_forensic_timeline.metrics import ROUGE_FIELDS, RougeMetric
from llm_forensic_timeline.rouge import LinearMemoryRouge, lcs_length


def table_lcs_length(first, second):
    """The textbook LCS, kept simple so that it can serve as the reference."""
    table = [[0] * (len(second) + 1) for _ in range(len(first) + 1)]
    for i, left in enumerate(first, 1):
        for j, right in enumerate(second, 1):
            if left == right:
                table[i][j] = table[i - 1][j - 1] + 1
            else:
                table[i][j] = max(table[i - 1][j], table[i][j - 1])
    return table[-1][-1]


def random_text(rng, vocabulary, separators=(" ",)):
    """Build a text of up to 40 words drawn from a small vocabulary."""
    words = [f"w{rng.randrange(vocabulary)}" for _ in range(rng.randrange(40))]
    return "".join(word + rng.choice(separators) for word in words)


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ("", "", 0),
        ("abc", "", 0),
        ("abc", "xyz", 0),
        ("abc", "abc", 3),
        ("abcbdab", "bdcaba", 4),
        ("aaaa", "aa", 2),
    ],
)
def test_lcs_length_on_known_sequences(first, second, expected):
    assert lcs_length(list(first), list(second)) == expected


@pytest.mark.parametrize("vocabulary", [2, 5, 50])
def test_lcs_length_agrees_with_the_full_table(vocabulary):
    rng = random.Random(vocabulary)
    for _ in range(200):
        first = [rng.randrange(vocabulary) for _ in range(rng.randrange(90))]
        second = [rng.randrange(vocabulary) for _ in range(rng.randrange(90))]

        assert lcs_length(first, second) == table_lcs_length(first, second)


@pytest.mark.parametrize("separators", [(" ",), (" ", " ", " ", "\n")])
def test_scores_equal_the_original_rouge_scorer(separators):
    rng = random.Random(7)
    original = rouge_scorer.RougeScorer(list(ROUGE_FIELDS))
    for _ in range(200):
        reference = random_text(rng, 8, separators)
        prediction = random_text(rng, 8, separators)

        assert LinearMemoryRouge().score(reference, prediction) == original.score(
            reference, prediction
        )


def test_compute_aggregates_like_the_original_bootstrap():
    predictions = ["a b c d", "a x c", "z"]
    references = ["a b d", "a b c", "q"]
    original = rouge_scorer.RougeScorer(list(ROUGE_FIELDS))
    aggregator = scoring.BootstrapAggregator()
    for reference, prediction in zip(references, predictions):
        aggregator.add_scores(original.score(reference, prediction))
    np.random.seed(0)
    expected = {
        name: score.mid.fmeasure for name, score in aggregator.aggregate().items()
    }

    np.random.seed(0)
    assert LinearMemoryRouge().compute(predictions, references) == expected


def test_rouge_metric_does_not_allocate_a_quadratic_table():
    # A full table over these texts holds 9 million cells, over 70 MB.
    rng = random.Random(1)
    prediction = " ".join(f"w{rng.randrange(3000)}" for _ in range(3000))
    reference = " ".join(f"w{rng.randrange(3000)}" for _ in range(3000))

    tracemalloc.start()
    try:
        RougeMetric().compute([prediction], [reference])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 20_000_000
