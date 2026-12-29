"""ROUGE with a memory footprint that grows linearly with the text length.

``rouge_score`` fills a full table to find the longest common subsequence
(LCS), one cell per pair of tokens. An entry of a forensic timeline can hold
more than 100,000 tokens, for which that table takes hundreds of gigabytes.

Only the length of the LCS matters for ROUGE-L, and the bit-parallel algorithm
of Hyyrö (2004) finds it from a single row of bits. The scores are exact, not
an approximation.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from typing import Dict, List, Sequence

from rouge_score import rouge_scorer, scoring, tokenizers

#: How many match masks are kept. A mask takes one bit per token of the shorter
#: text, so the cache stays below 50 MB for a text of 400,000 tokens.
MASK_CACHE_SIZE = 1024


def lcs_length(first: Sequence, second: Sequence) -> int:
    """Return the length of the longest common subsequence.

    :param first: A sequence of hashable tokens.
    :param second: The sequence to compare it with.
    :return: The number of tokens in the longest common subsequence.
    :rtype: int
    """
    # A token found on one side only can never be part of the subsequence.
    shared = set(first) & set(second)
    columns, rows = sorted(
        (
            [token for token in first if token in shared],
            [token for token in second if token in shared],
        ),
        key=len,
    )
    if not columns:
        return 0

    positions = defaultdict(list)
    for position, token in enumerate(columns):
        positions[token].append(position)

    @lru_cache(maxsize=MASK_CACHE_SIZE)
    def match_mask(token) -> int:
        mask = bytearray(len(columns) // 8 + 1)
        for position in positions[token]:
            mask[position >> 3] |= 1 << (position & 7)
        return int.from_bytes(mask, "little")

    # A zero bit marks a column where the LCS of the rows so far grows by one.
    all_ones = (1 << len(columns)) - 1
    state = all_ones
    for token in rows:
        matches = state & match_mask(token)
        state = ((state + matches) | (state - matches)) & all_ones
    return len(columns) - bin(state).count("1")


def score_lcs(
    reference_tokens: Sequence[str], prediction_tokens: Sequence[str]
) -> scoring.Score:
    """Compute ROUGE-L from two token sequences.

    :param reference_tokens: The tokens of the ground truth.
    :param prediction_tokens: The tokens of the LLM answer.
    :return: The precision, recall, and F-measure.
    :rtype: rouge_score.scoring.Score
    """
    if not reference_tokens or not prediction_tokens:
        return scoring.Score(precision=0, recall=0, fmeasure=0)

    length = lcs_length(reference_tokens, prediction_tokens)
    precision = length / len(prediction_tokens)
    recall = length / len(reference_tokens)
    return scoring.Score(
        precision=precision,
        recall=recall,
        fmeasure=scoring.fmeasure(precision, recall),
    )


def is_single_line(text: str) -> bool:
    """Tell whether ROUGE-Lsum sees the text as one sentence.

    :param text: The text to inspect.
    :return: ``True`` when at most one line is not empty.
    :rtype: bool
    """
    return sum(1 for line in text.split("\n") if line) <= 1


class LinearMemoryRouge:
    """Drop-in replacement for the ``rouge`` metric of ``evaluate``."""

    def __init__(self):
        self._tokenizer = tokenizers.DefaultTokenizer()
        self._ngram_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2"])
        self._summary_scorer = rouge_scorer.RougeScorer(["rougeLsum"])

    def score(self, reference: str, prediction: str) -> Dict[str, scoring.Score]:
        """Score one prediction against its reference.

        :param reference: The ground truth entry.
        :param prediction: The LLM answer.
        :return: One score per ROUGE variant.
        :rtype: dict[str, rouge_score.scoring.Score]
        """
        scores = self._ngram_scorer.score(reference, prediction)
        scores["rougeL"] = score_lcs(
            self._tokenizer.tokenize(reference), self._tokenizer.tokenize(prediction)
        )
        if is_single_line(reference) and is_single_line(prediction):
            # ROUGE-Lsum over a single sentence is ROUGE-L by definition. Every
            # entry the evaluation loads is a single line.
            scores["rougeLsum"] = scores["rougeL"]
        else:
            # The table is built per pair of lines here, so it stays small.
            scores["rougeLsum"] = self._summary_scorer.score(reference, prediction)[
                "rougeLsum"
            ]
        return scores

    def compute(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        """Score every pair and aggregate them the way ``evaluate`` does.

        :param predictions: The LLM answers.
        :param references: The ground truth entries.
        :return: The aggregated F-measure of each ROUGE variant.
        :rtype: dict[str, float]
        """
        aggregator = scoring.BootstrapAggregator()
        for prediction, reference in zip(predictions, references):
            aggregator.add_scores(self.score(reference, prediction))
        return {
            name: score.mid.fmeasure for name, score in aggregator.aggregate().items()
        }
