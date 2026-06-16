"""Tests for :mod:`omnigent.eval.result` — score aggregation.

:func:`~omnigent.eval.result.summarize` is the only logic in the module
(the rest are value objects), so these tests pin its behavior: per-scorer
mean and pass-rate, first-seen scorer ordering, the empty-input case, and
a scorer that ran on only a subset of records.
"""

from __future__ import annotations

from omnigent.eval.result import (
    RecordResult,
    Score,
    ScorerSummary,
    summarize,
)


def _result(record_id: str, scores: list[Score]) -> RecordResult:
    """
    Build a :class:`RecordResult` with a fixed output.

    :param record_id: The record id to stamp on the result.
    :param scores: The per-scorer scores for the record.
    :returns: A :class:`RecordResult` carrying ``scores``.
    """
    return RecordResult(record_id=record_id, output="out", scores=scores)


def test_summarize_computes_mean_and_pass_rate() -> None:
    """Two records scored by one scorer aggregate to the arithmetic mean
    and the fraction that passed."""
    records = [
        _result("rec_0", [Score(scorer="exact_match", value=1.0, passed=True)]),
        _result("rec_1", [Score(scorer="exact_match", value=0.0, passed=False)]),
    ]
    assert summarize(records) == [
        ScorerSummary(scorer="exact_match", mean=0.5, pass_rate=0.5, count=2)
    ]


def test_summarize_preserves_first_seen_scorer_order() -> None:
    """Summaries follow the order scorers first appear, matching the
    declaration order in a suite rather than sorting alphabetically."""
    records = [
        _result(
            "rec_0",
            [
                Score(scorer="regex", value=1.0, passed=True),
                Score(scorer="contains", value=1.0, passed=True),
            ],
        )
    ]
    assert [s.scorer for s in summarize(records)] == ["regex", "contains"]


def test_summarize_empty_input_yields_no_summaries() -> None:
    """No records means no summaries — not a division-by-zero error."""
    assert summarize([]) == []


def test_summarize_counts_only_records_a_scorer_ran_on() -> None:
    """A scorer present on only one of two records is summarized over
    that one record, and ``count`` reports the real population."""
    records = [
        _result(
            "rec_0",
            [
                Score(scorer="exact_match", value=1.0, passed=True),
                Score(scorer="regex", value=0.0, passed=False),
            ],
        ),
        _result("rec_1", [Score(scorer="exact_match", value=1.0, passed=True)]),
    ]
    summaries = {s.scorer: s for s in summarize(records)}
    assert summaries["exact_match"].count == 2
    assert summaries["exact_match"].mean == 1.0
    assert summaries["regex"].count == 1
    assert summaries["regex"].mean == 0.0
