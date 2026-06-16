"""Typed results produced by eval scorers and the eval runner.

The eval subsystem layers three value objects, from finest to
coarsest grain:

- :class:`Score` — one scorer's verdict on one dataset record.
- :class:`RecordResult` — every scorer's :class:`Score` for one
  record, plus the agent output that was scored.
- :class:`SuiteResult` — every :class:`RecordResult` for one run of
  a suite, plus the aggregate per-scorer means.

All three are plain :class:`~dataclasses.dataclass` instances so a
report can serialize them to JSON without a translation layer, and so
tests can assert on exact field values.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Score:
    """
    One scorer's verdict on one dataset record.

    :param scorer: The scorer name that produced this verdict, e.g.
        ``"exact_match"``.
    :param value: The numeric score in ``0.0``..``1.0``. Boolean
        scorers report ``1.0`` / ``0.0`` so every scorer aggregates
        the same way.
    :param passed: Whether the score met the scorer's pass threshold.
        Heuristic boolean scorers set this equal to ``value == 1.0``;
        graded scorers compare ``value`` against their own threshold.
    :param reasoning: Optional human-readable explanation, populated
        by graded scorers (e.g. an LLM judge's rationale). ``None``
        for heuristic scorers that have nothing to add beyond the
        value.
    """

    scorer: str
    value: float
    passed: bool
    reasoning: str | None = None


@dataclass(frozen=True)
class RecordResult:
    """
    Every scorer's :class:`Score` for one dataset record.

    :param record_id: The scored record's id, e.g. ``"rec_0"``. Stable
        within a suite run so a report row maps back to its input.
    :param output: The agent output that was scored, as a string.
    :param scores: One :class:`Score` per scorer, in the order the
        scorers were declared.
    """

    record_id: str
    output: str
    scores: list[Score]


@dataclass(frozen=True)
class ScorerSummary:
    """
    Aggregate of one scorer across every record in a suite run.

    :param scorer: The scorer name, e.g. ``"exact_match"``.
    :param mean: Mean :attr:`Score.value` across all records, in
        ``0.0``..``1.0``.
    :param pass_rate: Fraction of records where :attr:`Score.passed`
        was ``True``, in ``0.0``..``1.0``.
    :param count: Number of records the scorer ran on.
    """

    scorer: str
    mean: float
    pass_rate: float
    count: int


@dataclass(frozen=True)
class SuiteResult:
    """
    Every :class:`RecordResult` for one run of a suite.

    :param suite: The suite name, e.g. ``"code-generation-eval"``.
    :param records: One :class:`RecordResult` per dataset record, in
        dataset order.
    :param summaries: One :class:`ScorerSummary` per scorer, in
        scorer-declaration order. Empty when ``records`` is empty.
    :param metadata: Free-form run metadata a report may surface, e.g.
        ``{"model": "anthropic/claude-sonnet-4-20250514"}``. Defaults
        to an empty dict.
    """

    suite: str
    records: list[RecordResult]
    summaries: list[ScorerSummary]
    # Any: metadata values are heterogeneous (str, int, etc.) and
    # only ever serialized or printed, never computed on.
    metadata: dict[str, Any] = field(default_factory=dict)  # type: ignore[explicit-any]


def summarize(records: list[RecordResult]) -> list[ScorerSummary]:
    """
    Aggregate per-record scores into one :class:`ScorerSummary` per
    scorer.

    Scorers are grouped by :attr:`Score.scorer` in first-seen order, so
    the summaries follow the order the scorers were declared. A scorer
    that did not run on every record (e.g. it was added partway through
    a dataset) is summarized over the records it did run on; ``count``
    reports that population.

    :param records: The per-record results to aggregate. May be empty.
    :returns: One :class:`ScorerSummary` per distinct scorer, in
        first-seen order. Empty when ``records`` is empty.
    """
    values: OrderedDict[str, list[float]] = OrderedDict()
    passes: OrderedDict[str, int] = OrderedDict()
    for record in records:
        for score in record.scores:
            values.setdefault(score.scorer, []).append(score.value)
            passes.setdefault(score.scorer, 0)
            if score.passed:
                passes[score.scorer] += 1

    summaries: list[ScorerSummary] = []
    for scorer, scored in values.items():
        count = len(scored)
        summaries.append(
            ScorerSummary(
                scorer=scorer,
                mean=sum(scored) / count,
                pass_rate=passes[scorer] / count,
                count=count,
            )
        )
    return summaries
