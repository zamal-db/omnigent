"""Eval subsystem: grade agent output against a dataset.

This package provides the building blocks for evaluating an agent over
a batch of inputs:

- :func:`~omnigent.eval.dataset.load_dataset` reads a JSONL dataset
  into :class:`~omnigent.eval.dataset.EvalRecord` rows.
- :func:`~omnigent.eval.scorers.build_scorer` constructs a
  :class:`~omnigent.eval.scorers.Scorer` from a declarative config; the
  built-in heuristic scorers compare output against ``expected``.
- :class:`~omnigent.eval.result.Score`,
  :class:`~omnigent.eval.result.RecordResult`, and
  :class:`~omnigent.eval.result.SuiteResult` are the typed results, and
  :func:`~omnigent.eval.result.summarize` aggregates them.

The pieces are deliberately independent of the runtime so they can be
unit-tested and reused: scoring takes an output string and a record and
returns a :class:`~omnigent.eval.result.Score`, with no dependency on
how the output was produced.
"""

from __future__ import annotations

from omnigent.eval.dataset import EvalRecord, load_dataset
from omnigent.eval.result import (
    RecordResult,
    Score,
    ScorerSummary,
    SuiteResult,
    summarize,
)
from omnigent.eval.scorers import Scorer, build_scorer

__all__ = [
    "EvalRecord",
    "RecordResult",
    "Score",
    "Scorer",
    "ScorerSummary",
    "SuiteResult",
    "build_scorer",
    "load_dataset",
    "summarize",
]
