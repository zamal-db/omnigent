"""JSONL dataset loading for the eval subsystem.

A dataset is a JSON Lines file where each non-blank line is one
:class:`EvalRecord`: an ``input`` to send the agent, an optional
``expected`` answer for scorers that compare against ground truth, and
optional ``metadata`` carried through to the report.

Example dataset::

    {"input": "What is 2 + 2?", "expected": "4"}
    {"input": "Capital of France?", "expected": "Paris", "metadata": {"topic": "geo"}}

Heuristic scorers such as ``exact_match`` need ``expected``; scorers
that judge an output on its own (e.g. a future ``llm_judge`` with a
rubric) do not. The loader therefore accepts records without
``expected`` and leaves the requirement to each scorer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omnigent.errors import ErrorCode, OmnigentError


@dataclass(frozen=True)
class EvalRecord:
    """
    One row of an eval dataset.

    :param id: Stable identifier for the record, assigned by
        :func:`load_dataset` from the row's zero-based position, e.g.
        ``"rec_0"``. Used to map a report row back to its input.
    :param input: The prompt sent to the agent under test.
    :param expected: The ground-truth answer, or ``None`` when the
        record carries no expected output. Scorers that require it
        raise when it is ``None``.
    :param metadata: Free-form per-record metadata carried through to
        the report, e.g. ``{"topic": "geo"}``. Defaults to an empty
        dict.
    """

    id: str
    input: str
    expected: str | None = None
    # Any: metadata values are user-supplied and heterogeneous; they
    # are only carried through to the report, never computed on.
    metadata: dict[str, Any] = field(default_factory=dict)  # type: ignore[explicit-any]


def load_dataset(path: Path) -> list[EvalRecord]:
    """
    Load a JSONL dataset file into a list of :class:`EvalRecord`.

    Blank lines are skipped so a trailing newline does not produce an
    empty record. Each remaining line must be a JSON object with a
    string ``input``; ``expected`` (string) and ``metadata`` (object)
    are optional. Record ids are assigned from surviving-row order,
    so skipped blank lines do not create id gaps.

    :param path: Path to the ``.jsonl`` dataset file.
    :returns: One :class:`EvalRecord` per non-blank line, in file
        order.
    :raises OmnigentError: If the file is missing, a line is not valid
        JSON, a line is not a JSON object, ``input`` is missing or not
        a string, or ``expected`` / ``metadata`` have the wrong type.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise OmnigentError(f"Eval dataset not found: {path}", code=ErrorCode.NOT_FOUND) from exc

    records: list[EvalRecord] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        records.append(_parse_line(line, line_no=line_no, record_index=len(records)))
    return records


def _parse_line(line: str, *, line_no: int, record_index: int) -> EvalRecord:
    """
    Parse one JSONL line into an :class:`EvalRecord`.

    :param line: The raw line text (already known to be non-blank).
    :param line_no: One-based source line number, for error messages.
    :param record_index: Zero-based index among surviving records,
        used to build the record id.
    :returns: The parsed :class:`EvalRecord`.
    :raises OmnigentError: If the line is not a JSON object or any
        field has the wrong type.
    """
    try:
        # Any: a JSONL line decodes to an arbitrary JSON value; the
        # type checks below narrow it before use.
        raw: Any = json.loads(line)  # type: ignore[explicit-any]
    except json.JSONDecodeError as exc:
        raise OmnigentError(
            f"Invalid JSON on dataset line {line_no}: {exc}",
            code=ErrorCode.INVALID_INPUT,
        ) from exc

    if not isinstance(raw, dict):
        raise OmnigentError(
            f"Dataset line {line_no} must be a JSON object, got {type(raw).__name__}",
            code=ErrorCode.INVALID_INPUT,
        )

    input_value = raw.get("input")
    if not isinstance(input_value, str):
        raise OmnigentError(
            f"Dataset line {line_no} field 'input' must be a string",
            code=ErrorCode.INVALID_INPUT,
        )

    expected_value = raw.get("expected")
    if expected_value is not None and not isinstance(expected_value, str):
        raise OmnigentError(
            f"Dataset line {line_no} field 'expected' must be a string or absent",
            code=ErrorCode.INVALID_INPUT,
        )

    metadata_value = raw.get("metadata", {})
    if not isinstance(metadata_value, dict):
        raise OmnigentError(
            f"Dataset line {line_no} field 'metadata' must be an object",
            code=ErrorCode.INVALID_INPUT,
        )

    return EvalRecord(
        id=f"rec_{record_index}",
        input=input_value,
        expected=expected_value,
        metadata=metadata_value,
    )
