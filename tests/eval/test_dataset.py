"""Tests for :mod:`omnigent.eval.dataset` — JSONL dataset loading.

Covers the happy path (records with and without ``expected`` /
``metadata``), id assignment over surviving rows (blank lines skipped
without creating id gaps), and every validation failure: a missing
file, malformed JSON, a non-object line, and wrong-typed ``input`` /
``expected`` / ``metadata``. Each failure must raise
:class:`~omnigent.errors.OmnigentError` with
:data:`~omnigent.errors.ErrorCode.INVALID_INPUT` (or ``NOT_FOUND`` for
the missing file), never a bare ``ValueError`` or ``KeyError``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.eval.dataset import EvalRecord, load_dataset


def _write(tmp_path: Path, body: str) -> Path:
    """
    Write ``body`` to a dataset file under ``tmp_path``.

    :param tmp_path: pytest temp directory.
    :param body: The full file contents to write.
    :returns: Path to the written ``.jsonl`` file.
    """
    path = tmp_path / "dataset.jsonl"
    path.write_text(body, encoding="utf-8")
    return path


# ── Happy path ────────────────────────────────────────────────────────────────


def test_loads_records_with_expected_and_metadata(tmp_path: Path) -> None:
    """A full record round-trips into an :class:`EvalRecord` with every
    field populated."""
    path = _write(
        tmp_path,
        '{"input": "Capital of France?", "expected": "Paris", "metadata": {"topic": "geo"}}\n',
    )
    records = load_dataset(path)
    assert records == [
        EvalRecord(
            id="rec_0",
            input="Capital of France?",
            expected="Paris",
            metadata={"topic": "geo"},
        )
    ]


def test_expected_and_metadata_default_when_absent(tmp_path: Path) -> None:
    """A record with only ``input`` gets ``expected=None`` and an empty
    metadata dict, so scorers can decide whether they need them."""
    path = _write(tmp_path, '{"input": "ping"}\n')
    (record,) = load_dataset(path)
    assert record.expected is None
    assert record.metadata == {}


def test_blank_lines_skipped_without_id_gaps(tmp_path: Path) -> None:
    """Blank lines (including a trailing newline) are skipped, and ids
    count surviving rows so there is no ``rec_1`` gap."""
    path = _write(
        tmp_path,
        '{"input": "a"}\n\n   \n{"input": "b"}\n',
    )
    records = load_dataset(path)
    assert [r.id for r in records] == ["rec_0", "rec_1"]
    assert [r.input for r in records] == ["a", "b"]


def test_empty_file_yields_no_records(tmp_path: Path) -> None:
    """An empty (or whitespace-only) file loads to an empty list rather
    than raising."""
    assert load_dataset(_write(tmp_path, "\n  \n")) == []


# ── Validation failures ───────────────────────────────────────────────────────


def test_missing_file_raises_not_found(tmp_path: Path) -> None:
    """A missing dataset path raises ``NOT_FOUND`` so the caller can
    tell "no file" from "bad file"."""
    with pytest.raises(OmnigentError) as exc_info:
        load_dataset(tmp_path / "absent.jsonl")
    assert exc_info.value.code == ErrorCode.NOT_FOUND


def test_malformed_json_raises_invalid_input_with_line_number(tmp_path: Path) -> None:
    """A non-JSON line raises ``INVALID_INPUT`` and names the offending
    one-based line number."""
    path = _write(tmp_path, '{"input": "ok"}\nnot json\n')
    with pytest.raises(OmnigentError) as exc_info:
        load_dataset(path)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT
    assert "line 2" in str(exc_info.value)


def test_non_object_line_raises_invalid_input(tmp_path: Path) -> None:
    """A JSON array (valid JSON, wrong shape) is rejected — records must
    be objects."""
    path = _write(tmp_path, '["input", "ok"]\n')
    with pytest.raises(OmnigentError) as exc_info:
        load_dataset(path)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


def test_missing_input_field_raises_invalid_input(tmp_path: Path) -> None:
    """A record without ``input`` is rejected — there is nothing to send
    the agent."""
    path = _write(tmp_path, '{"expected": "Paris"}\n')
    with pytest.raises(OmnigentError) as exc_info:
        load_dataset(path)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


def test_non_string_input_raises_invalid_input(tmp_path: Path) -> None:
    """An ``input`` that is not a string is rejected up front rather than
    failing later in the runner."""
    path = _write(tmp_path, '{"input": 42}\n')
    with pytest.raises(OmnigentError) as exc_info:
        load_dataset(path)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


def test_non_string_expected_raises_invalid_input(tmp_path: Path) -> None:
    """A non-string ``expected`` is rejected — scorers compare strings."""
    path = _write(tmp_path, '{"input": "q", "expected": 4}\n')
    with pytest.raises(OmnigentError) as exc_info:
        load_dataset(path)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


def test_non_object_metadata_raises_invalid_input(tmp_path: Path) -> None:
    """A ``metadata`` that is not an object is rejected — it is carried
    through as a dict."""
    path = _write(tmp_path, '{"input": "q", "metadata": "geo"}\n')
    with pytest.raises(OmnigentError) as exc_info:
        load_dataset(path)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT
