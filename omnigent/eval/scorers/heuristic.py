"""Heuristic scorers that grade output against ``expected`` text.

These scorers need no model call: they compare the agent output to the
record's ``expected`` (or, for :class:`RegexScorer` and
:class:`JsonSchemaScorer`, to a configured pattern / schema). Each
reports ``1.0`` / ``0.0`` and sets :attr:`~omnigent.eval.result.Score.passed`
equal to whether it scored ``1.0``, so a boolean check and a numeric
mean agree.

String comparison uses :func:`normalize`, which lowercases, collapses
whitespace, and strips surrounding whitespace so trivial formatting
differences (a trailing newline, doubled spaces) do not fail an
otherwise-correct answer. Pass ``strict=True`` to compare verbatim.
"""

from __future__ import annotations

import json
import re
from typing import Any

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.eval.dataset import EvalRecord
from omnigent.eval.result import Score


def normalize(text: str) -> str:
    """
    Normalize text for lenient string comparison.

    Applies, in order: lowercasing, whitespace collapse (any run of
    whitespace becomes a single space), and surrounding-whitespace
    strip. Punctuation is preserved — these scorers compare answers,
    not bag-of-words overlap.

    :param text: The string to normalize.
    :returns: The normalized string, e.g. ``normalize("  The\\tAnswer ")``
        is ``"the answer"``.
    """
    return re.sub(r"\s+", " ", text).strip().lower()


def _require_expected(record: EvalRecord, scorer: str) -> str:
    """
    Return ``record.expected`` or raise if it is absent.

    :param record: The record being scored.
    :param scorer: The scorer name, for the error message.
    :returns: The non-``None`` expected string.
    :raises OmnigentError: If the record has no ``expected``.
    """
    if record.expected is None:
        raise OmnigentError(
            f"Scorer {scorer!r} requires an 'expected' field on record {record.id!r}",
            code=ErrorCode.INVALID_INPUT,
        )
    return record.expected


class ExactMatchScorer:
    """
    Score ``1.0`` when the output equals ``expected``, else ``0.0``.

    :param strict: When ``True`` compare verbatim; when ``False``
        (default) compare after :func:`normalize`.
    """

    name = "exact_match"

    def __init__(self, *, strict: bool = False) -> None:
        """
        :param strict: Whether to compare verbatim instead of
            normalized.
        """
        self._strict = strict

    def score(self, record: EvalRecord, output: str) -> Score:
        """
        Grade ``output`` by exact equality with ``expected``.

        :param record: The record carrying ``expected``.
        :param output: The agent output.
        :returns: A :class:`Score` of ``1.0`` on match, else ``0.0``.
        :raises OmnigentError: If the record has no ``expected``.
        """
        expected = _require_expected(record, self.name)
        if self._strict:
            matched = output == expected
        else:
            matched = normalize(output) == normalize(expected)
        return Score(scorer=self.name, value=float(matched), passed=matched)


class ContainsScorer:
    """
    Score ``1.0`` when ``expected`` appears within the output.

    :param strict: When ``True`` use a verbatim substring test; when
        ``False`` (default) test after :func:`normalize` on both sides.
    """

    name = "contains"

    def __init__(self, *, strict: bool = False) -> None:
        """
        :param strict: Whether to test the substring verbatim instead
            of normalized.
        """
        self._strict = strict

    def score(self, record: EvalRecord, output: str) -> Score:
        """
        Grade ``output`` by whether it contains ``expected``.

        :param record: The record carrying ``expected``.
        :param output: The agent output.
        :returns: A :class:`Score` of ``1.0`` when contained, else
            ``0.0``.
        :raises OmnigentError: If the record has no ``expected``.
        """
        expected = _require_expected(record, self.name)
        if self._strict:
            contained = expected in output
        else:
            contained = normalize(expected) in normalize(output)
        return Score(scorer=self.name, value=float(contained), passed=contained)


class RegexScorer:
    """
    Score ``1.0`` when the output matches a configured pattern.

    The pattern is compiled once at construction. A match anywhere in
    the output counts (uses :meth:`re.Pattern.search`, not
    :meth:`~re.Pattern.fullmatch`), so anchor the pattern with ``^``
    and ``$`` for a whole-string match.

    :param pattern: The regular expression to search for.
    :param ignore_case: When ``True`` compile with
        :data:`re.IGNORECASE`. Defaults to ``False``.
    """

    name = "regex"

    def __init__(self, *, pattern: str, ignore_case: bool = False) -> None:
        """
        :param pattern: The regular expression source.
        :param ignore_case: Whether to compile case-insensitively.
        :raises OmnigentError: If ``pattern`` is not a valid regex.
        """
        flags = re.IGNORECASE if ignore_case else 0
        try:
            self._regex = re.compile(pattern, flags)
        except re.error as exc:
            raise OmnigentError(
                f"Invalid regex for scorer {self.name!r}: {exc}",
                code=ErrorCode.INVALID_INPUT,
            ) from exc

    def score(self, record: EvalRecord, output: str) -> Score:  # noqa: ARG002 — record unused; the pattern is the ground truth, kept for Scorer signature parity
        """
        Grade ``output`` by searching it for the pattern.

        ``record`` is unused — the pattern is the ground truth — but
        kept in the signature so every scorer is called the same way.

        :param record: The record being scored (unused).
        :param output: The agent output to search.
        :returns: A :class:`Score` of ``1.0`` on a match, else
            ``0.0``.
        """
        matched = self._regex.search(output) is not None
        return Score(scorer=self.name, value=float(matched), passed=matched)


class JsonSchemaScorer:
    """
    Score ``1.0`` when the output is JSON with the required keys.

    A lightweight structural check: the output must parse as a JSON
    object that contains every key in ``required_keys``. It does not
    validate value types — it answers "did the agent return
    well-formed JSON with the fields I asked for", which is the common
    need when grading tool-style outputs without a full JSON Schema
    dependency.

    :param required_keys: Keys that must be present at the top level of
        the parsed object.
    """

    name = "json_schema"

    def __init__(self, *, required_keys: list[str]) -> None:
        """
        :param required_keys: Top-level keys the JSON object must
            contain.
        :raises OmnigentError: If ``required_keys`` is not a list of
            strings.
        """
        if not isinstance(required_keys, list) or not all(
            isinstance(k, str) for k in required_keys
        ):
            raise OmnigentError(
                f"Scorer {self.name!r} requires 'required_keys' to be a list of strings",
                code=ErrorCode.INVALID_INPUT,
            )
        self._required_keys = required_keys

    def score(self, record: EvalRecord, output: str) -> Score:  # noqa: ARG002 — record unused; the schema is the ground truth, kept for Scorer signature parity
        """
        Grade ``output`` by parsing it and checking required keys.

        ``record`` is unused — the schema is the ground truth — but
        kept in the signature for call-site uniformity.

        :param record: The record being scored (unused).
        :param output: The agent output expected to be a JSON object.
        :returns: A :class:`Score` of ``1.0`` when the output is a
            JSON object containing every required key, else ``0.0``.
            Malformed JSON or a non-object scores ``0.0`` rather than
            raising — a wrong shape is a failed grade, not a harness
            error.
        """
        try:
            # Any: output is arbitrary text; the isinstance check below
            # narrows it before key lookup.
            parsed: Any = json.loads(output)  # type: ignore[explicit-any]
        except json.JSONDecodeError:
            return Score(scorer=self.name, value=0.0, passed=False)
        if not isinstance(parsed, dict):
            return Score(scorer=self.name, value=0.0, passed=False)
        has_all = all(key in parsed for key in self._required_keys)
        return Score(scorer=self.name, value=float(has_all), passed=has_all)
