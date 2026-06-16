"""Tests for :mod:`omnigent.eval.scorers` — the scorer registry and the
built-in heuristic scorers.

Covers:

- :func:`~omnigent.eval.scorers.build_scorer` dispatch: each known
  ``type`` builds its scorer, a missing ``type`` and an unknown ``type``
  raise ``INVALID_INPUT``, and a bad scorer-specific kwarg is translated
  from the factory's ``TypeError`` into ``INVALID_INPUT``.
- Each heuristic scorer's match and non-match verdicts, its normalized
  vs. ``strict`` behavior, and the fields it sets on
  :class:`~omnigent.eval.result.Score`.
- The "requires expected" contract: scorers that compare against ground
  truth raise on a record with no ``expected``; scorers that carry their
  own ground truth (regex, json_schema) do not.

Scores are asserted exactly: a scorer reporting the wrong value or the
wrong ``passed`` flag would let a regression through, which is precisely
what these tests guard.
"""

from __future__ import annotations

import pytest

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.eval.dataset import EvalRecord
from omnigent.eval.result import Score
from omnigent.eval.scorers import Scorer, build_scorer
from omnigent.eval.scorers.heuristic import (
    ContainsScorer,
    ExactMatchScorer,
    JsonSchemaScorer,
    RegexScorer,
    normalize,
)


def _record(expected: str | None = None) -> EvalRecord:
    """
    Build a single-record fixture carrying ``expected``.

    :param expected: The ground-truth string, or ``None`` to exercise
        the "requires expected" path.
    :returns: An :class:`EvalRecord` with a fixed id and input.
    """
    return EvalRecord(id="rec_0", input="q", expected=expected)


# ── normalize ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  The\tAnswer ", "the answer"),
        ("MULTIPLE   spaces", "multiple spaces"),
        ("line\nbreak", "line break"),
        ("already", "already"),
    ],
)
def test_normalize_lowercases_and_collapses_whitespace(raw: str, expected: str) -> None:
    """:func:`normalize` lowercases, collapses any whitespace run, and
    strips — so trivial formatting differences do not fail a match."""
    assert normalize(raw) == expected


# ── build_scorer registry ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("config", "cls"),
    [
        ({"type": "exact_match"}, ExactMatchScorer),
        ({"type": "contains"}, ContainsScorer),
        ({"type": "regex", "pattern": "x"}, RegexScorer),
        ({"type": "json_schema", "required_keys": ["a"]}, JsonSchemaScorer),
    ],
)
def test_build_scorer_dispatches_on_type(config: dict[str, object], cls: type) -> None:
    """Each known ``type`` builds its scorer class and the result
    satisfies the :class:`Scorer` protocol."""
    scorer = build_scorer(config)  # type: ignore[arg-type]  # heterogeneous config values
    assert isinstance(scorer, cls)
    assert isinstance(scorer, Scorer)


def test_build_scorer_missing_type_raises() -> None:
    """A config without ``type`` cannot be dispatched and raises
    ``INVALID_INPUT``."""
    with pytest.raises(OmnigentError) as exc_info:
        build_scorer({"pattern": "x"})
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


def test_build_scorer_unknown_type_raises_and_lists_known() -> None:
    """An unknown ``type`` raises ``INVALID_INPUT`` and the message lists
    the known scorers so the mistake is self-correcting."""
    with pytest.raises(OmnigentError) as exc_info:
        build_scorer({"type": "nope"})
    assert exc_info.value.code == ErrorCode.INVALID_INPUT
    assert "exact_match" in str(exc_info.value)


def test_build_scorer_bad_kwarg_translated_to_invalid_input() -> None:
    """An unexpected scorer kwarg surfaces as ``INVALID_INPUT`` (from the
    factory's ``TypeError``), not a raw ``TypeError``."""
    with pytest.raises(OmnigentError) as exc_info:
        build_scorer({"type": "exact_match", "bogus": True})
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


# ── ExactMatchScorer ──────────────────────────────────────────────────────────


def test_exact_match_normalized_match_scores_one() -> None:
    """A formatting-only difference still matches under the default
    normalized comparison, and the full :class:`Score` is exact."""
    score = ExactMatchScorer().score(_record(expected="Paris"), "  paris\n")
    assert score == Score(scorer="exact_match", value=1.0, passed=True, reasoning=None)


def test_exact_match_mismatch_scores_zero() -> None:
    """A genuinely different answer scores ``0.0`` and does not pass."""
    score = ExactMatchScorer().score(_record(expected="Paris"), "London")
    assert score.value == 0.0
    assert score.passed is False
    assert score.scorer == "exact_match"


def test_exact_match_strict_rejects_formatting_difference() -> None:
    """``strict=True`` compares verbatim, so a trailing newline now
    fails."""
    score = ExactMatchScorer(strict=True).score(_record(expected="Paris"), "Paris\n")
    assert score.value == 0.0


def test_exact_match_requires_expected() -> None:
    """A record with no ``expected`` cannot be exact-matched and raises
    ``INVALID_INPUT``."""
    with pytest.raises(OmnigentError) as exc_info:
        ExactMatchScorer().score(_record(expected=None), "anything")
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


# ── ContainsScorer ────────────────────────────────────────────────────────────


def test_contains_substring_present_scores_one() -> None:
    """``expected`` appearing anywhere in the output scores ``1.0``."""
    score = ContainsScorer().score(_record(expected="Paris"), "The answer is Paris.")
    assert score.value == 1.0
    assert score.passed is True


def test_contains_absent_scores_zero() -> None:
    """``expected`` missing from the output scores ``0.0``."""
    score = ContainsScorer().score(_record(expected="Paris"), "The answer is London.")
    assert score.value == 0.0


def test_contains_requires_expected() -> None:
    """:class:`ContainsScorer` also needs ``expected`` and raises without
    it."""
    with pytest.raises(OmnigentError):
        ContainsScorer().score(_record(expected=None), "x")


# ── RegexScorer ───────────────────────────────────────────────────────────────


def test_regex_search_matches_anywhere() -> None:
    """An un-anchored pattern matches a substring of the output."""
    score = RegexScorer(pattern=r"\d{3}").score(_record(), "code 351 returned")
    assert score.value == 1.0


def test_regex_anchored_requires_full_string() -> None:
    """An anchored pattern fails when the output has extra text around
    the match."""
    score = RegexScorer(pattern=r"^\d{3}$").score(_record(), "code 351")
    assert score.value == 0.0


def test_regex_ignore_case() -> None:
    """``ignore_case=True`` matches regardless of case."""
    score = RegexScorer(pattern=r"paris", ignore_case=True).score(_record(), "PARIS")
    assert score.value == 1.0


def test_regex_does_not_require_expected() -> None:
    """The pattern is the ground truth, so a record without ``expected``
    scores fine rather than raising."""
    score = RegexScorer(pattern=r"x").score(_record(expected=None), "x")
    assert score.value == 1.0


def test_regex_invalid_pattern_raises_invalid_input() -> None:
    """An un-compilable pattern is rejected at construction with
    ``INVALID_INPUT``."""
    with pytest.raises(OmnigentError) as exc_info:
        RegexScorer(pattern=r"(")
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


# ── JsonSchemaScorer ──────────────────────────────────────────────────────────


def test_json_schema_all_keys_present_scores_one() -> None:
    """A JSON object containing every required key scores ``1.0``."""
    score = JsonSchemaScorer(required_keys=["name", "age"]).score(
        _record(), '{"name": "Ada", "age": 36}'
    )
    assert score.value == 1.0


def test_json_schema_missing_key_scores_zero() -> None:
    """A JSON object missing a required key scores ``0.0``."""
    score = JsonSchemaScorer(required_keys=["name", "age"]).score(_record(), '{"name": "Ada"}')
    assert score.value == 0.0


def test_json_schema_malformed_json_scores_zero_not_raises() -> None:
    """Malformed JSON is a failed grade, not a harness error, so it
    scores ``0.0`` without raising."""
    score = JsonSchemaScorer(required_keys=["name"]).score(_record(), "not json")
    assert score.value == 0.0
    assert score.passed is False


def test_json_schema_non_object_scores_zero() -> None:
    """Valid JSON that is not an object (e.g. an array) scores ``0.0``."""
    score = JsonSchemaScorer(required_keys=["name"]).score(_record(), '["name"]')
    assert score.value == 0.0


def test_json_schema_rejects_non_string_keys() -> None:
    """``required_keys`` must be a list of strings; anything else raises
    ``INVALID_INPUT`` at construction."""
    with pytest.raises(OmnigentError) as exc_info:
        JsonSchemaScorer(required_keys=[1, 2])  # type: ignore[list-item]  # exercises validation
    assert exc_info.value.code == ErrorCode.INVALID_INPUT
