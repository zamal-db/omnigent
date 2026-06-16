"""Scorer abstraction and the built-in scorer registry.

A scorer grades one agent output against one :class:`~omnigent.eval.dataset.EvalRecord`
and returns a :class:`~omnigent.eval.result.Score`. Scorers are the
extension point of the eval subsystem: the heuristic ones here compare
output text against ``expected``, and graded scorers (e.g. a future
``llm_judge``) can plug in by satisfying the :class:`Scorer` protocol.

Scorers are constructed from a declarative ``{"type": ..., ...}`` config
via :func:`build_scorer`, which dispatches on ``type`` through
:data:`_SCORER_FACTORIES`. This mirrors how the policy engine builds
evaluators from a handler path and ``factory_params`` — config in,
callable out — so an eval suite stays fully declarative.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.eval.dataset import EvalRecord
from omnigent.eval.result import Score
from omnigent.eval.scorers.heuristic import (
    ContainsScorer,
    ExactMatchScorer,
    JsonSchemaScorer,
    RegexScorer,
)


@runtime_checkable
class Scorer(Protocol):
    """
    Structural contract every scorer satisfies.

    A scorer is stateless across records: :meth:`score` receives the
    record and the agent output and returns a :class:`Score`. Any
    configuration (a pattern, a threshold) is bound at construction so
    the runner can call :meth:`score` uniformly without knowing the
    scorer's type.

    :cvar name: The scorer's registry name, e.g. ``"exact_match"``.
        Used as :attr:`Score.scorer` and as the report column header.
    """

    name: str

    def score(self, record: EvalRecord, output: str) -> Score:
        """
        Grade ``output`` against ``record``.

        :param record: The dataset record being evaluated.
        :param output: The agent output to grade.
        :returns: A :class:`Score` carrying this scorer's verdict.
        :raises OmnigentError: If the scorer needs a field the record
            does not provide, e.g. a heuristic scorer with no
            ``expected``.
        """
        ...


# Registry of built-in scorer factories, keyed by the ``type`` value an
# eval suite uses. Each factory takes the scorer's config dict (minus
# ``type``) and returns a constructed :class:`Scorer`. Graded scorers
# that depend on a runtime client (e.g. ``llm_judge``) are registered by
# the runner, not here, so this module stays free of LLM dependencies.
#
# Any: factory kwargs are scorer-specific and validated inside each
# factory, so the registry value type is intentionally permissive.
_SCORER_FACTORIES: dict[str, Any] = {  # type: ignore[explicit-any]
    "exact_match": ExactMatchScorer,
    "contains": ContainsScorer,
    "regex": RegexScorer,
    "json_schema": JsonSchemaScorer,
}


def build_scorer(config: dict[str, Any]) -> Scorer:  # type: ignore[explicit-any]
    """
    Construct a :class:`Scorer` from a declarative config dict.

    The config must carry a ``type`` naming a registered scorer; the
    remaining keys are passed to that scorer's factory as keyword
    arguments. For example ``{"type": "regex", "pattern": "^\\d+$"}``
    builds a :class:`~omnigent.eval.scorers.heuristic.RegexScorer`
    over ``^\\d+$``.

    :param config: Scorer config with a ``type`` key plus
        scorer-specific keys.
    :returns: The constructed scorer.
    :raises OmnigentError: If ``type`` is missing, unknown, or the
        scorer-specific keys are invalid for that scorer.
    """
    if "type" not in config:
        raise OmnigentError(
            "Scorer config must include a 'type' key", code=ErrorCode.INVALID_INPUT
        )
    scorer_type = config["type"]
    factory = _SCORER_FACTORIES.get(scorer_type)
    if factory is None:
        known = ", ".join(sorted(_SCORER_FACTORIES))
        raise OmnigentError(
            f"Unknown scorer type {scorer_type!r}. Known scorers: {known}",
            code=ErrorCode.INVALID_INPUT,
        )
    params = {k: v for k, v in config.items() if k != "type"}
    try:
        return factory(**params)
    except TypeError as exc:
        # A bad/missing keyword for the chosen scorer surfaces as a
        # TypeError from the factory; translate it into the project's
        # input error so callers get a consistent failure mode.
        raise OmnigentError(
            f"Invalid config for scorer {scorer_type!r}: {exc}",
            code=ErrorCode.INVALID_INPUT,
        ) from exc
