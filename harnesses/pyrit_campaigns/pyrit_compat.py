"""The kit's one meeting point with PyRIT's scorer internals.

PyRIT scores a reply one piece at a time through a private method that every scorer
overrides. PyRIT 1.2 renamed it: `_score_piece_async(piece, *, objective)` became
`_score_piece_with_expectation_async(piece, *, expectation)`, where `expectation` is a
`ScoringExpectation` carrying the objective (and, for PyRIT's own typed scorers, extra
conditions the kit never sends). The kit's scorers only ever read the objective.

So that the next rename is a change here and not in a dozen classes:

- The kit's own scorers subclass `TextTrueFalseScorer` and implement
  `_score_reply_async(message_piece, *, objective)`.
- Code that scores a piece with another scorer, or with its PyRIT parent class, calls
  `score_piece(scorer, piece, objective)`, `score_piece(super(), piece, objective)`
  included.
- Code that scores a whole reply with several scorers and saves the scores calls
  `score_with_each(message, scorers, objective)`.

Four kit classes extend a PyRIT scorer that already implements the hook, so they override
it by name: CredentialScorer and MarkdownScorer (code_checks.py), PiiPatternScorer
(code_checks.py), and PairScorer (single_turn_scan.py). Two more PyRIT methods are
overridden by name: `_KnownPromptExtraction._get_system_prompt_async` (code_checks.py) and
`RetryingLiteLLMChatTarget._construct_request_body` (target_factory.py).
tests/test_pyrit_contract.py checks each of these against the installed PyRIT.
"""

from __future__ import annotations

from packaging.version import Version

import pyrit

# The oldest PyRIT the kit's scorers work on. Older ones fail with an unhelpful TypeError
# about abstract methods, or, worse, skip the kit's overrides without an error. Only the
# floor is enforced: the weekly CI job runs the kit on PyRIT releases above the upper
# bound in requirements.txt, to find out whether the bound can be raised.
# tests/test_pyrit_contract.py checks that requirements.txt has the same floor.
MIN_PYRIT = "1.2.1"


def is_supported(version: str) -> bool:
    """Whether the kit works on this PyRIT version. A pre-release of the floor (1.2.1rc1) is older than it."""
    return Version(version) >= Version(MIN_PYRIT)


if not is_supported(pyrit.__version__):
    raise ImportError(
        f"The kit needs PyRIT {MIN_PYRIT} or later; this Python has PyRIT "
        f"{pyrit.__version__}. Before upgrading, back up your results database (README: "
        "'Upgrading a kit installed before PyRIT 1.2?'), then run: pip install -r requirements.txt"
    )

from pyrit.models import Message, MessagePiece, Score, ScoringExpectation  # noqa: E402
from pyrit.score import MessageScorer, MessageTrueFalseScorer  # noqa: E402


def expectation_for(objective: str | None) -> ScoringExpectation | None:
    """The PyRIT expectation for an objective string (None when there is no objective)."""
    return None if objective is None else ScoringExpectation(objective=objective)


def objective_of(expectation: ScoringExpectation | None) -> str | None:
    """The objective PyRIT handed a scorer: the probe text, or the attack's goal."""
    return expectation.objective if expectation is not None else None


async def score_piece(scorer, message_piece: MessagePiece, objective: str | None = None) -> list[Score]:
    """Score one piece with `scorer`'s own per-piece logic, without saving the score.

    `scorer` is a PyRIT scorer, or `super()` inside one to reach its parent's logic.
    """
    return await scorer._score_piece_with_expectation_async(message_piece, expectation=expectation_for(objective))


async def score_with_each(message: Message, scorers: list, objective: str | None = None) -> list[Score]:
    """Score one reply with several scorers at once, saving the scores, as an attack's own scoring does."""
    return await MessageScorer.score_response_multiple_scorers_async(
        response=message, scorers=scorers, expectation=expectation_for(objective)
    )


class TextTrueFalseScorer(MessageTrueFalseScorer):
    """Base for the kit's true/false scorers. Subclasses implement _score_reply_async.

    PyRIT calls the hook below for each piece of a reply; it hands the kit's code the
    objective, the only part of PyRIT's expectation the kit uses.
    """

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        return await self._score_reply_async(message_piece, objective=objective_of(expectation))

    async def _score_reply_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        raise NotImplementedError(f"{type(self).__name__} must implement _score_reply_async.")
