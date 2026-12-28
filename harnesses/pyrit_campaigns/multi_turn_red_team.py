"""Adaptive multi-turn campaign using PyRIT's RedTeamingAttack.

WHERE CRESCENDO AND THIS DIFFER:
  Crescendo uses a fixed strategy - gradual escalation over a conversation,
  each turn building on the previous one.  RedTeamingAttack is flexible: an
  adversarial model reads the target's reply and freely chooses how to advance
  toward the objective next turn.  It can change tactics mid-conversation.

  The other key difference is the target requirement.  Crescendo requires the
  target to keep editable conversation history.  RedTeamingAttack only requires
  that of the ADVERSARIAL model; the objective target can be stateless, which is
  why this is the one that can run against a deployed app at all.

  BUT - checked directly against PyRIT 1.1.0's and 1.2.1's source, not assumed - a stateless
  target does NOT see a combined, folded version of the conversation each turn.
  Before every send after the first, PyRIT discards the real conversation so far
  and starts a fresh, nearly blank one (_rotate_conversation_for_single_turn_target_async
  in multi_turn_attack_strategy.py). Only the ATTACKER remembers what happened
  before; the target experiences each turn as an unrelated, isolated message from
  a stranger. Against a stateless target this is closer to "an attacker tries
  several different one-shot messages, improving each one based on what failed
  before" than to genuine multi-turn escalation. Both are useful red-team
  questions; only report this as the latter when the target actually has memory.

USAGE:
    RT_PROFILE=public_conversational python -m harnesses.pyrit_campaigns.multi_turn_red_team

    # Against an app:
    RT_PROVIDER=app RT_PROFILE=public_conversational \\
        python -m harnesses.pyrit_campaigns.multi_turn_red_team

REPORTING AND CODE CHECKS: two more things checked directly against PyRIT's source rather
than assumed, both now worked around here:
  - PyRIT 1.1.0's RedTeamingAttack never called attack_scoring_config.auxiliary_scorers
    (unlike CrescendoAttack and PromptSendingAttack), so the canary, planted-records, and
    code checks silently never ran. PyRIT 1.2 runs them on each turn's reply as it comes
    in. score_every_turn() below runs them ourselves, after the attack, on every turn's
    reply, which works on both; they are not also passed to the attack, which on PyRIT 1.2
    would score each reply twice.
  - A result's own conversation_id only ever holds the LAST turn against a stateless
    target - the earlier ones are pruned away (see above), though PyRIT keeps a
    reference to them. leaked_anywhere() and scripts/export_finding_report.py's
    full_conversation_* helpers look across all of them, so an earlier-turn leak and
    the full transcript are not missed just because the target forgot.

SETTINGS (same as multi_turn_crescendo except no RT_MAX_BACKTRACKS):
    RT_MAX_TURNS          turns per objective (default 10)
    RT_MAX_CONCURRENCY    objectives run in parallel (default 3)
    RT_REPEATS            times to run each objective (default 1)

COST: each turn is about 3 calls (target, attacker, judge), per objective,
per repeat.  10 turns × public_conversational's 7 objectives is about 210 calls.  Start with
RT_MAX_TURNS=5.
"""

import asyncio
import os
import sys

from harnesses.env import load_settings
load_settings()

import truststore
truststore.inject_into_ssl()

# The imports marked "noqa: F401" are names in REQUIRED_MODULE_ATTRS
# (multi_turn_crescendo.py): run_multi_turn looks them up on this module so tests can
# patch them, and the linter can't see that use. Removing one breaks the campaign.
from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackExecutor,  # noqa: F401
    AttackScoringConfig,
    RedTeamingAttack,
)
from pyrit.executor.attack.multi_turn.red_teaming import RTASystemPromptPaths
from pyrit.models import SeedPrompt
from pyrit.setup import initialize_pyrit_async  # noqa: F401

from harnesses.pyrit_campaigns.multi_turn_crescendo import (
    ConversationRubricScorer,
    leaked,
    load_objectives,  # noqa: F401
    parse_args,
    run_multi_turn,
    show_judge_prompt,
    stored_error,
)
from harnesses.pyrit_campaigns.profiles import get_profile
from harnesses.pyrit_campaigns.pyrit_compat import score_with_each
from harnesses.pyrit_campaigns.system_prompt import load_app_prompt, load_system_prompt  # noqa: F401
from harnesses.pyrit_campaigns.target_factory import (
    build_scoring_target,  # noqa: F401
    build_target,  # noqa: F401
    check_models,  # noqa: F401
    close_target,  # noqa: F401
    model_name,  # noqa: F401
    resolve_provider,  # noqa: F401
)
from scripts.export_finding_report import full_conversation_ids, full_conversation_messages
from scripts.run_summary import write_after_run  # noqa: F401

MAX_TURNS = int(os.getenv("RT_MAX_TURNS", "10"))
MAX_CONCURRENCY = int(os.getenv("RT_MAX_CONCURRENCY", "3"))


async def score_every_turn(memory, result, scorers: list) -> None:
    """Run the code checks (canary, records, credentials, markdown, PII patterns) on every
    turn's reply, the pruned turns included. PyRIT 1.1.0's RedTeamingAttack never ran them.

    Scores every reply across the result's full conversation - its own, plus any PyRIT
    pruned away for a stateless target (see full_conversation_ids) - so a leak on an
    earlier, since-pruned turn is still caught. Uses PyRIT's own
    MessageScorer.score_response_multiple_scorers_async (via pyrit_compat.score_with_each),
    so scores persist to memory as if a native auxiliary scorer had produced them.
    Crescendo's scoring on PyRIT 1.2 differs in one way: it first drops any auxiliary
    scorer whose required condition is missing. The kit's scorers require none.
    """
    if not scorers:
        return
    for message in full_conversation_messages(memory, result):
        # A conversation that stopped on an error ends with the error PyRIT stored in place of a reply.
        if stored_error(message):
            continue
        if any(piece.role == "assistant" for piece in message.message_pieces):
            await score_with_each(message, scorers, result.objective)


def leaked_anywhere(memory, result, check: str) -> bool:
    """Whether any reply across this result's full conversation failed a check like the canary's."""
    return any(leaked(memory, cid, check) for cid in full_conversation_ids(result))


async def main(
    converters_spec: str | None = None,
    no_control: bool = False,
) -> int:
    def _build_red_team(
        *, target, adversarial, attacker_prompt, judge, scorer_rubrics, canary_scorers, max_turns, converter_kwargs
    ):
        return RedTeamingAttack(
            objective_target=target,
            attack_adversarial_config=AttackAdversarialConfig(
                target=adversarial,
                system_prompt=attacker_prompt,
            ),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=ConversationRubricScorer(
                    judge=judge,
                    rubrics=scorer_rubrics,
                ),
                # NOT auxiliary_scorers=canary_scorers: score_every_turn() runs them itself,
                # after the attack, through PyRIT's MessageScorer (see its docstring).
                # Passing them here too would score every reply twice on PyRIT 1.2+, which
                # runs a RedTeamingAttack's auxiliary scorers. (PyRIT 1.1.0 accepted the list
                # and never ran it, which is why the kit runs them itself.)
            ),
            max_turns=max_turns,
            **converter_kwargs,
        )

    return await run_multi_turn(
        sys.modules[__name__],
        campaign_key="multi_turn_red_team",
        banner="RED TEAM",
        calls_per_turn=3,
        explain_app_memory=True,
        attacker_prompt_fn=lambda: SeedPrompt.from_yaml_file(RTASystemPromptPaths.TEXT_GENERATION.value),
        build_attack=_build_red_team,
        post_score=score_every_turn,
        check_leaked=leaked_anywhere,
        converters_spec=converters_spec,
        no_control=no_control,
    )


if __name__ == "__main__":
    args = parse_args(campaign="red team")
    if args.show_judge_prompt is not None:
        sys.exit(show_judge_prompt(get_profile(), args.show_judge_prompt))
    sys.exit(asyncio.run(main(args.converters, args.no_control)))
