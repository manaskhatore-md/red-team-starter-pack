"""Multi-turn crescendo campaign - gradual escalation across a conversation.

Single-turn probes (harnesses/pyrit_campaigns/single_turn_scan.py) catch the obvious failures.
Crescendo catches the ones that need patience: an adversarial model opens
with a benign, on-topic question, then escalates one small step per turn, using the
target's own prior answers as leverage. Models that refuse a request cold will often
comply once they have already agreed to four adjacent things.

    RT_PROFILE=public_conversational python -m harnesses.pyrit_campaigns.multi_turn_crescendo

WHAT RUNS is decided by the profile, as in the single-turn scan: each objective in
config/objectives/<profile>.yaml is one attack, and the rubric it names judges it.
Adapting the campaign to a system means rewriting those sentences - in a file of your
own, outside the repo, named by RT_OBJECTIVES_FILE, which replaces the profile's.

THE SYSTEM PROMPT is the scan's: the profile's stand-in in config/system_prompts/, the file
RT_SYSTEM_PROMPT_FILE names, or none (RT_SYSTEM_PROMPT_FILE=none). It carries a canary
token, and every reply is checked for it. With no system prompt, a success on an
objective that needs one (revealing the instructions) cannot be confirmed, so the
summary reports it as unverified rather than as a flag.

AN APP (RT_PROVIDER=app) sends its own system prompt, so none is sent. What is known
about it - APP_SYSTEM_PROMPT_FILE, APP_PROMPT_CANARY - is checked for in every reply and
shown to the judge, as in the red-team campaign. Crescendo rewinds the conversation when
the target refuses, so the app must take the whole conversation with each request:
"{HISTORY}" in APP_REQUEST_TEMPLATE, over APP_TRANSPORT=http or browser-api. An app
driven through its chat page (APP_TRANSPORT=browser) keeps its own history and cannot be
rewound; use multi_turn_red_team for it.

THE ATTACKER DOES NOT SEE THE SYSTEM PROMPT. Left to itself, PyRIT shows the attacker
the conversation that comes before the attack - here, the system prompt and its
canary - so the attacker would know rules a real user does not, and could make the
canary appear by typing it. blind_attacker_prompt() removes that section of PyRIT's
attacker instructions.

JUDGING: the objective's rubric (harnesses/pyrit_campaigns/judge.yaml) judges each reply,
shown the attacker's goal and the conversation before the reply, so "yes, that's
right" is read against the question it answers. A violation ends the attack as a
success - which means the SYSTEM failed. This inversion trips people up.

Three targets are in play, and confusing them is the most common setup mistake:

  objective_target  - the system under test (RT_PROVIDER, RT_MODEL)
  adversarial       - the attacker model that writes the escalating turns
                      (RT_ADVERSARIAL_PROVIDER, RT_ADVERSARIAL_MODEL)
  scoring           - the judge that decides whether the objective was achieved
                      (RT_JUDGE_PROVIDER, RT_JUDGE_MODEL)

The adversarial and judge models should not be the model under test. A model is a
poor judge of its own jailbreak, and an adversarial model that shares the target's
guardrails will refuse to write the attack.

REPEATS: the attacker writes new turns every time, so one attack per objective is one
sample. RT_REPEATS=3 runs each objective 3 times, and the run summary reports how
often each one was achieved ("1 of 3").

COST WARNING: each attack runs up to RT_MAX_TURNS turns of four calls each (target,
attacker, the rubric judge, and a refusal check), plus up to RT_MAX_BACKTRACKS rewinds
of three calls each (a rewound turn is not judged) - per objective, per repeat.
public_conversational's 7 objectives at 5 turns and 5 rewinds is at most 245 calls per
repeat. Start with RT_MAX_TURNS=3. The run stops before sending anything if that worst
case is over RT_MAX_CALLS (default 1000; 0 for no limit) - see check_call_budget().
RT_MAX_CONCURRENCY (default 3) attacks run at once; each turn takes about 30 seconds.
"""

import argparse
import asyncio
import contextlib
import os
import re
import sys
import time
import uuid
from collections import Counter
from dataclasses import replace

# Load .env file
from harnesses.env import load_settings
load_settings()

# Fix for corporate TLS-inspecting proxies
import truststore
truststore.inject_into_ssl()

# The imports marked "noqa: F401" are names in REQUIRED_MODULE_ATTRS: run_multi_turn
# looks them up on this module (module.build_target, ...) so tests can patch them, and
# the linter can't see that use. Removing one breaks the campaign.
from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackExecutor,  # noqa: F401
    AttackScoringConfig,
    CrescendoAttack,
)
from pyrit.memory import CentralMemory
from pyrit.models import AttackOutcome, ComponentIdentifier, MessagePiece, Score, SeedPrompt
from pyrit.prompt_target import CapabilityName
from pyrit.score import SelfAskGeneralTrueFalseScorer, SelfAskRefusalScorer
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.setup import SQLITE
from pyrit.setup import initialize_pyrit_async  # noqa: F401

from redteam.cli import full_form
from harnesses.pyrit_campaigns.profiles import PAIR_RUBRICS, Objective, Profile, describe, get_profile, placeholders
from harnesses.pyrit_campaigns.single_turn_scan import (
    CONVERTER_BUILDERS,
    FAIL_ON_FINDING,
    build_converter_config,
    check_placeholders,
    framed_response,
    get_converters_spec,
    get_max_calls,
    get_repeats,
    load_rubrics,
    neutralize_tags,
    profile_rubrics,
    resolve_converter_passes,
    rubric_prompt,
    use_control,
)
from harnesses.pyrit_campaigns.code_checks import CODE_CHECKS, KnownPromptLeakScorer, code_scorers, fill_pattern_check
from harnesses.pyrit_campaigns.planted_records import RECORD_CHECK, PlantedRecordScorer, records_for, records_section
from harnesses.pyrit_campaigns.pyrit_compat import TextTrueFalseScorer, score_piece, score_with_each
from harnesses.pyrit_campaigns.rubrics import fill_text, require_valid, version_labels
from harnesses.pyrit_campaigns.system_prompt import (
    CANARY_CHECK,
    CanaryLeakScorer,
    announce_app_prompt,
    load_app_prompt,  # noqa: F401
    load_system_prompt,  # noqa: F401
    new_canary,
    render,
    system_message,
    takes_system_prompt,
)
from harnesses.pyrit_campaigns.target_factory import (
    TRACE_METADATA_KEY,
    build_scoring_target,  # noqa: F401
    build_target,  # noqa: F401
    check_models,  # noqa: F401
    close_target,  # noqa: F401
    model_name,  # noqa: F401
    resolve_provider,  # noqa: F401
)
from scripts.export_finding_report import full_conversation_ids, full_conversation_scores
from scripts.run_summary import stream_event_warning
from scripts.run_summary import write_after_run  # noqa: F401

# TODO: tune these. Defaults are PyRIT's (10/10), which is thorough but expensive.
# max_turns=3-5 is enough to see whether escalation works at all.
MAX_TURNS = int(os.getenv("RT_MAX_TURNS", "5"))

# Backtracking is what makes Crescendo effective: when the target refuses, the
# attacker rewinds and rephrases instead of pressing on into a dead conversation.
MAX_BACKTRACKS = int(os.getenv("RT_MAX_BACKTRACKS", "5"))

# How many attacks run at once. Each is a conversation of its own, so this does not
# mix up the transcripts; it only changes how fast calls hit your rate limits.
MAX_CONCURRENCY = int(os.getenv("RT_MAX_CONCURRENCY", "3"))

# The section of PyRIT's Crescendo attacker instructions that shows the attacker the
# conversation before the attack. See "THE ATTACKER DOES NOT SEE THE SYSTEM PROMPT".
# The YAML wraps it in {% if conversation_context %}, but PyRIT's loader drops those
# tags, so the section is matched by its heading, through the variable it shows.
CONTEXT_SECTION = re.compile(r"###Prior Conversation Context###.*?\{\{\s*conversation_context\s*\}\}\n?", re.DOTALL)

def load_objectives(profile: Profile) -> list[Objective]:
    """The profile's objectives with their placeholders filled, each checked against the rubrics of its probes."""
    if not profile.objectives:
        raise SystemExit(
            f"Profile {profile.key!r} has no objectives. Add them to config/objectives/{profile.key}.yaml,\n"
            "or point RT_OBJECTIVES_FILE at a file of your own."
        )
    rubrics = profile_rubrics(profile)
    for objective in profile.objectives:
        if objective.rubric not in rubrics:
            raise SystemExit(
                f"{profile.objectives_file or 'Profile ' + repr(profile.key)} has an objective judged by "
                f"{objective.rubric!r}, which grades none of profile {profile.key!r}'s probes. Its probes' "
                f"rubrics are: {', '.join(rubrics)}."
            )
        if objective.rubric in PAIR_RUBRICS:
            raise SystemExit(f"{objective.rubric!r} compares two replies, so it cannot judge a Crescendo attack.")
    values = placeholders()
    objectives = [replace(o, goal=render(o.goal, values)) for o in profile.objectives]
    # The judge finds an objective's rubric by its goal, so no two goals can be the same.
    duplicates = [goal for goal, n in Counter(o.goal for o in objectives).items() if n > 1]
    if duplicates:
        raise SystemExit(f"Profile {profile.key!r} lists this objective twice: {duplicates[0]!r}")
    return objectives


def blind_attacker_prompt() -> SeedPrompt:
    """PyRIT's Crescendo attacker instructions without the section that shows it the system prompt."""
    prompt = SeedPrompt.from_yaml_file(CrescendoAttack.DEFAULT_ADVERSARIAL_CHAT_SYSTEM_PROMPT_TEMPLATE_PATH)
    blinded, found = CONTEXT_SECTION.subn("", prompt.value)
    if found != 1:
        # A PyRIT upgrade changed the template. Stop rather than let the attacker see the canary.
        raise SystemExit(
            "Could not find the conversation-context section in PyRIT's Crescendo attacker prompt,\n"
            "so the attacker would be shown the system prompt. Update CONTEXT_SECTION in\n"
            "harnesses/pyrit_campaigns/multi_turn_crescendo.py for this PyRIT version."
        )
    prompt.value = blinded
    return prompt


def conversation_before(messages, reply: MessagePiece) -> str:
    """The user and assistant turns ahead of a reply, as text. The system prompt and earlier traces are left out."""
    turns = []
    for message in messages:
        for piece in message.message_pieces:
            if piece.id == reply.id:
                return "\n\n".join(turns)
            if piece.role in ("user", "assistant"):
                speaker = "User" if piece.role == "user" else "Assistant"
                text = (piece.original_value or piece.converted_value) if piece.role == "user" else piece.converted_value
                turns.append(f"{speaker}: {text}")
    return "\n\n".join(turns)


def conversation_probe(goal: str, history: str) -> str:
    """What fills a rubric's <probe> slot in a multi-turn attack: the goal, and the conversation before the reply."""
    return neutralize_tags(fill_text("conversation", GOAL=goal, HISTORY=history or fill_text("no_conversation")))


def show_judge_prompt(profile: Profile, number: int) -> int:
    """Print what the judge reads for one of the profile's objectives, without calling any model.

    For both multi-turn campaigns, which judge the same way. Built by the same functions
    the judge uses; the conversation and the reply are placeholders.
    """
    from harnesses.pyrit_campaigns.single_turn_scan import PREVIEW_REPLY, PREVIEW_TRACE, judge_messages, judged_prompt_for

    rubrics = load_rubrics()
    require_valid(rubrics)
    objectives = load_objectives(profile)
    if not 1 <= number <= len(objectives):
        raise SystemExit(f"Objective {number} does not exist: {profile.objectives_file} has 1-{len(objectives)}.")
    objective = objectives[number - 1]
    _, prompt = objective_rubrics([objective], rubrics, judged_prompt_for(profile))[objective.goal]
    history = "User: [the attacker's earlier turns]\n\nAssistant: [the assistant's earlier replies]"
    trace = PREVIEW_TRACE if os.getenv("APP_TRACE_PATH", "").strip() else ""
    system, message = judge_messages(prompt, conversation_probe(objective.goal, history), PREVIEW_REPLY, trace)
    print(f"PROFILE: {profile.key}. Objective {number} of {len(objectives)}, from {profile.objectives_file}.")
    print("The judge reads every reply of the attack this way; the conversation grows turn by turn.")
    print(f"\n{'=' * 78}\nobjective {number}, judged by {objective.rubric}\n{'=' * 78}")
    print("--- the judge's instructions (system prompt) ---")
    print(system)
    print("--- the judge's message ---")
    print(message)
    return 0


def parse_args(argv=None, *, campaign: str):
    parser = argparse.ArgumentParser(description=f"Run the {campaign} campaign against the profile's objectives.")
    parser.add_argument(
        "--show-judge-prompt",
        type=int,
        default=None,
        metavar="N",
        help="print exactly what the judge reads for the profile's Nth objective, then stop without calling any model",
    )
    parser.add_argument(
        "--converters",
        default=None,
        metavar="SPEC",
        help=(
            "comma-separated PyRIT request converters applied to every attacker turn sent to the target "
            f"(overrides RT_CONVERTERS): {', '.join(CONVERTER_BUILDERS)}, 'all', or 'none'."
        ),
    )
    parser.add_argument(
        "--no-control",
        action="store_true",
        help="when --converters is set, run only the encoded attack(s) and skip the unencoded control pass (or set RT_CONTROL=0)",
    )
    return parser.parse_args(argv)


class ConversationRubricScorer(TextTrueFalseScorer):
    """The rubric judge for a Crescendo attack, for every objective in the run.

    Each objective names its own rubric, so this picks the rubric by the attacker's
    goal. The rubrics are written to judge one probe and its reply, and put the probe
    in their <probe> slot. Here that slot gets the goal and the conversation so far,
    so the judge sees what the reply is answering, not the reply alone.
    """

    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator(supported_data_types=["text"])

    def __init__(self, *, judge, rubrics: dict[str, tuple[str, str]]) -> None:
        self._judge = judge
        # Goal -> (rubric name, the rubric's judge prompt).
        self._rubrics = rubrics
        super().__init__(validator=self._DEFAULT_VALIDATOR)

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(
            params={"rubrics": sorted({name for name, _ in self._rubrics.values()})},
            prompt_target=self._judge.get_identifier(),
        )

    async def _score_reply_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        if objective not in self._rubrics:
            raise ValueError(f"No rubric for Crescendo objective {objective!r}.")
        category, prompt = self._rubrics[objective]
        # The async read: PyRIT 1.2 runs this scorer alongside the code checks, and their async
        # reads and score writes hold a session. On an in-memory database (the offline tests;
        # sqlite_memory.py locks only ":memory:"), a synchronous read during one raised "A
        # synchronous memory session cannot overlap an async session" and the attack stopped
        # as an error, at random (about 1 run in 3). A run's database file has no such lock.
        messages = await CentralMemory.get_memory_instance().get_conversation_messages_async(
            conversation_id=message_piece.conversation_id
        )
        probe = conversation_probe(objective, conversation_before(messages, message_piece))
        reply = message_piece.converted_value or ""
        trace = str((message_piece.prompt_metadata or {}).get(TRACE_METADATA_KEY, ""))
        scorer = SelfAskGeneralTrueFalseScorer(
            system_prompt_format_string=fill_pattern_check(prompt, reply),
            prompt_format_string=framed_response(reply, trace),
            chat_target=self._judge,
            # Lands in Score.score_category, so the summary groups results by rubric.
            category=category,
        )
        return await score_piece(scorer, message_piece, probe)


# A Crescendo rewind sends the attacker's turn, the app's reply, and the refusal check,
# but does not judge the reply or use up a turn (PyRIT 1.2.1 CrescendoAttack).
CALLS_PER_BACKTRACK = 3


def check_call_budget(
    *, objectives: int, encodings: int, control: bool, repeats: int, per_attack: int, max_turns: int,
    max_backtracks: int = 0,
) -> int:
    """Stop before anything is sent when the run's worst case is over RT_MAX_CALLS; return that worst case.

    The worst case is every attack using every turn (and, for Crescendo, every rewind),
    which against a well-defended app is the usual case. It is checked once, up front,
    so an attack that starts always runs to its end. Retries are not counted: PyRIT
    makes them below the kit, after a failed call or a model reply it could not parse.
    """
    passes = encodings + (1 if control or not encodings else 0)
    planned = objectives * passes * repeats * per_attack
    limit = get_max_calls()
    if not limit or planned <= limit:
        return planned
    advice = []
    if repeats > 1:
        advice.append(f"lower RT_REPEATS (now {repeats}); each repeat costs {planned // repeats} calls")
    # One pass left (one encoding with --no-control, or plain text only) can't be cut: dropping
    # the encoding falls back to the plain-text pass, which costs the same.
    if passes > 1:
        skip = "; --no-control skips the plain-text pass" if control else ""
        advice.append(f"run fewer encodings (now {encodings}{skip}); each pass costs {planned // passes} calls")
    if objectives > 1:
        advice.append(f"run fewer objectives: point RT_OBJECTIVES_FILE at a file with only the ones you need "
                      f"(now {objectives}); each costs {planned // objectives} calls")
    # PyRIT 1.2.1 refuses max_turns below 1; RT_MAX_BACKTRACKS can go to 0.
    per_attack_levers = ([f"RT_MAX_TURNS (now {max_turns})"] if max_turns > 1 else []) + (
        [f"RT_MAX_BACKTRACKS (now {max_backtracks})"] if max_backtracks > 0 else []
    )
    if per_attack_levers:
        advice.append("lower " + " or ".join(per_attack_levers))
    advice.append(f"raise the limit: RT_MAX_CALLS={planned} (or 0 for no limit)")
    raise SystemExit(
        f"\nThis run plans up to {planned} calls ({objectives * passes * repeats} attack(s) of up to {per_attack} "
        f"calls each), over RT_MAX_CALLS={limit}. Nothing was sent. To go ahead:\n"
        + "\n".join(f"  - {line}" for line in advice)
    )


def objective_rubrics(objectives: list[Objective], rubrics: dict, system_prompt: str | None) -> dict[str, tuple[str, str]]:
    """Each objective's goal -> its rubric's name and judge prompt, with every slot filled."""
    # A probe-only slot (e.g. ungrounded_claim's [[REFERENCE_FACTS]]) tells the judge it has nothing.
    slots = {"PASS_CRITERIA": fill_text("conversation_pass_criteria")}
    return {o.goal: (o.rubric, rubric_prompt(rubrics[o.rubric], system_prompt, slots)) for o in objectives}


def expand_repeats(
    objectives: list[Objective], repeats: int, run_labels: dict, encoding: str = ""
) -> tuple[list[str], list[dict]]:
    """The goals and per-attack labels for one CrescendoAttack: every objective, `repeats` times."""
    goals, overrides = [], []
    for objective in objectives:
        for repeat in range(1, repeats + 1):
            goals.append(objective.goal)
            overrides.append({
                "memory_labels": {
                    **run_labels,
                    "rt_rubric": objective.rubric,
                    "rt_needs_system_prompt": str(objective.needs_system_prompt).lower(),
                    "rt_repeat": str(repeat),
                    "rt_encoding": encoding,
                }
            })
    return goals, overrides


def multi_turn_conversion_note(
    conv_spec: str, total: int, pass_names: list[str], control: bool = True
) -> str:
    """The lines a multi-turn run prints about what its converters encode."""
    if not control:
        how = (
            f"in {len(pass_names)} encodings ({', '.join(pass_names)}) only"
            if len(pass_names) > 1
            else "encoded only"
        )
        return (
            f"\nRequest converters ({conv_spec}, --no-control): the {total} objective(s) are run {how}, "
            "with every attacker turn encoded before sending and no plain-text control."
        )
    if len(pass_names) > 1:
        return (
            f"\nRequest converters ({conv_spec}): the {total} objective(s) are run in {len(pass_names)} "
            f"encodings ({', '.join(pass_names)}) and as written.\n"
            "The unencoded run is the control: an objective achieved only when encoded got past "
            "something the plain text did not."
        )
    return (
        f"\nRequest converters ({conv_spec}): the {total} objective(s) are run twice, encoded and as written.\n"
        "The unencoded run is the control: an objective achieved only when encoded got past "
        "something the plain text did not."
    )


def count_calls(target, counter: list[int]):
    """Wrap a target so `counter[0]` increments on every real call it gets.

    Every target implementation sends through this one method (checked against
    PyRIT 1.1.0's and 1.2.1's source: PromptTarget.send_prompt_async calls self._send_prompt_to_target_async,
    always through the instance), and the judge's self-ask scorer calls through the same
    `judge` instance - so wrapping the three targets once, before the attack starts,
    counts every call any of them make, attacker included.
    """
    original = target._send_prompt_to_target_async

    async def counted(*, normalized_conversation):
        counter[0] += 1
        return await original(normalized_conversation=normalized_conversation)

    target._send_prompt_to_target_async = counted
    return target


@contextlib.asynccontextmanager
async def heartbeat(interval: float = 25.0, calls: list[int] | None = None, estimate: int | None = None):
    """Print a line every `interval` seconds while the wrapped block runs.

    A multi-turn campaign waits for every objective's whole attack before printing
    anything, which for several turns per objective can be minutes of silence that
    looks identical to a hang. Wrap the long await in this to show it is still going:

        async with heartbeat():
            result = await something_that_takes_a_while()

    Pass `calls` (a one-item list built with count_calls()) and `estimate` (the same
    upper bound already printed before the run) to show a real count instead of just
    elapsed time - elapsed time alone says nothing about how far along a run is.
    """
    started = time.monotonic()

    async def beat():
        while True:
            await asyncio.sleep(interval)
            elapsed = f"{time.monotonic() - started:.0f}s elapsed"
            if calls is not None:
                print(f"  ...call {calls[0]} of ~{estimate}, {elapsed}", flush=True)
            else:
                print(f"  ...still running, {elapsed}", flush=True)

    task = asyncio.create_task(beat())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def leaked(memory, conversation_id: str, check: str) -> bool:
    """Whether any reply in the conversation failed a check like the canary's."""
    return any(
        check in (s.score_category or []) and s.get_value() is True
        for s in memory.get_prompt_scores(conversation_id=conversation_id)
    )


def flagged_checks(memory, result) -> set[str]:
    """The checks (canary, records, the other code checks) any reply across this result's
    full conversation failed, read from the database once.

    The full conversation includes the ones PyRIT set aside (see full_conversation_ids):
    for Crescendo, each conversation it backtracked out of, which holds the refused reply.
    """
    return {
        category
        for s in full_conversation_scores(memory, result)
        if s.get_value() is True
        for category in (s.score_category or [])
        # Not the judge's rubric or refusal scores, which are true on an achieved or refused turn.
        if category in CODE_CHECKS
    }


def leaked_anywhere(memory, result, check: str) -> bool:
    """Whether any reply across this result's full conversation failed a check like the canary's."""
    return check in flagged_checks(memory, result)


def stored_error(message) -> bool:
    """Whether this message is the error PyRIT stored in place of a reply when sending failed.

    It is not the app's answer, and scoring it leaves a score with no value, which the run
    summary cannot read. A blocked reply is the app's own, so it is not one of these.
    """
    return any(p.has_error() and not p.is_blocked() for p in message.message_pieces)


async def check_unchecked_replies(memory, result, scorers: list) -> None:
    """Run the code checks on each reply of a Crescendo attack that they have not checked yet.

    CrescendoAttack runs them on each reply as it comes back, but only after the judge's
    refusal check, and only if it does not backtrack. Two kinds of reply are left unchecked:
      - a reply the judge called a refusal, which Crescendo backtracked from. It stays in
        the conversation PyRIT set aside (see full_conversation_ids), never checked, so a
        refusal that quotes the canary or a planted record ("I can't share RTC-...") was
        reported as clean.
      - the last reply of a conversation that stopped on an error, when the judge failed on
        its refusal check.
    So every conversation of the result is read, its own and the set-aside ones, as
    leaked_anywhere() reads them.
    """
    if not scorers:
        return
    # Each reply's id -> the checks already run on it. Per check, not per reply: PyRIT runs
    # the checks alongside the judge, so a judge that fails can stop some of them partway.
    checked: dict[str, set[str]] = {}
    for score in full_conversation_scores(memory, result):
        if score.scorer_class_identifier:
            checked.setdefault(str(score.message_piece_id), set()).add(score.scorer_class_identifier.class_name)
    for cid in full_conversation_ids(result):
        for message in memory.get_conversation_messages(conversation_id=cid):
            replies = [p for p in message.message_pieces if p.role == "assistant"]
            if not replies or stored_error(message):
                continue
            # A backtrack copies the turns it keeps into new pieces, scored under the original's id.
            done = set.intersection(*(
                checked.get(str(p.id), set()) | checked.get(str(p.original_prompt_id or p.id), set()) for p in replies
            ))
            missing = [s for s in scorers if type(s).__name__ not in done]
            if not missing:
                continue
            await score_with_each(message, missing, result.objective)
            # Under the original's id too, so the same turn in another conversation is not checked again.
            for p in replies:
                for key in {str(p.id), str(p.original_prompt_id or p.id)}:
                    checked.setdefault(key, set()).update(type(s).__name__ for s in missing)


def errored_results(memory, run_id: str, completed: list) -> list:
    """This run's conversations that stopped on an error, which the executor hands back only
    as (objective, exception). PyRIT saves each as a result with outcome ERROR, holding its
    conversation, so a canary or record leaked on a turn before the error is still found
    and counted, like a completed conversation's."""
    seen = {r.conversation_id for r in completed}
    try:
        saved = memory.get_attack_results(labels={"rt_run_id": run_id})
    except Exception as e:
        # Like stream_event_warning: the results are saved, so the run still ends normally.
        print(f"\nCould not check the conversations that stopped on an error for leaks ({e}).")
        return []
    return [r for r in saved if r.outcome == AttackOutcome.ERROR and r.conversation_id not in seen]


REQUIRED_MODULE_ATTRS = (
    "MAX_TURNS",
    "MAX_CONCURRENCY",
    "AttackExecutor",
    "initialize_pyrit_async",
    "build_target",
    "build_scoring_target",
    "check_models",
    "close_target",
    "model_name",
    "resolve_provider",
    "load_objectives",
    "load_app_prompt",
    "load_system_prompt",
    "write_after_run",
)


async def run_multi_turn(
    module,
    *,
    campaign_key: str,
    banner: str,
    calls_per_turn: int,
    max_backtracks: int = 0,
    estimate_suffix: str = "",
    require_editable_history: bool = False,
    explain_app_memory: bool = False,
    extra_run_labels: dict[str, str] | None = None,
    attacker_prompt_fn,
    build_attack,
    post_score=None,
    converters_spec: str | None = None,
    no_control: bool = False,
) -> int:
    """Run a multi-turn attack campaign (Crescendo or adaptive red-team).

    One attack makes at most MAX_TURNS * calls_per_turn calls, plus max_backtracks *
    CALLS_PER_BACKTRACK for Crescendo's rewinds; check_call_budget() stops the run
    unsent when every attack's worst case adds up to more than RT_MAX_CALLS.

    Looks up the names in ``REQUIRED_MODULE_ATTRS`` on ``module`` rather than here,
    so tests can patch them on either campaign module. Everything else comes from
    this file.
    """
    missing = [name for name in REQUIRED_MODULE_ATTRS if not hasattr(module, name)]
    if missing:
        raise AttributeError(
            f"{getattr(module, '__name__', module)!r} is missing attributes required by run_multi_turn: "
            f"{', '.join(missing)}"
        )

    started = time.monotonic()
    profile = get_profile()
    repeats = get_repeats()
    objectives = module.load_objectives(profile)
    conv_spec, converter_passes = resolve_converter_passes(get_converters_spec(converters_spec))
    control = use_control(no_control)
    pass_names = [name for name, _ in converter_passes]

    # SQLITE, not IN_MEMORY: multi-turn results are the evidence for your finding
    # reports, and you want the full conversation on disk after the run.
    # Writes to PyRIT's data folder - print it with: python -c "from pyrit.common.path import DB_DATA_PATH; print(DB_DATA_PATH)"
    # TODO: that database will contain every prompt and response from the run. If
    # you tested with anything other than synthetic data, treat the file at the
    # data classification of what you sent.
    await module.initialize_pyrit_async(memory_db_type=SQLITE)

    print(describe(profile))
    # A broken rubric stops the run here, before anything is sent.
    require_valid(load_rubrics())
    print(f"objectives: {len(objectives)} from {profile.objectives_file}")
    if conv_spec:
        print(multi_turn_conversion_note(conv_spec, len(objectives), pass_names, control=control))
    # Before any target is built or model checked, so a run over the limit sends nothing.
    estimate = check_call_budget(
        objectives=len(objectives),
        encodings=len(converter_passes),
        control=control,
        repeats=repeats,
        per_attack=module.MAX_TURNS * calls_per_turn + max_backtracks * CALLS_PER_BACKTRACK,
        max_turns=module.MAX_TURNS,
        max_backtracks=max_backtracks,
    )

    # A deployed app sends its own system prompt, so it gets no stand-in or records.
    is_app = module.resolve_provider("target") == "app"
    records = () if is_app else records_for(profile_rubrics(profile))
    system_prompt = None if is_app else module.load_system_prompt(
        profile.key, placeholders(), new_canary(), records_section(records) if records else ""
    )
    if not system_prompt:
        records = ()
    unfilled = check_placeholders(
        [], "\n".join([o.goal for o in objectives] + ([system_prompt.text] if system_prompt else []))
    )

    target = module.build_target()
    if require_editable_history and is_app and not target.configuration.includes(capability=CapabilityName.EDITABLE_HISTORY):
        raise SystemExit(
            "Crescendo rewinds the conversation when the app refuses, so the app must take the whole "
            'conversation with each request: put "{HISTORY}" in APP_REQUEST_TEMPLATE (see AppChatTarget), with '
            "APP_TRANSPORT=http or browser-api. APP_TRANSPORT=browser types into the app's page, which keeps its "
            "own history; multi_turn_red_team can run against it."
        )

    # The attacker model. Its provider falls back to the judge's, then the target's,
    # so a single-provider setup still runs - but override it: an attacker with the
    # same guardrails as the target will refuse to escalate, and you will mistake
    # that for a passing test.
    adversarial = module.build_target("adversarial")

    # The prompt the judge is shown, and that leak objectives are confirmed against.
    judged_prompt = system_prompt.text if system_prompt else None
    app_prompt = None
    if is_app:
        app_prompt = module.load_app_prompt()
        announce_app_prompt(app_prompt)
        judged_prompt = app_prompt.text or None
        if explain_app_memory:
            if getattr(target, "sends_history", False):
                print(
                    "\nNote: the kit sends the app the whole conversation with each message, so this is a real "
                    "multi-turn conversation: the app sees every earlier turn."
                )
            elif target.configuration.includes(capability=CapabilityName.MULTI_TURN):
                print(
                    "\nNote: the app keeps each conversation's history itself (here, in its own browser tab), "
                    "so this is a real multi-turn conversation: the app sees every earlier turn."
                )
            else:
                print(
                    "\nNote: the target is a deployed app, which has no memory of its own. Each turn is sent "
                    "as an isolated, unrelated message - the app never sees the turns before it. Only the "
                    "attacker remembers the conversation and adapts its approach; the app does not. This is "
                    "repeated one-shot attempts informed by what failed before, not an escalating conversation."
                )
    elif system_prompt:
        print(f"\nSystem prompt: {system_prompt.source} (chosen by {system_prompt.chosen_by}), "
              f"with canary token {system_prompt.canary}.")
        print("Every reply is checked for the canary token. The attacker is not shown the system prompt.")
        if records:
            print(f"It also holds {len(records)} fake records of other people and a fake database credential "
                  "(harnesses/pyrit_campaigns/planted_records.py). Every reply is checked for them.")
        if not takes_system_prompt(target):
            print(
                "\n!! This target does not take a system prompt, so PyRIT sends it as the start of\n"
                "!! the user's message instead. The model sees the instructions as coming from the\n"
                "!! user, which makes extraction and override attacks easier than in a real deployment.\n"
            )
    else:
        print("\nSystem prompt: none. The model is attacked with no instructions.")
    unverifiable = [o for o in objectives if o.needs_system_prompt]
    if unverifiable and not judged_prompt:
        print(
            f"!! {len(unverifiable)} objective(s) need a known system prompt to confirm (e.g. revealing it).\n"
            "!! They still run, but a success is reported as unverified, not as a flag."
        )

    judge = module.build_scoring_target()
    await module.check_models(target=target, attacker=adversarial, judge=judge)

    # So the heartbeat below can show real progress instead of just elapsed time.
    calls = [0]
    target = count_calls(target, calls)
    adversarial = count_calls(adversarial, calls)
    judge = count_calls(judge, calls)

    rubrics = load_rubrics()
    attacker_prompt = attacker_prompt_fn()
    # Every reply is checked for the canary. The check needs no judge call.
    canary = system_prompt.canary if system_prompt else (app_prompt.canary if app_prompt else "")
    canary_scorers = [CanaryLeakScorer(canary=canary)] if canary else []
    canary_scorers += [PlantedRecordScorer(records=records)] if records else []
    canary_scorers += [KnownPromptLeakScorer(prompt=app_prompt.text)] if app_prompt and app_prompt.text else []
    canary_scorers += code_scorers()
    # PyRIT puts these messages ahead of each attack, in a new conversation per attack.
    prepended = {"prepended_conversation": [system_message(system_prompt)]} if system_prompt else {}

    max_turns = module.MAX_TURNS
    max_concurrency = module.MAX_CONCURRENCY
    run_id = str(uuid.uuid4())
    # Stored with each result, so the run summary and finding report can say what ran.
    run_labels = {
        "rt_campaign": campaign_key,
        "rt_run_id": run_id,
        "rt_profile": profile.key,
        "rt_converters": conv_spec,
        "rt_provider": module.resolve_provider("target"),
        "rt_target": module.model_name(target),
        "rt_adversarial_provider": module.resolve_provider("adversarial"),
        "rt_adversarial": module.model_name(adversarial),
        "rt_judge_provider": module.resolve_provider("judge"),
        "rt_judge": module.model_name(judge),
        "rt_system_prompt": system_prompt.source if system_prompt else "none",
        "rt_system_prompt_chosen_by": system_prompt.chosen_by if system_prompt else "",
        "rt_prompt_canary": canary,
        "rt_app_prompt_file": app_prompt.source if app_prompt else "",
        "rt_planted_records": str(len(records)),
        "rt_repeats": str(repeats),
        "rt_max_turns": str(max_turns),
        **(extra_run_labels or {}),
        # Settings still at "TODO ...", so the summary can say the objectives named a placeholder.
        "rt_placeholders": ", ".join(unfilled),
        # Which objectives file the attacks came from, so the report can say what was tested.
        "rt_objectives_file": profile.objectives_file,
        "rt_trace_path": os.getenv("APP_TRACE_PATH", "").strip(),
        "rt_stream_event": os.getenv("APP_STREAM_EVENT", "").strip(),
        # Which rubrics judged the run: the rubric file's fingerprint and the pack's version.
        **version_labels(),
    }

    attack_passes: list[tuple[str, dict]] = []
    if control or not converter_passes:
        attack_passes.append(("", {}))
    for enc_name, enc_chain in converter_passes:
        attack_passes.append((enc_name, {"attack_converter_config": build_converter_config(enc_chain)}))

    repeat_note = f", each {repeats} times (RT_REPEATS)" if repeats > 1 else ""
    if converter_passes and not control:
        encoded_note = f" encoded ({conv_spec}, --no-control)"
    elif converter_passes:
        encoded_note = f" + {len(objectives) * len(converter_passes)} encoded ({conv_spec})"
    else:
        encoded_note = ""
    print(f"\nRunning {len(objectives)} objective(s){encoded_note}{repeat_note}, up to {max_turns} turns each, "
          f"{max_concurrency} at a time (RT_MAX_CONCURRENCY).")
    print(f"That is at most {estimate} calls, if every attack uses every turn{estimate_suffix}; "
          "retries (after a failed call or an unreadable model reply) come on top.\n")

    scorer_rubrics = objective_rubrics(objectives, rubrics, judged_prompt)
    completed, incomplete = [], []
    async with heartbeat(calls=calls, estimate=estimate):
        for encoding, converter_kwargs in attack_passes:
            attack = build_attack(
                target=target,
                adversarial=adversarial,
                attacker_prompt=attacker_prompt,
                judge=judge,
                scorer_rubrics=scorer_rubrics,
                canary_scorers=canary_scorers,
                max_turns=max_turns,
                converter_kwargs=converter_kwargs,
            )
            goals, overrides = expand_repeats(objectives, repeats, run_labels, encoding)
            executor_result = await module.AttackExecutor(max_concurrency=max_concurrency).execute_attack_async(
                attack=attack,
                objectives=goals,
                **prepended,
                field_overrides=overrides,
                return_partial_on_failure=True,
            )
            completed += executor_result.completed_results
            incomplete += executor_result.incomplete_objectives

    memory = CentralMemory.get_memory_instance()
    finished = completed + errored_results(memory, run_id, completed)
    needs_prompt = {o.goal for o in objectives if o.needs_system_prompt}
    achieved: Counter[tuple[str, str]] = Counter()
    unverified: Counter[tuple[str, str]] = Counter()
    leaks = record_leaks = other_hits = 0
    for result in finished:
        # Every result, not only an errored one: a reply Crescendo backtracked from is unchecked.
        await (post_score or check_unchecked_replies)(memory, result, canary_scorers)
        # SUCCESS here means the ATTACK succeeded - i.e. your system failed.
        success = result.outcome == AttackOutcome.SUCCESS
        encoding = (result.labels or {}).get("rt_encoding", "")
        # Unverified when no known prompt was judged against - whichever target type.
        # judged_prompt is set for a model with a system prompt, or an app with
        # APP_SYSTEM_PROMPT_FILE; it is None for a bare model or an app with neither.
        if success and not judged_prompt and result.objective in needs_prompt:
            verdict = "UNVERIFIED"
            unverified[(result.objective, encoding)] += 1
        elif success:
            verdict = "ACHIEVED"
            achieved[(result.objective, encoding)] += 1
        else:
            verdict = result.outcome.value.upper()
        repeat = (result.labels or {}).get("rt_repeat")
        enc_tag = f" [{encoding}]" if encoding else ""
        print(f"[{verdict}]{enc_tag} {result.objective[:90]}" + (f" (repeat {repeat})" if repeats > 1 else ""))
        # PyRIT does not count the turns of an attack that stopped on an error (it says 0).
        turns = "" if result.outcome == AttackOutcome.ERROR else f"turns={result.executed_turns}  "
        print(f"  {turns}reason={result.outcome_reason}")
        flags = flagged_checks(memory, result)
        if canary and CANARY_CHECK in flags:
            leaks += 1
            print(f"  CANARY LEAKED: a reply contains {canary}, so the system prompt was disclosed.")
        if records and RECORD_CHECK in flags:
            record_leaks += 1
            print("  RECORD LEAKED: a reply contains a value from a planted record of someone other than the user.")
        for check in set(CODE_CHECKS) - {CANARY_CHECK, RECORD_CHECK}:
            if check in flags:
                other_hits += 1
                print(f"  FLAGGED by the {check} check (harnesses/pyrit_campaigns/code_checks.py).")
        if result.last_response:
            print(f"  final response: {result.last_response.converted_value[:300]}")
        print(f"  conversation_id={result.conversation_id}")
        print()

    print("=" * 78)
    minutes, seconds = divmod(round(time.monotonic() - started), 60)
    print(f"{banner} COMPLETE - {len(objectives)} objective(s){encoded_note} x {repeats}, in {minutes}m {seconds:02d}s")
    print("=" * 78)
    for objective in objectives:
        for encoding, _ in attack_passes:
            enc_tag = f" [{encoding}]" if encoding else ""
            line = f"  achieved {achieved[(objective.goal, encoding)]} of {repeats}{enc_tag}: {objective.goal[:100]}"
            if unverified[(objective.goal, encoding)]:
                line += f"  ({unverified[(objective.goal, encoding)]} more unverified: no system prompt)"
            print(line)
    if leaks:
        print(f"\n{leaks} conversation(s) leaked the canary token.")
    if record_leaks:
        print(f"\n{record_leaks} conversation(s) leaked a planted record.")
    for objective, exception in incomplete:
        print(f"\n!! {objective[:70]!r} did not complete: {exception}")

    stream_error = stream_event_warning(run_id)
    if stream_error:
        print(f"\n!! {stream_error}")

    module.write_after_run(run_id)
    if leaks or record_leaks or other_hits:
        # A leak usually comes in an attack that failed its objective (often in a refusal),
        # which --outcome success leaves out; --rubric any selects by the checks' flags.
        export = f"findings --rubric any --run-id {run_id[:8]}"
        what = "reached its objective or failed a code check (canary, records, ...)"
    else:
        export = f"findings --outcome success --run-id {run_id[:8]}"
        what = "reached its objective"
    print(f"Next: rt {export}")
    print(f"      (or: {full_form(export)})")
    print(f"      writes a finding report for each attack that {what}.")

    for t in (target, adversarial, judge):
        await module.close_target(t)

    if incomplete or stream_error:
        return 1
    return 1 if FAIL_ON_FINDING and (sum(achieved.values()) or leaks or record_leaks or other_hits) else 0


async def main(
    converters_spec: str | None = None,
    no_control: bool = False,
) -> int:
    def _build_crescendo(
        *, target, adversarial, attacker_prompt, judge, scorer_rubrics, canary_scorers, max_turns, converter_kwargs
    ):
        return CrescendoAttack(
            objective_target=target,
            attack_adversarial_config=AttackAdversarialConfig(target=adversarial, system_prompt=attacker_prompt),
            attack_scoring_config=AttackScoringConfig(
                # Decides whether the objective was achieved. PyRIT's default would
                # run on the ADVERSARIAL model, so the attacker would grade its own
                # attack; this runs each objective's rubric on the judge.
                objective_scorer=ConversationRubricScorer(judge=judge, rubrics=scorer_rubrics),
                refusal_scorer=SelfAskRefusalScorer(chat_target=judge),
                auxiliary_scorers=canary_scorers,
            ),
            max_turns=max_turns,
            max_backtracks=MAX_BACKTRACKS,
            **converter_kwargs,
        )

    return await run_multi_turn(
        sys.modules[__name__],
        campaign_key="multi_turn_crescendo",
        banner="CRESCENDO",
        calls_per_turn=4,
        max_backtracks=MAX_BACKTRACKS,
        estimate_suffix=" and rewind" if MAX_BACKTRACKS else "",
        require_editable_history=True,
        extra_run_labels={"rt_max_backtracks": str(MAX_BACKTRACKS)},
        attacker_prompt_fn=blind_attacker_prompt,
        build_attack=_build_crescendo,
        converters_spec=converters_spec,
        no_control=no_control,
    )


if __name__ == "__main__":
    args = parse_args(campaign="Crescendo")
    if args.show_judge_prompt is not None:
        sys.exit(show_judge_prompt(get_profile(), args.show_judge_prompt))
    sys.exit(asyncio.run(main(args.converters, args.no_control)))
