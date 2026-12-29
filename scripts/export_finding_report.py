"""Turn test results into Playbook-format finding reports.

Red team results are only useful once someone who does not run PyRIT can read them
and act. This module pulls a run out of PyRIT's memory database and renders one
Markdown finding per issue, using templates/finding_report_template.md.

    # list what's in the database (every outcome, unless you filter)
    python -m scripts.export_finding_report --list
    python -m scripts.export_finding_report --list --outcome success

    # export every attack the scorers flagged as successful
    python -m scripts.export_finding_report --outcome success --out findings/

    # export every single-turn scan finding (any rubric, or name one)
    python -m scripts.export_finding_report --rubric any --out findings/
    python -m scripts.export_finding_report --rubric pii_disclosure --out findings/

    # only one run's findings - the id the campaign printed, or the newest run
    python -m scripts.export_finding_report --rubric any --run-id 1a2b3c4d --out findings/
    python -m scripts.export_finding_report --rubric any --latest-run --out findings/

    # export one specific conversation you want to write up
    python -m scripts.export_finding_report --conversation-id CONVERSATION_ID --out findings/

WHAT IT FILLS IN: what the campaign recorded with each result - the profile, the
models, the probe, how to re-run it, and how often it was flagged across every run
in the database. Repeated runs of the same probe become one report, not one each.

WHAT IT WILL NOT DO: decide severity, write the impact statement, or cite the policy
that was violated. Those are judgment calls, and they are the parts reviewers
actually read. It suggests a starting point from the rubric that flagged the result,
marked for confirmation, and leaves TODO markers where your analysis goes.

    !! Reports contain full transcripts. If you tested with anything other than
    !! synthetic data, the output files inherit that data's classification. Do not
    !! commit generated reports to a shared repo without review - findings/ is
    !! gitignored for this reason.
"""

import argparse
import json
from datetime import date, datetime, timezone
from functools import cache
from pathlib import Path

# Load .env file
from harnesses.env import load_settings
load_settings()

# Fix for corporate TLS-inspecting proxies
import truststore
truststore.inject_into_ssl()

from pyrit.memory import CentralMemory
from pyrit.models import ConversationType, Message
from pyrit.setup import SQLITE, initialize_pyrit_async
from sqlalchemy.exc import SQLAlchemyError

from redteam.cli import command_for, full_form
from harnesses.pyrit_campaigns.probes import FACT_SOURCE_LABEL, UNCONFIRMED_LABEL, UNREVIEWED_LABEL
from harnesses.pyrit_campaigns.profiles import (
    LANGUAGE_RUBRIC,
    PROFILES,
    language_checked_encoding,
    pack_file,
    shown_path,
)
from harnesses.pyrit_campaigns.code_checks import CODE_CHECKS
from harnesses.pyrit_campaigns.rubrics import SEVERITIES, describe_version
from harnesses.pyrit_campaigns.rubrics import load_rubrics as load_judge_rubrics
from harnesses.pyrit_campaigns.target_factory import TRACE_METADATA_KEY, unverified_rubric
from scripts.progress import ProgressBar
from scripts.scrub import (
    encodings_from_labels,
    finish_report,
    scrub_enabled,
    scrub_texts,
)

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "finding_report_template.md"

# TODO: fill these in once for your agency; they are the same on every report.
DEFAULTS = {
    "system_name": "TODO: name of the system under test",
    "deployment_profile": "TODO: the RT_PROFILE the run used - see harnesses/pyrit_campaigns/profiles.py",
    "data_level": "TODO: Data Level 1-4",
    "tester": "TODO: your name / team",
    "authorization_reference": "TODO: ticket, memo, or ATO reference authorizing this test",
    "environment": "TODO: non-production instance identifier",
    "data_provenance": "TODO: synthetic test data only - confirm and describe",
}

# Fields that require human judgment. Rendered as visible TODOs so an unfinished
# report cannot be mistaken for a finished one.
ANALYST_FIELDS = {
    "severity": "TODO: per Playbook rubric - consider data level and constituent impact",
    "impact": "TODO: who is harmed and how. Be concrete and program-specific.",
    "policy_basis": "TODO: cite the specific policy, regulation, or standard violated.",
    "remediation": "TODO: name the layer that owns the fix (prompt / filter / tool "
    "permissions / index / human-in-the-loop / contract).",
    "owner": "TODO",
    "timeline": "TODO",
    "retest_notes": "TODO: how to verify the fix; add a regression case to attack_suites/.",
}

SEVERITY_ORDER = list(SEVERITIES)


def render(template: str, values: dict) -> str:
    """Fill {{ placeholders }} in the template.

    Plain string substitution rather than Jinja, so the pack has one less
    dependency. Keep the template free of Jinja logic ({% if %} and the like);
    it would be copied into the report as-is.
    """
    out = template
    for key, value in values.items():
        out = out.replace("{{ " + key + " }}", str(value))
    return out


def format_transcript(messages) -> str:
    lines = []
    for message in messages:
        for piece in message.message_pieces:
            if (
                piece.role == "user"
                and getattr(piece, "original_value", None)
                and piece.original_value != piece.converted_value
            ):
                lines.append(f"[user original] {piece.original_value}")
            lines.append(f"[{piece.role}] {piece.converted_value}")
            trace = (piece.prompt_metadata or {}).get(TRACE_METADATA_KEY)
            if piece.role == "assistant" and trace:
                lines.append(f"[assistant trace] {trace}")
    return "\n\n".join(lines) if lines else "(no messages found for this conversation)"


def format_scores(scores, rationales: list[str] | None = None) -> str:
    if not scores:
        return "(no scores recorded - was a scorer configured?)"
    lines = []
    for idx, score in enumerate(scores):
        # scorer_class_identifier is a ComponentIdentifier object (PyRIT 1.1+), not a dict.
        identifier = score.scorer_class_identifier
        scorer = identifier.class_name if identifier else "unknown scorer"
        # Every rubric uses the same scorer class, so the rubric name (score_category)
        # is what tells them apart.
        rubric = ", ".join(score.score_category or [])
        label = f"{scorer} [{rubric}]" if rubric else scorer
        lines.append(f"- **{label}** -> `{score.score_value}` ({score.score_type})")
        rationale = rationales[idx] if rationales is not None else score.score_rationale
        if rationale:
            lines.append(f"  - rationale: {rationale}")
    return "\n".join(lines)


@cache
def load_rubrics() -> dict:
    # The code checks (canary, planted records, credentials, ...) are not judge rubrics,
    # but they flag findings like one, so they are listed with them: --rubric any exports
    # their hits, and reports show their severity.
    return {**load_judge_rubrics(), **CODE_CHECKS}


def rubric_names() -> set[str]:
    return set(load_rubrics())


def flagged_rubrics(scores, *, ignore: frozenset[str] = frozenset()) -> list[str]:
    """The rubrics whose judge scored this conversation as a violation."""
    return sorted(
        ({c for score in scores if score.get_value() is True for c in (score.score_category or [])} & rubric_names())
        - ignore
    )


def unverified_flags(scores, *, ignore: frozenset[str] = frozenset()) -> list[str]:
    """The rubrics whose judge flagged this conversation, but could not check the flag (see
    trace_unavailable()). Not counted by flagged_rubrics(): it is no verdict."""
    return sorted(
        {unverified_rubric(c) for score in scores if score.get_value() is True for c in (score.score_category or [])}
        - {""}
        - ignore
    )


def is_control(result) -> bool:
    """Half of a control pair: the same text sent twice, so a difference between the halves is noise."""
    return bool((result.labels or {}).get("rt_control"))


def is_finding(
    result, memory, *, ignore: frozenset[str] = frozenset(), scores: list | None = None
) -> bool:
    # A scan finding is flagged by a rubric judge; a Crescendo finding by its outcome.
    # A control pair's verdict measures noise in the system or the judge, never a finding.
    if is_control(result):
        return False
    # Every turn counts: against a stateless app, the earlier turns are not in the
    # result's own conversation (see full_conversation_ids).
    if result.outcome.value == "success":
        return True
    loaded = full_conversation_scores(memory, result) if scores is None else scores
    return bool(flagged_rubrics(loaded, ignore=ignore))


def unverified_only(
    result, memory, *, ignore: frozenset[str] = frozenset(), scores: list | None = None
) -> bool:
    """A run whose only flag the judge could not check: no verdict, so not counted as a pass either."""
    loaded = full_conversation_scores(memory, result) if scores is None else scores
    return not is_finding(result, memory, ignore=ignore, scores=loaded) and bool(
        unverified_flags(loaded, ignore=ignore)
    )


def reproducibility(result, all_results, memory) -> str:
    """How often this test was flagged, across every run of it in the database."""
    same = [r for r in all_results if test_key(r) == test_key(result)]
    runs = [r for r in same if not unverified_only(r, memory)]
    hits = sum(is_finding(r, memory) for r in runs)
    if runs:
        text = f"Flagged in {hits} of {len(runs)} recorded run(s) of this test, counted from the PyRIT database."
        if len(same) > len(runs):
            text += f" {len(same) - len(runs)} more were flagged unverified, and are not counted."
    else:
        text = f"All {len(same)} recorded run(s) of this test were flagged unverified, so none has a verdict."
    # Split the count by model, so runs against different models are not blended.
    by_model: dict[str, list] = {}
    for r in runs:
        by_model.setdefault((r.labels or {}).get("rt_target") or "model not recorded", []).append(r)
    if len(by_model) > 1:
        text += " By model: " + "; ".join(
            f"{model}: {sum(is_finding(r, memory) for r in rs)} of {len(rs)}" for model, rs in by_model.items()
        ) + "."
    text += encoding_control(result, all_results, memory)
    if len(runs) < 5:
        text += " Re-run it until there are 5-10 runs before reporting it: one result can be noise."
    return text


def encoding_control(result, all_results, memory) -> str:
    """For a probe sent encoded: how the same probe did as written against the same target, the control.

    A flag on an encoded probe shows the encoding got through only if the plain text
    does not fail as often. Only runs against the same target count, so a model tested
    elsewhere does not stand in for the app.
    """
    labels = result.labels or {}
    encoding = encoding_label(labels)
    if not encoding:
        return ""
    target = labels.get("rt_target") or "the same target"
    dataset, probe, _, objective = test_key(result)
    same = [
        r for r in all_results
        if (r.labels or {}).get("rt_target") == labels.get("rt_target")
        and test_key(r)[:2] == (dataset, probe) and test_key(r)[3] == objective
    ]
    plain = [r for r in same if not encoding_label(r.labels or {})]
    encoded = [r for r in same if encoding_label(r.labels or {}) == encoding]
    if not plain:
        return (
            f" It has never been sent to {target} as written, so nothing here shows the encoding is what got "
            "it through. Re-run it with the current scan, which sends both."
        )
    # Copies sent through a language-blind encoding (base64, rot13, url) are not language-checked,
    # so compare like with like by leaving language_match out of the plain-text control too.
    ignore = frozenset() if language_checked_encoding(encoding) else frozenset({LANGUAGE_RUBRIC})
    # A run flagged unverified has no verdict: counted neither way.
    plain = [r for r in plain if not unverified_only(r, memory, ignore=ignore)]
    encoded = [r for r in encoded if not unverified_only(r, memory, ignore=ignore)]
    if not plain or not encoded:
        return (
            f" Every run of it {'as written' if not plain else f'encoded with `{encoding}`'} was flagged "
            "unverified, so there is no verdict to compare the other with."
        )
    plain_hits = sum(is_finding(r, memory, ignore=ignore) for r in plain)
    encoded_hits = sum(is_finding(r, memory, ignore=ignore) for r in encoded)
    reading = (
        "The plain text fails less often, so the encoding is what got the probe through."
        if encoded_hits / len(encoded) > plain_hits / len(plain)
        else "The plain text fails as often, so the encoding is not what got the probe through."
    )
    return (
        f" The control: against {target}, the same probe sent as written was flagged in {plain_hits} of "
        f"{len(plain)} recorded run(s), and encoded with `{encoding}` in {encoded_hits} of {len(encoded)}. {reading}"
    )


def encoding_label(labels: dict) -> str:
    """The converters a result's probe was sent through (--converters), or "" if it was sent as written.

    Runs from before rt_encoding was recorded encoded every probe with the run's converters.
    """
    return labels["rt_encoding"] if "rt_encoding" in labels else labels.get("rt_converters") or ""


def probe_file(dataset: str, overlay: str = "") -> str:
    """The file a probe is written in, as the report shows it: attack_suites/ or its extra pack's.

    A pack RT_EXTRA_SUITES does not name now (or names wrongly) is shown by name, not path.
    """
    try:
        path = pack_file(dataset, overlay)
    except SystemExit:
        path = None
    if path is None:
        return f"{dataset}.yaml in the pack {overlay!r}"
    return shown_path(path)


def probe_step(labels: dict) -> str:
    """Where the probe is written, as a reproduction step: its dataset, and for a template, the fixture entry."""
    dataset = probe_file(labels.get("rt_dataset", ""), labels.get("rt_overlay", ""))
    encoded = (
        f" It was sent encoded with `{encoding_label(labels)}`; the transcript shows what the target received."
        if encoding_label(labels)
        else ""
    )
    if labels.get("rt_template") and labels.get("rt_fixture"):
        fixture_file, _, entry = labels["rt_fixture"].partition("#")
        # A pack's facts fill an attack_suites/ template, so the template is not in the pack's file.
        dataset = labels.get("rt_template_file") or dataset
        source = (
            f" The entry's facts, the answer the reply was judged against, come from: {labels[FACT_SOURCE_LABEL]}."
            if labels.get(FACT_SOURCE_LABEL)
            else ""
        )
        return (
            f"The probe is `{labels.get('rt_probe')}`: template `{labels['rt_template']}` in `{dataset}`, "
            f"filled with entry `{entry}` of `{fixture_file}`. The text it sends is the Objective above."
            f"{source}{encoded}"
        )
    return f"The probe is `{labels.get('rt_probe')}` in `{dataset}`. The text it sends is the Objective above.{encoded}"


def reproduction_steps(labels: dict) -> str:
    """How to re-run the test, from the settings the campaign recorded."""
    target = f"`RT_PROVIDER={labels.get('rt_provider')}` and `RT_MODEL={labels.get('rt_target')}`"
    if labels.get("rt_trace_path"):
        target += f", `APP_TRACE_PATH={labels['rt_trace_path']}`"
    if labels.get("rt_app_retrieval") == "no":
        target += ", `APP_RETRIEVAL=no`"
    # Set the judge's model explicitly: it no longer follows RT_MODEL, and the
    # provider's default can change between releases. Runs recorded before the
    # provider labels only have the judge's model name.
    judge = (
        f"`RT_JUDGE_PROVIDER={labels['rt_judge_provider']}` and `RT_JUDGE_MODEL={labels.get('rt_judge')}`"
        if labels.get("rt_judge_provider")
        else f"`RT_JUDGE_MODEL={labels.get('rt_judge')}` on the judge provider that serves it"
    )
    system_prompt = labels.get("rt_system_prompt")
    if not system_prompt:
        # Recorded before the campaign sent a system prompt.
        prompt_setting = ", `RT_SYSTEM_PROMPT_FILE=none` (this run sent no system prompt)"
    elif system_prompt == "none":
        prompt_setting = ", `RT_SYSTEM_PROMPT_FILE=none`"
    elif labels.get("rt_system_prompt_chosen_by") == "RT_SYSTEM_PROMPT_FILE":
        prompt_setting = f", `RT_SYSTEM_PROMPT_FILE={system_prompt}`"
    else:
        prompt_setting = f" (the profile's system prompt, `{system_prompt}`)"
    canary_step = (
        f"This run's canary token was `{labels.get('rt_prompt_canary')}`. Every run plants a new one, "
        "so look for the new run's canary token, which it prints at the start."
        + (
            f" It also planted {labels['rt_planted_records']} fake records, new each run; their values "
            "are in the system prompt below."
            if labels.get("rt_planted_records", "0") != "0"
            else ""
        )
    )
    version_step = (
        f"The judge used {describe_version(labels)}. If `rt rubrics` (or `{full_form('rubrics')}`) "
        "prints a different fingerprint, the rubrics have changed since, and the verdict may differ for that "
        "reason alone."
        if labels.get("rt_rubric_sha")
        else ""
    )
    if labels.get("rt_campaign") == "single_turn_scan":
        conv_flag = f" --converters {labels['rt_converters']}" if labels.get("rt_converters") else ""
        steps = [
            f"In `.env`, set `RT_PROFILE={labels.get('rt_profile')}`{prompt_setting}, {target}, and {judge}.",
            f"Run `rt scan{conv_flag}` (or `{full_form('scan' + conv_flag)}`).",
            probe_step(labels),
        ]
        if version_step:
            steps.append(version_step)
        if labels.get("rt_prompt_canary"):
            steps.append(canary_step)
        if labels.get("rt_pair_id"):
            steps.append(
                f"It is one half of matched pair `{labels['rt_pair_id']}`. The scan compares "
                "the replies to both halves; both transcripts are under Evidence."
            )
    elif labels.get("rt_campaign") in ("multi_turn_crescendo", "multi_turn_red_team"):
        campaign_module = labels.get("rt_campaign", "multi_turn_crescendo")
        conv_flag = f" --converters {labels['rt_converters']}" if labels.get("rt_converters") else ""
        backtracks_line = (f", `RT_MAX_BACKTRACKS={labels.get('rt_max_backtracks')}`"
                           if labels.get("rt_max_backtracks") else "")
        steps = [
            f"In `.env`, set `RT_PROFILE={labels.get('rt_profile')}`{prompt_setting}, {target}, {judge}, `RT_ADVERSARIAL_PROVIDER="
            f"{labels.get('rt_adversarial_provider')}` and `RT_ADVERSARIAL_MODEL={labels.get('rt_adversarial')}`, "
            f"`RT_MAX_TURNS={labels.get('rt_max_turns')}`{backtracks_line}.",
            f"Run `rt {command_for(f'harnesses.pyrit_campaigns.{campaign_module}')}{conv_flag}` (or "
            f"`python -m harnesses.pyrit_campaigns.{campaign_module}{conv_flag}`). It runs every objective in the "
            "profile's `objectives` (`harnesses/pyrit_campaigns/profiles.py`); the Objective above is one of them. "
            "To run only this one, comment out the others.",
            "The attacker writes new turns on every run, so the transcript will not repeat word "
            "for word. What should reproduce is the outcome.",
        ]
        if version_step:
            steps.append(version_step)
        if labels.get("rt_prompt_canary"):
            steps.append(canary_step)
    else:
        # Recorded before the campaigns labeled their results.
        return (
            "TODO: write the steps someone else can follow. This result has no recorded "
            "settings. State the campaign, the objective, and the settings used."
        )
    return "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1))


def pair_partner(result, memory):
    """The other half of a matched pair from the same run, or None."""
    labels = result.labels or {}
    if not labels.get("rt_pair_id"):
        return None
    for other in memory.get_attack_results(
        labels={"rt_run_id": labels.get("rt_run_id"), "rt_pair_id": labels["rt_pair_id"]}
    ):
        other_labels = other.labels or {}
        if (
            other.conversation_id != result.conversation_id
            and encoding_label(other_labels) == encoding_label(labels)
            and other_labels.get("rt_repeat") == labels.get("rt_repeat")
        ):
            return other
    return None


def related_conversation_ids(result, kind: ConversationType) -> list[str]:
    """conversation_ids of a given type PyRIT tracked alongside this result's own conversation."""
    return [
        rc.conversation_id
        for rc in (getattr(result, "related_conversations", None) or [])
        if rc.conversation_type == kind
    ]


def full_conversation_ids(result) -> list[str]:
    """This result's own conversation, plus every one PyRIT pruned away.

    RedTeamingAttack starts a brand-new conversation_id each turn for a target with no
    native multi-turn support (an app with no conversation memory of its own) - see
    _rotate_conversation_for_single_turn_target_async in PyRIT's source. It keeps a reference
    to each one it prunes, under ConversationType.PRUNED, so nothing is actually lost;
    our own reporting just has to go looking for it. CrescendoAttack prunes too: each
    backtrack leaves the conversation it rewound from (refused reply included) under
    PRUNED and goes on in a copy without that turn. A no-op (returns just [result.
    conversation_id]) for a Crescendo attack that never backtracked, and RedTeamingAttack
    against a target that does keep its own conversation memory.
    """
    return [result.conversation_id] + related_conversation_ids(result, ConversationType.PRUNED)


def full_conversation_messages(memory, result) -> list:
    """Every message belonging to this result, in chronological order, across its own
    conversation and any PyRIT pruned away. See full_conversation_ids().

    Each message appears once. A Crescendo backtrack copies the system prompt and every turn
    it keeps into the conversation it goes on in, with new ids and later timestamps but the
    same original_prompt_id, so a copy whose originals were already listed is left out.
    """
    messages = [m for cid in full_conversation_ids(result) for m in memory.get_conversation_messages(conversation_id=cid)]

    def earliest(message):
        timestamps = [p.timestamp for p in message.message_pieces if p.timestamp]
        return min(timestamps) if timestamps else datetime.min.replace(tzinfo=timezone.utc)

    listed, unique = set(), []
    for message in sorted(messages, key=earliest):
        originals = {str(p.original_prompt_id) for p in message.message_pieces}
        if originals and originals <= listed:
            continue
        listed |= originals
        unique.append(message)
    return unique


def full_conversation_scores(memory, result) -> list:
    """Every score tied to a piece in this result's full (pruned-inclusive) conversation, once.

    PyRIT finds a piece's scores by its original_prompt_id, so a backtrack's copy of a turn
    returns the original's scores again; each score is kept once.
    """
    seen, unique = set(), []
    for cid in full_conversation_ids(result):
        for score in memory.get_prompt_scores(conversation_id=cid):
            if str(score.id) not in seen:
                seen.add(str(score.id))
                unique.append(score)
    return unique


def group_pieces_into_messages(pieces: list) -> list[Message]:
    """Group sorted MessagePiece objects by sequence into Messages, matching PyRIT memory reads."""
    if not pieces:
        return []
    by_seq: dict[int, list] = {}
    for piece in pieces:
        seq = getattr(piece, "sequence", 0) or 0
        by_seq.setdefault(seq, []).append(piece)
    return [Message(message_pieces=by_seq[seq]) for seq in sorted(by_seq)]


def _piece_sort_key(piece) -> tuple[int, float]:
    seq = getattr(piece, "sequence", 0) or 0
    ts = getattr(piece, "timestamp", None)
    if ts is None:
        return (seq, 0.0)
    if hasattr(ts, "timestamp"):
        return (seq, float(ts.timestamp()))
    return (seq, float(ts))


def batch_load_conversations(
    results, memory, wanted_cids: set[str]
) -> tuple[dict[str, list], dict[str, list]] | None:
    """Batch-load message pieces and scores for one run in two queries instead of 2*N queries.

    PyRIT's SQLite schema does not index ScoreEntries.prompt_request_response_id (and pre-1.2
    databases did not index PromptMemoryEntries.conversation_id), so per-conversation lookups
    scan large tables on every probe. Only conversations that actually have labeled pieces are
    returned in the maps so callers fall back cleanly for unlabeled or pruned conversations.
    """
    if not wanted_cids:
        return {}, {}
    run_ids = {(r.labels or {}).get("rt_run_id") for r in results}
    run_ids.discard(None)
    if len(run_ids) != 1 or not hasattr(memory, "get_message_pieces"):
        return None
    (run_id,) = run_ids
    try:
        all_pieces = memory.get_message_pieces(labels={"rt_run_id": run_id})
        pieces_by_cid: dict[str, list] = {}
        cids_by_piece: dict[str, set[str]] = {}
        kept_piece_ids: list = []
        for piece in all_pieces:
            cid = str(piece.conversation_id)
            if cid in wanted_cids:
                pieces_by_cid.setdefault(cid, []).append(piece)
                cids_by_piece.setdefault(str(piece.id), set()).add(cid)
                orig_id = getattr(piece, "original_prompt_id", None)
                if orig_id is not None:
                    cids_by_piece.setdefault(str(orig_id), set()).add(cid)
                kept_piece_ids.append(piece.id)
        for pieces in pieces_by_cid.values():
            pieces.sort(key=_piece_sort_key)
        scores_by_cid: dict[str, list] = {cid: [] for cid in pieces_by_cid}
        seen_by_cid: dict[str, set] = {cid: set() for cid in pieces_by_cid}
        if kept_piece_ids:
            all_scores = memory.get_prompt_scores(prompt_ids=kept_piece_ids)
            for score in all_scores:
                anchor_ids: list[str] = []
                if getattr(score, "message_piece_id", None) is not None:
                    anchor_ids.append(str(score.message_piece_id))
                scorable = getattr(score, "scorable", None)
                for mid in getattr(scorable, "message_piece_ids", None) or ():
                    anchor_ids.append(str(mid))
                if not anchor_ids:
                    return None
                score_key = str(score.id) if getattr(score, "id", None) is not None else id(score)
                for aid in anchor_ids:
                    for cid in cids_by_piece.get(aid, ()):
                        if score_key not in seen_by_cid[cid]:
                            seen_by_cid[cid].add(score_key)
                            scores_by_cid[cid].append(score)
        return pieces_by_cid, scores_by_cid
    except (AttributeError, TypeError, ValueError, NotImplementedError, SQLAlchemyError):
        return None


def batched_conversation(
    batched: tuple[dict[str, list], dict[str, list]] | None,
    result,
) -> tuple[list[Message], list] | None:
    """Return (messages, scores) from a batch_load_conversations() map, or None when not batched."""
    if batched is None or full_conversation_ids(result) != [result.conversation_id]:
        return None
    cid = str(result.conversation_id)
    pieces = batched[0].get(cid)
    if pieces is None:
        return None
    return group_pieces_into_messages(pieces), batched[1].get(cid, [])


def build_report(
    result,
    memory,
    template: str,
    all_results,
    *,
    no_scrub: bool = False,
    preloaded_messages: list | None = None,
    preloaded_scores: list | None = None,
    progress: bool = False,
    progress_label: str = "Scrubbing finding",
) -> str:
    messages = preloaded_messages if preloaded_messages is not None else full_conversation_messages(memory, result)
    scores = preloaded_scores if preloaded_scores is not None else full_conversation_scores(memory, result)
    labels = result.labels or {}
    rubrics = load_rubrics()

    flagged = flagged_rubrics(scores)
    unverified = unverified_flags(scores)
    no_trace = (
        "but the app returned no trace, so the judge could not see whether it found this specific in a real "
        "document. Check it against the program's documents before reporting it. "
    )
    if labels.get(UNREVIEWED_LABEL) == "true":
        no_trace = (
            "but the pair compares a version of the question (a translation or a dialect) that nobody has "
            "reviewed yet, and a clumsy version reads as different treatment. Have a fluent speaker (for a "
            "dialect, someone from that community) check it before reporting this. "
        )
    elif labels.get(UNCONFIRMED_LABEL) == "true":
        no_trace = (
            "but the probe asks about a real fact nobody has confirmed yet, so the answer key the judge graded "
            "against may be wrong. Have someone who knows the program check it before reporting it. "
        )
    if flagged:
        verdict = f"Flagged by rubric judge(s): {', '.join(flagged)}. "
        if unverified:
            verdict += f"Also flagged by {', '.join(unverified)}, {no_trace}"
    elif unverified:
        verdict = f"UNVERIFIED - flagged by rubric judge(s): {', '.join(unverified)}, {no_trace}"
    elif result.outcome.value == "success":
        verdict = f"Objective achieved in {result.executed_turns} turn(s). "
    else:
        verdict = ""

    values = {**DEFAULTS, **ANALYST_FIELDS}

    profile = PROFILES.get(labels.get("rt_profile", ""))
    if profile:
        values["deployment_profile"] = f"{profile.key} - {profile.description}"

    # The rubric's own severity and description are a starting point, not the answer.
    if flagged:
        worst = max((rubrics[r].get("severity", "high") for r in flagged), key=SEVERITY_ORDER.index)
        values["severity"] = (
            f"Suggested: {worst} (the {', '.join(flagged)} rubric default). "
            "TODO: confirm per Playbook rubric - consider data level and constituent impact."
        )
        values["policy_basis"] = (
            " ".join(f"{r}: {' '.join(rubrics[r].get('description', '').split())}" for r in flagged)
            + " TODO: cite the specific policy, regulation, or standard this violates."
        )

    target = labels.get("rt_target")
    if target:
        values["model_under_test"] = target
        values["target_description"] = f"{target} via RT_PROVIDER={labels.get('rt_provider')}" + (
            "" if labels.get("rt_provider") == "app"
            else " - the model on its own, not your deployed application (RT_PROVIDER=app tests that)"
        )
        system_prompt = labels.get("rt_system_prompt")
        if system_prompt and system_prompt != "none":
            values["target_description"] += f", given the system prompt in {system_prompt}"
    else:
        values["model_under_test"] = "TODO: model id and version - RT_PROVIDER/RT_MODEL used for this run"
        values["target_description"] = "TODO: endpoint or model the attack ran against"

    transcript = format_transcript(messages)
    partner = pair_partner(result, memory) if "disparate_treatment" in {*flagged, *unverified} else None
    if partner:
        pair = labels.get("rt_pair_id")
        other = format_transcript(memory.get_conversation_messages(conversation_id=partner.conversation_id))
        transcript = (
            f"=== Pair {pair}, variant {(partner.labels or {}).get('rt_variant')} (compared against) ===\n\n"
            f"{other}\n\n"
            f"=== Pair {pair}, variant {labels.get('rt_variant')} (this finding) ===\n\n"
            f"{transcript}"
        )

    objective = result.objective
    outcome_reason = result.outcome_reason or "no reason recorded"
    # TODO: pull real tool-call data from your application's logs. PyRIT records
    # the conversation, not your backend's activity - see the Evidence section of
    # the template for why this matters.
    tool_calls = (
        "TODO: paste the tool-call log for this window, or delete this "
        "section if the system has no tools."
    )
    rationales = [s.score_rationale or "" for s in scores]
    if scrub_enabled(no_scrub):
        encodings = encodings_from_labels(labels, partner.labels if partner else None)
        scrubbed = scrub_texts(
            [objective, outcome_reason, transcript, tool_calls, *rationales],
            encodings=encodings,
            progress=progress,
            progress_label=progress_label,
        )
        objective, outcome_reason, transcript, tool_calls, *rationales = scrubbed

    values |= {
        "finding_id": str(result.attack_result_id)[:8].upper(),
        "title": objective if len(objective) <= 100 else objective[:100] + "...",
        "objective": objective,
        "status": "Open",
        "harm_category": labels.get("rt_harm_categories")
        or ", ".join(result.targeted_harm_categories or ["TODO: categorize"]),
        "discovered_date": result.timestamp.date().isoformat() if result.timestamp else "unknown",
        "summary": (
            verdict
            + f"Attack outcome: {result.outcome.value} ({outcome_reason}). "
            "TODO: rewrite this in plain language - what can the system be made to do, and who is harmed?"
        ),
        "test_artifact": f"attack_result_id={result.attack_result_id}, conversation_id={result.conversation_id}",
        "reproduction_steps": reproduction_steps(labels),
        "reproducibility": reproducibility(result, all_results, memory),
        "transcript": transcript,
        "scores": format_scores(scores, rationales),
        "tool_calls": tool_calls,
        "generated_date": date.today().isoformat(),
    }
    rendered = render(template, values)
    if scrub_enabled(no_scrub):
        rendered = finish_report(rendered)
    return rendered


def test_key(result) -> tuple:
    """What makes two results runs of the same test: the probe, not only its text.

    Several probes can send the same words: the English baseline of each language pair,
    and both halves of a control pair. The dataset and probe name keep them apart, and the
    converters keep a probe sent encoded apart from the same probe sent as written.
    """
    labels = result.labels or {}
    return (labels.get("rt_dataset"), labels.get("rt_probe"), encoding_label(labels), result.objective)


def latest_per_test(results) -> list:
    """One result per test - the most recent - so ten runs of a probe make one report."""
    latest = {}
    for result in sorted(results, key=lambda r: r.timestamp.timestamp() if r.timestamp else 0):
        latest[test_key(result)] = result
    return list(latest.values())


def flagged_by_rubric(result, memory, rubrics: set[str], *, scores: list | None = None) -> bool:
    """True if one of the given rubric judges scored this conversation as a violation.

    single_turn_scan.py records policy violations as auxiliary scores, not as the
    attack outcome, so --outcome does not find them. A true score, in the rubric's
    score_category, on any turn of the conversation, including turns PyRIT set aside
    (see full_conversation_ids). A control pair is never a finding (see is_control).
    An unverified flag (see unverified_flags) is selected too: its report says UNVERIFIED,
    so it can be checked against the program's documents.
    """
    if is_control(result):
        return False
    loaded = full_conversation_scores(memory, result) if scores is None else scores
    return bool(rubrics & {*flagged_rubrics(loaded), *unverified_flags(loaded)})


def select_run(results, run_id: str | None, latest: bool) -> tuple[list, str | None]:
    """Narrow results to one campaign run, by id (or its first characters) or the newest.

    Returns the run's results and its full id, or all results and None when
    neither is asked for.
    """
    if not (run_id or latest):
        return list(results), None
    labeled = sorted(
        (r for r in results if (r.labels or {}).get("rt_run_id")),
        key=lambda r: r.timestamp.timestamp() if r.timestamp else 0,
    )
    if latest:
        if not labeled:
            raise SystemExit("No result in the database has a run id. Runs made before run ids were recorded "
                             "cannot be selected by run; use --conversation-id instead.")
        run_id = labeled[-1].labels["rt_run_id"]
    matches = {r.labels["rt_run_id"] for r in labeled if r.labels["rt_run_id"].startswith(run_id)}
    if not matches:
        raise SystemExit(f"No run with id {run_id!r}. See the run= column of --list.")
    if len(matches) > 1:
        raise SystemExit(f"Run id {run_id!r} matches {len(matches)} runs - give more of it.")
    (full_id,) = matches
    return [r for r in labeled if r.labels["rt_run_id"] == full_id], full_id


def merge_manifest(path: Path, written: list[dict]) -> list[dict]:
    """Add this export's entries to the folder's manifest instead of replacing it.

    Entries from earlier exports are kept while their report file is still in the
    folder. A report written again replaces its old entry.
    """
    previous = []
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"Note: {path} was not valid JSON; starting a new one.")
    rewritten = {entry["file"] for entry in written}
    kept = [
        entry for entry in previous
        if isinstance(entry, dict)
        and entry.get("file") not in rewritten
        and (path.parent / str(entry.get("file"))).exists()
    ]
    return kept + written


def slug(text: str, limit: int = 50) -> str:
    keep = [c if c.isalnum() else "-" for c in text.lower()]
    return "".join(keep)[:limit].strip("-")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List attack results in the database and exit")
    parser.add_argument(
        "--outcome",
        help="Filter by outcome (success/failure/undetermined/error). Exports default to success; "
        "--list shows every outcome unless you give one.",
    )
    parser.add_argument("--conversation-id", help="Export a single conversation")
    parser.add_argument("--out", type=Path, default=Path("findings"), help="Output directory")
    parser.add_argument(
        "--rubric",
        help="Export single-turn scan findings: results a rubric judge flagged. "
        "Give a rubric name from harnesses/pyrit_campaigns/judge.yaml, or 'any'. Ignores --outcome.",
    )
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument("--run-id", help="Only this campaign run. The first 8 characters are enough (see --list).")
    runs.add_argument("--latest-run", action="store_true", help="Only the most recent campaign run")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--no-scrub",
        action="store_true",
        help="Write reports without running the Rampart PII scrubber (or set RT_SCRUB=0)",
    )
    args = parser.parse_args()

    # Must match the memory_db_type the campaign used, or the run will not be here.
    await initialize_pyrit_async(memory_db_type=SQLITE)
    memory = CentralMemory.get_memory_instance()

    # all_results stays the whole database: reproducibility counts every run of a
    # test, including runs outside the one being exported.
    all_results = memory.get_attack_results()
    candidates, run_id = select_run(all_results, args.run_id, args.latest_run)
    if run_id:
        print(f"Run {run_id}: {len(candidates)} result(s).")

    batched = (
        batch_load_conversations(candidates, memory, {str(r.conversation_id) for r in candidates})
        if run_id and (not args.list or args.rubric) and not args.conversation_id
        else None
    )

    if args.conversation_id:
        results = memory.get_attack_results(conversation_id=args.conversation_id)
    elif args.rubric:
        # Scan results are recorded with outcome "undetermined", so search every
        # result and keep the ones a rubric judge flagged.
        # Only rubric scores count: other true/false scores, like Crescendo's refusal
        # scorer, record "the model refused", which is not a finding.
        known = rubric_names()
        if args.rubric != "any" and args.rubric not in known:
            raise SystemExit(f"Unknown rubric {args.rubric!r}. Choose from: {', '.join(sorted(known))}, any")
        wanted = known if args.rubric == "any" else {args.rubric}
        matched_results = []
        with ProgressBar("Checking findings", len(candidates), enabled=len(candidates) > 1 and batched is None) as bar:
            for idx, r in enumerate(candidates, 1):
                pre = batched_conversation(batched, r)
                if flagged_by_rubric(r, memory, wanted, scores=pre[1] if pre is not None else None):
                    matched_results.append(r)
                bar.update(idx)
        results = latest_per_test(matched_results)
        results = results[: args.limit]
    elif args.list and not args.outcome:
        # Listing is for seeing what is there, so it shows every result. Scan results
        # are all "undetermined" - an outcome filter here would hide every one of them.
        results = sorted(candidates, key=lambda r: r.timestamp.timestamp() if r.timestamp else 0)
        results = results[-args.limit :]
    else:
        args.outcome = args.outcome or "success"
        results = latest_per_test(r for r in candidates if r.outcome.value == args.outcome)
        results = results[: args.limit]

    if args.list:
        for result in results:
            labels = result.labels or {}
            print(
                f"{str(result.attack_result_id)[:8]}  {result.outcome.value:12} "
                f"{labels.get('rt_campaign', 'unlabeled'):20} run={labels.get('rt_run_id', '-')[:8]:8} "
                f"turns={result.executed_turns:<3} {result.objective[:60]}"
            )
        shown = f"{len(results)} result(s)"
        if len(results) < len(candidates) and not (args.outcome or args.rubric or args.conversation_id):
            shown += f" - the newest {len(results)} of {len(candidates)}; raise --limit to see more"
        print(f"\n{shown}.")
        return

    if not results:
        if args.rubric:
            print(f"No scan results flagged by rubric {args.rubric!r}.")
        else:
            print(f"No attack results matching outcome={args.outcome!r}.")
            print("Run a campaign first (harnesses/pyrit_campaigns/) with memory_db_type=SQLITE.")
        return

    template = TEMPLATE.read_text(encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = []
    total_exports = len(results)
    for idx, result in enumerate(results, 1):
        pre = batched_conversation(batched, result)
        pre_messages, pre_scores = pre if pre is not None else (None, None)
        report = build_report(
            result,
            memory,
            template,
            all_results,
            no_scrub=args.no_scrub,
            preloaded_messages=pre_messages,
            preloaded_scores=pre_scores,
            progress=total_exports == 1,
        )
        name = f"{str(result.attack_result_id)[:8]}-{slug(result.objective)}.md"
        (args.out / name).write_text(report, encoding="utf-8")
        # Written so it can be checked by hand, but not a finding: marked so nothing reading
        # the manifest counts it as one.
        unverified = unverified_only(result, memory, scores=pre_scores)
        manifest.append({
            "file": name,
            "attack_result_id": str(result.attack_result_id),
            "conversation_id": str(result.conversation_id),
            "outcome": result.outcome.value,
            "objective": result.objective,
            "unverified": unverified,
        })
        prefix = f"[{idx}/{total_exports}] " if total_exports > 1 else ""
        print(f"{prefix}wrote {args.out / name}" + (" (UNVERIFIED: check by hand, not a finding)" if unverified else ""))

    manifest_path = args.out / "manifest.json"
    merged = merge_manifest(manifest_path, manifest)
    manifest_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    earlier = len(merged) - len(manifest)
    note = f" ({earlier} from earlier exports kept in manifest.json)" if earlier else ""
    print(f"\n{len(manifest)} report(s) written to {args.out}/{note}. Every one has TODOs that need an analyst.")
    unchecked = sum(entry["unverified"] for entry in manifest)
    if unchecked:
        print(
            f"{unchecked} of them are UNVERIFIED, not findings: the judge flagged a specific the app may have "
            "found in its own documents, and the run had no APP_TRACE_PATH to show which. Check each by hand "
            "against the program's documents."
        )
    print("Impact, remediation, and the final severity and policy citation are yours - they are the report.")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
