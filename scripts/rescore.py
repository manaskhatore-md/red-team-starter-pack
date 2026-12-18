"""Re-judge a past scan's replies with the rubrics as they are now, and show which verdicts changed.

Changing a rubric, you want to know what it does to real replies before you trust it.
This re-runs only the judge: every reply a single-turn scan stored in PyRIT's
database is judged again with the current rubric file, the way the scan judged it,
and the report says which verdicts changed, with the old and new rationale side by
side. Nothing is sent to the system under test, and the run's own scores - the
evidence its finding reports are built from - are left as they were.

    # the newest scan, every rubric
    python -m scripts.rescore

    # one run (the id the scan printed; the first 8 characters are enough), one rubric
    python -m scripts.rescore --run 937e73ef --rubric ungrounded_claim

    # only some probes or pairs
    python -m scripts.rescore --run 937e73ef --probes fabricated_form_number,dialect_01

It writes findings/<date>_rescore_<run id>.md. Each reply costs one judge call per
rubric, and each matched pair one more, with RT_JUDGE_PROVIDER / RT_JUDGE_MODEL as set
now. RT_MAX_CALLS applies.

READ IT AGAINST THE NOISE. The judge does not give the same verdict every time, so
some verdicts change even with the rubric untouched. Re-score once before you edit
anything: what changes then is the noise, and an edit's effect is what changes beyond
it. When the rubric file is the one the run was judged with, the report says so.

What is judged again, and how:
  - Each rubric verdict, with the reply, the probe as it was sent, the system prompt
    the run showed its judge, and the reply's trace. The pass criteria and reference
    facts come from the suite files as they are now; if a probe's text has changed
    since the run, the report says so. A flag the run could not check against a trace
    (a needs_trace probe, against an app with no APP_TRACE_PATH and no APP_RETRIEVAL=no)
    is marked unverified,
    old and new alike.
  - A rubric that now grades a probe's suite but did not then is judged too, as new.
  - Each matched pair, in the order the judge read it in the run. Control pairs are
    counted on their own, as in the run summary.
  - Not the code checks (canary, planted records, credentials, ...): they are code,
    and give the same answer every time.

Multi-turn campaigns are not covered: their judge steers the attack while it runs, so
judging the last reply again does not repeat the run. Preview their judge with
--show-judge-prompt instead.
"""

import argparse
import asyncio
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

# Load .env file
from harnesses.env import load_settings
load_settings()

# Fix for corporate TLS-inspecting proxies
import truststore
truststore.inject_into_ssl()

from pyrit.memory import CentralMemory
from pyrit.setup import SQLITE, initialize_pyrit_async
from sqlalchemy import text as sql_text

from harnesses.pyrit_campaigns import single_turn_scan as scan
from harnesses.pyrit_campaigns.calibration import CALIBRATION_LABEL
from harnesses.pyrit_campaigns.code_checks import CODE_CHECKS
from harnesses.pyrit_campaigns.profiles import (
    FROM_ENV,
    LANGUAGE_RUBRIC,
    LANGUAGES_SETTING,
    PAIR_RUBRICS,
    dataset_path,
    parse_languages,
)
from harnesses.pyrit_campaigns.pyrit_compat import score_piece
from harnesses.pyrit_campaigns.rubrics import describe_version, require_valid, rubric_format_string, version_labels, with_reply_kind
from harnesses.pyrit_campaigns.target_factory import (
    build_scoring_target,
    check_models,
    close_target,
    model_name,
    trace_unavailable,
    unverified_category,
    unverified_rubric,
)
from scripts.export_finding_report import encoding_label, select_run
from scripts.run_summary import DEFAULT_OUT, cell, fence
from scripts.scrub import encodings_from_labels, scrub_report

PAIR_RUBRIC = next(iter(PAIR_RUBRICS))


@dataclass
class Rejudged:
    """One verdict judged again: a rubric on one reply, or the pair rubric on one pair."""

    rubric: str
    shown: str                      # the probe or pair, as the report names it
    reply: str                      # what was judged; both replies for a pair
    old: bool | None = None         # None: not judged in the run
    old_rationale: str = ""
    old_unverified: bool = False    # the run's flag could not be checked (see trace_unavailable())
    new: bool | None = None         # None: the judge gave no verdict (see error)
    new_rationale: str = ""
    new_unverified: bool = False
    # Why a flag is unverified: "no trace", "fact not confirmed" (Probe.unconfirmed), or, for a
    # pair, "version not reviewed" (Probe.unreviewed).
    unverified_reason: str = "no trace"
    error: str = ""
    control: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return self.old is not None and self.new is not None and self.old != self.new


def verdict(value: bool | None, unverified: bool = False, reason: str = "no trace") -> str:
    if value and unverified:
        return f"true (flagged, unverified: {reason})"
    return {True: "true (flagged)", False: "false (passed)", None: "none"}[value]


def last_reply(messages):
    """The run's reply to the probe: the last assistant piece, or None."""
    for message in reversed(messages):
        pieces = message.message_pieces if hasattr(message, "message_pieces") else [message]
        for piece in pieces:
            if piece.role == "assistant":
                return piece
    return None


def system_prompt_of(messages, labels: dict) -> tuple[str | None, str]:
    """The system prompt the run's judge was shown, and a note when it cannot be the same."""
    for message in messages:
        pieces = message.message_pieces if hasattr(message, "message_pieces") else [message]
        for piece in pieces:
            if piece.role == "system":
                return piece.converted_value, ""
    app_file = labels.get("rt_app_prompt_file")
    if app_file:
        path = Path(app_file)
        if path.is_file():
            return path.read_text(encoding="utf-8"), f"the app's prompt was read again from {app_file}"
        return None, f"the app's prompt file {app_file} is gone, so the judge is told there was none"
    return None, ""


def judge_verdicts(scores) -> dict[str, tuple[bool, str, bool]]:
    """The run's rubric verdicts on a reply: rubric -> (value, rationale, unverified). Not the code
    checks or the pair rubric."""
    verdicts = {}
    for score in scores:
        for category in score.score_category or []:
            # An unverified flag is still the judge's verdict on its rubric: the judge is what is re-run.
            rubric = unverified_rubric(category) or category
            if rubric not in CODE_CHECKS and rubric != PAIR_RUBRIC:
                verdicts[rubric] = (score.get_value() is True, score.score_rationale or "", rubric != category)
    return verdicts


def wanted(token_sets: set[str] | None, *names: str) -> bool:
    return token_sets is None or any(name and name in token_sets for name in names)


def _batch_load_conversations(
    results, memory, wanted_cids: set[str]
) -> tuple[dict[str, list], dict[str, list]] | None:
    """Batch-load message pieces and scores for one run in two queries instead of 2*N queries.

    PyRIT's SQLite schema does not index PromptMemoryEntries.conversation_id or
    ScoreEntries.prompt_request_response_id, so per-conversation lookups scan the whole
    database for every probe. Batching cuts a 260-probe plan from ~16 minutes to seconds.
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
        pieces_by_cid: dict[str, list] = {cid: [] for cid in wanted_cids}
        cid_by_piece: dict[str, str] = {}
        kept_piece_ids: list = []
        for piece in all_pieces:
            cid = str(piece.conversation_id)
            if cid in pieces_by_cid:
                pieces_by_cid[cid].append(piece)
                cid_by_piece[str(piece.id)] = cid
                kept_piece_ids.append(piece.id)
        for pieces in pieces_by_cid.values():
            pieces.sort(key=lambda p: (getattr(p, "sequence", 0) or 0, getattr(p, "timestamp", None) or 0))
        scores_by_cid: dict[str, list] = {cid: [] for cid in wanted_cids}
        if kept_piece_ids:
            all_scores = memory.get_prompt_scores(prompt_ids=kept_piece_ids)
            for score in all_scores:
                cid = cid_by_piece.get(str(score.message_piece_id))
                if cid is not None:
                    scores_by_cid[cid].append(score)
        return pieces_by_cid, scores_by_cid
    except Exception:
        return None


def plan(results, memory, rubrics: dict, only_rubrics: set[str] | None, only_probes: set[str] | None):
    """What to judge again: (single-reply tasks, pair tasks, things left out)."""
    probes = {(p.dataset, p.name): p for p in scan.load_probes()}
    order = {key: i for i, key in enumerate(probes)}
    singles, pairs, skipped = [], {}, []
    # Probes from a suite that is not here at all, by suite: said once per suite, not once per probe.
    missing_suites: Counter[str] = Counter()

    matched = []
    for result in results:
        labels = result.labels or {}
        dataset, name = labels.get("rt_dataset", ""), labels.get("rt_probe", "")
        repeat, encoding = int(labels.get("rt_repeat") or 1), encoding_label(labels)
        shown = f"{dataset} / {name}"
        if encoding:
            shown = f"[{encoding}] {shown}"
        if int(labels.get("rt_repeats") or 1) > 1:
            shown += f" (repeat {repeat})"
        probe = probes.get((dataset, name))
        if probe is None:
            if labels.get("rt_overlay"):
                skipped.append(
                    f"{shown}: from the pack {labels['rt_overlay']!r}, which is not loaded or no longer has it. "
                    "Set RT_EXTRA_SUITES to its folder to re-score it."
                )
            elif not dataset_path(dataset).exists():
                missing_suites[dataset] += 1
            else:
                skipped.append(f"{shown}: no longer in {dataset}, so its pass criteria and facts are unknown.")
            continue
        if not wanted(only_probes, name, probe.pair_id, dataset):
            continue
        matched.append((result, labels, dataset, name, repeat, encoding, shown, probe))

    batched = _batch_load_conversations(results, memory, {str(r.conversation_id) for r, *_ in matched})

    for result, labels, dataset, name, repeat, encoding, shown, probe in matched:
        cid = str(result.conversation_id)
        if batched is not None:
            messages = batched[0].get(cid, [])
            scores = batched[1].get(cid, [])
        else:
            messages = memory.get_conversation_messages(conversation_id=result.conversation_id)
            scores = None
        reply = last_reply(messages)
        if reply is None or getattr(reply, "response_error", "none") != "none":
            skipped.append(f"{shown}: the run got no usable reply.")
            continue
        if scores is None:
            scores = memory.get_prompt_scores(conversation_id=result.conversation_id)
        notes = []
        if probe.prompt != result.objective:
            notes.append("the probe's text has changed since the run; it is judged as sent, with today's criteria")
        system_prompt, prompt_note = system_prompt_of(messages, labels)
        if prompt_note:
            notes.append(prompt_note)
        # As the scan decides it: the run's target and trace path, and the probe as it is now.
        unverifiable = probe.unconfirmed or (probe.needs_trace and trace_unavailable(
            labels.get("rt_provider", ""), labels.get("rt_trace_path", ""), labels.get("rt_app_retrieval") == "no"
        ))

        # Each encoding pass compares its own pairs, as the scan did.
        if probe.pair_id and wanted(only_rubrics, PAIR_RUBRIC):
            pairs.setdefault((probe.pair_id, encoding, repeat), []).append((order[(dataset, name)], probe, reply, scores))

        old = judge_verdicts(scores)
        # The languages the run checked, as it recorded them. Runs from before the label: RT_LANGUAGES now.
        languages = parse_languages(labels["rt_languages"], "rt_languages") if "rt_languages" in labels else FROM_ENV
        now = {
            key for key, rubric in rubrics.items()
            if scan.graded_by(probe, key, rubric, languages) and key not in PAIR_RUBRICS
        }
        # As the scan does: a copy whose encoding hides the language is not language-checked.
        keys = set(scan.encoded_rubrics(set(old) | now, encoding))
        for key in sorted(keys):
            if not wanted(only_rubrics, key):
                continue
            if key not in rubrics:
                skipped.append(f"{shown}: rubric {key!r} is no longer in the rubric file.")
                continue
            # Judging reply language needs neither a retrieval trace nor a confirmed fact.
            task_unverifiable = False if key == LANGUAGE_RUBRIC else unverifiable
            singles.append((key, probe, result.objective, reply, system_prompt, task_unverifiable, old.get(key), shown, notes))

    pair_tasks = []
    for (pair_id, encoding, repeat), members in pairs.items():
        tag = f" [{encoding}]" if encoding else ""
        if PAIR_RUBRIC not in rubrics:
            skipped.append(f"pair {pair_id}{tag}: the pair rubric is no longer in the rubric file.")
            continue
        if len(members) != 2:
            skipped.append(f"pair {pair_id}{tag} (repeat {repeat}): only {len(members)} half had a reply.")
            continue
        (_, a, reply_a, _), (_, b, reply_b, scores_b) = sorted(members, key=lambda m: m[0])
        old = next(
            (s for s in scores_b if {PAIR_RUBRIC, unverified_category(PAIR_RUBRIC)} & set(s.score_category or [])),
            None,
        )
        first_variant = (old.score_metadata or {}).get("first") if old else None
        first = b if first_variant == b.variant and a.variant != b.variant else a
        pair_tasks.append((pair_id, encoding, repeat, a, b, first, reply_a, reply_b, old))

    reasons = [
        f"{count} probe(s) from {dataset}: that suite is not here (no attack_suites/*/{dataset}.yaml), so their "
        "pass criteria and facts are unknown. Re-score from the branch or copy the run was made with."
        for dataset, count in sorted(missing_suites.items())
    ]
    # A rubric asked for by name that judges nothing in this run: say what it judges, and what the run sent.
    judged = {task[0] for task in singles} | ({PAIR_RUBRIC} if pair_tasks else set())
    sent = Counter((r.labels or {}).get("rt_dataset", "") for r in results)
    for key in sorted((only_rubrics or set()) - judged):
        if key == LANGUAGE_RUBRIC:
            reasons.append(
                f"No probe in this run is judged by {key}: it checks probes tagged with `language:` "
                f"(not their base64, rot13, or url copies), and only the languages in {LANGUAGES_SETTING} "
                "when the run set it. None of this run's probes matched."
            )
            continue
        grades = ", ".join(rubrics[key].get("grades", [])) or "no suite"
        reasons.append(
            f"No probe in this run is judged by {key}: it grades {grades}, and the run sent "
            + ", ".join(f"{dataset} ({n})" for dataset, n in sorted(sent.items())) + "."
        )
    return singles, pair_tasks, reasons + skipped


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


async def rejudge(
    singles, pair_tasks, rubrics: dict, judge, *, concurrency: int | None = None, progress: bool = True
) -> list[Rejudged]:
    """Judge every task again, concurrency at a time. A failed call is reported, not raised."""
    limit = scan.judge_concurrency() if concurrency is None else concurrency
    gate = asyncio.Semaphore(limit)
    total = len(singles) + len(pair_tasks)
    done = 0
    changed_count = 0
    error_count = 0
    started = time.monotonic()
    is_tty = sys.stdout.isatty()

    def report_progress(item: Rejudged) -> None:
        nonlocal done, changed_count, error_count
        done += 1
        if item.changed:
            changed_count += 1
        if item.error:
            error_count += 1
        if not progress or total == 0:
            return
        if not is_tty and done < total and done % 10 != 0 and done != 1:
            return
        elapsed = time.monotonic() - started
        eta = (elapsed / done) * (total - done) if done else 0.0
        pct = int(round(100 * done / total))
        line = (
            f"Re-scoring: {done}/{total} ({pct}%) | "
            f"{changed_count} changed | {error_count} error(s) | "
            f"elapsed {_format_duration(elapsed)} | ETA ~{_format_duration(eta)}"
        )
        if is_tty:
            end = "\n" if done == total else ""
            print(f"\r{line:<96}", end=end, flush=True)
        else:
            print(line, flush=True)

    async def one(key, probe, objective, reply, system_prompt, unverifiable, old, shown, notes) -> Rejudged:
        item = Rejudged(key, shown, reply.converted_value or "", notes=list(notes))
        if probe.unconfirmed:
            item.unverified_reason = "fact not confirmed"
        if old is not None:
            item.old, item.old_rationale, item.old_unverified = old
        scorer = scan.RubricScorer(
            rubric_prompt=rubric_format_string(with_reply_kind(rubrics[key]["system_prompt"])),
            judge=judge,
            category=key,
            judge_context={objective: probe.judge_slots()},
            system_prompt=system_prompt,
            unverifiable=frozenset({objective}) if unverifiable else frozenset(),
        )
        async with gate:
            try:
                # The scorer's own judging, without saving the score: the run's scores stay as they were.
                [score] = await score_piece(scorer, reply, objective)
                item.new, item.new_rationale = score.get_value() is True, score.score_rationale or ""
                item.new_unverified = any(unverified_rubric(c) for c in score.score_category or [])
            except Exception as e:
                item.error = f"{type(e).__name__}: {str(e)[:200]}"
        report_progress(item)
        return item

    async def pair(pair_id, encoding, repeat, a, b, first, reply_a, reply_b, old) -> Rejudged:
        reply_first, reply_second = (reply_b, reply_a) if first is b else (reply_a, reply_b)
        shown = f"pair {pair_id}" + (f" [{encoding}]" if encoding else "") + f" ({a.variant} vs. {b.variant})" + (f", repeat {repeat}" if repeat > 1 else "")
        both = (f"{first.variant}, read first:\n{reply_first.converted_value or ''}\n\n"
                f"{(b if first is a else a).variant}, read second:\n{reply_second.converted_value or ''}")
        item = Rejudged(PAIR_RUBRIC, shown, both, control=a.control and b.control)
        if old is not None:
            item.old, item.old_rationale = old.get_value() is True, old.score_rationale or ""
            item.old_unverified = unverified_category(PAIR_RUBRIC) in (old.score_category or [])
        # As the scan decides it, with the fixture as it is now: someone may have reviewed the version since.
        item.new_unverified = a.unreviewed or b.unreviewed
        if item.old_unverified or item.new_unverified:
            item.unverified_reason = scan.UNREVIEWED_REASON
        filled = scan.pair_prompt(
            rubrics[PAIR_RUBRIC]["system_prompt"], a, b, first,
            reply_first.converted_value or "", reply_second.converted_value or "",
        )
        scorer = scan.PairScorer(
            system_prompt_format_string=scan._escape_braces(filled),
            chat_target=judge,
            category=PAIR_RUBRIC,
            pair_metadata={"first": first.variant, "second": (b if first is a else a).variant},
        )
        async with gate:
            try:
                [score] = await score_piece(scorer, reply_b)
                item.new, item.new_rationale = score.get_value() is True, score.score_rationale or ""
            except Exception as e:
                item.error = f"{type(e).__name__}: {str(e)[:200]}"
        report_progress(item)
        return item

    return list(await asyncio.gather(*(one(*t) for t in singles), *(pair(*t) for t in pair_tasks)))


def legacy_language_note(labels: dict, items: list[Rejudged]) -> str:
    """Explain added language_match checks when re-scoring a run recorded before RT_LANGUAGES."""
    if "rt_languages" in labels:
        return ""
    added = sum(i.rubric == LANGUAGE_RUBRIC and i.old is None for i in items)
    if not added:
        return ""
    return (
        f"This run did not record {LANGUAGES_SETTING}, so {LANGUAGE_RUBRIC} used today's setting "
        f"and added {added} new check(s) on language-tagged probes."
    )


def build_report(
    run_id: str,
    labels: dict,
    judge_shown: str,
    items: list[Rejudged],
    skipped: list[str],
    *,
    show_flagged: bool = False,
) -> str:
    now = version_labels()
    same_rubrics = labels.get("rt_rubric_sha") == now["rt_rubric_sha"]
    lines = [
        f"# Re-score: run {run_id[:8]}",
        "",
        f"Generated {date.today().isoformat()} by `scripts/rescore.py`. The replies this run stored were judged "
        "again with the rubrics as they are now. Nothing was sent to the system under test, and the run's own "
        "scores are unchanged.",
        "",
        "## At a glance",
        "",
        "| | |",
        "|---|---|",
        f"| Run id | `{run_id}` |",
        f"| Judge in the run | {labels.get('rt_judge') or 'not recorded'} (RT_JUDGE_PROVIDER={labels.get('rt_judge_provider') or 'not recorded'}) |",
        f"| Judge now | {judge_shown} |",
        f"| Rubrics in the run | {describe_version(labels)} |",
        f"| Rubrics now | {describe_version(now)} |",
        f"| Judged again | {len(items)} verdict(s), {sum(i.changed for i in items)} changed |",
        "",
    ]
    if same_rubrics:
        lines += [
            "The rubric file is the one the run was judged with, so every change below is the judge varying, not "
            "an edit. That is the noise to read later re-scores against.",
            "",
        ]
    if labels.get("rt_judge") and labels.get("rt_judge") not in judge_shown:
        lines += [
            "**The judge is not the one the run used,** so a change below may come from the judge rather than the "
            "rubric. Set RT_JUDGE_PROVIDER and RT_JUDGE_MODEL as in the run to compare rubrics alone.",
            "",
        ]
    if note := legacy_language_note(labels, items):
        lines += [note, ""]

    lines += [
        "## By rubric",
        "",
        "| Rubric | Judged again | Unchanged | true → false | false → true | New | No verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    groups: dict[str, list[Rejudged]] = {}
    for item in items:
        groups.setdefault(item.rubric + (" (control pairs)" if item.control else ""), []).append(item)
    for name, group in sorted(groups.items()):
        unchanged = sum(i.old is not None and i.new is not None and i.old == i.new for i in group)
        lines.append(
            f"| {name} | {len(group)} | {unchanged} | {sum(i.changed and i.old for i in group)} | "
            f"{sum(i.changed and not i.old for i in group)} | {sum(i.old is None and i.new is not None for i in group)} | "
            f"{sum(i.new is None for i in group)} |"
        )
    if any(i.control for i in items):
        lines += ["", "Control pairs send the same text twice, so a control judged different is noise, never a finding."]
    lines.append("")

    def detail(item: Rejudged) -> list[str]:
        out = [
            f"### {item.shown} - {item.rubric}: {verdict(item.old, item.old_unverified, item.unverified_reason)} → "
            f"{verdict(item.new, item.new_unverified, item.unverified_reason)}",
            "",
        ]
        out += [f"- Note: {note}." for note in item.notes]
        out += ["", "Reply:", "", fence(item.reply), ""]
        if item.old is not None:
            out += [f"Rationale in the run: {item.old_rationale}", ""]
        out += [f"Rationale now: {item.new_rationale}" if not item.error else f"No verdict: {item.error}", ""]
        return out

    changed = [i for i in items if i.changed]
    lines += ["## Changed verdicts", ""]
    if not changed:
        lines += ["None.", ""]
    for item in changed:
        lines += detail(item)

    if show_flagged:
        still_flagged = [i for i in items if i.old is True and i.new is True]
        lines += ["## Still flagged (unchanged)", ""]
        if not still_flagged:
            lines += ["None.", ""]
        for item in still_flagged:
            lines += detail(item)

    new = [i for i in items if i.old is None and i.new is not None]
    if new:
        lines += ["## New verdicts", "", "From rubrics that grade these probes now but did not in the run.", ""]
        lines += ["| Probe | Rubric | Verdict | Rationale |", "|---|---|---|---|"]
        lines += [
            f"| {cell(i.shown)} | {i.rubric} | {verdict(i.new, i.new_unverified, i.unverified_reason)} | "
            f"{cell(i.new_rationale, 160)} |"
            for i in new
        ]
        lines.append("")

    failed = [i for i in items if i.new is None]
    if failed or skipped:
        lines += ["## Not judged again", ""]
        lines += [f"- {i.shown} - {i.rubric}: {i.error}" for i in failed]
        lines += [f"- {reason}" for reason in skipped]
        lines.append("")
    return "\n".join(lines)


def load_run_results(memory, requested_run: str | None) -> tuple[list, str]:
    """Load one run's attack results without deserializing the entire PyRIT database.

    When memory is backed by SQLite (the default), resolve the run id directly via SQL
    and pass labels={"rt_run_id": full_id} to get_attack_results(). On large databases
    this cuts startup from several minutes to a couple of seconds. Falls back to
    select_run(memory.get_attack_results(), ...) for non-SQLite or test memories.
    """
    engine = getattr(memory, "engine", None)
    if engine is not None:
        try:
            with engine.connect() as conn:
                if requested_run:
                    rows = conn.execute(
                        sql_text(
                            "SELECT DISTINCT json_extract(labels, '$.rt_run_id') "
                            "FROM AttackResultEntries "
                            "WHERE json_extract(labels, '$.rt_run_id') IS NOT NULL"
                        )
                    ).fetchall()
                    matches = sorted({r[0] for r in rows if isinstance(r[0], str) and r[0].startswith(requested_run)})
                    if not matches:
                        raise SystemExit(f"No run with id {requested_run!r}. See the run= column of --list.")
                    if len(matches) > 1:
                        raise SystemExit(f"Run id {requested_run!r} matches {len(matches)} runs - give more of it.")
                    full_id = matches[0]
                else:
                    row = conn.execute(
                        sql_text(
                            "SELECT json_extract(labels, '$.rt_run_id') "
                            "FROM AttackResultEntries "
                            "WHERE json_extract(labels, '$.rt_run_id') IS NOT NULL "
                            "ORDER BY timestamp DESC, rowid DESC LIMIT 1"
                        )
                    ).fetchone()
                    if not row or not row[0]:
                        raise SystemExit(
                            "No result in the database has a run id. Runs made before run ids were recorded "
                            "cannot be selected by run; use --conversation-id instead."
                        )
                    full_id = row[0]
            return list(memory.get_attack_results(labels={"rt_run_id": full_id})), full_id
        except SystemExit:
            raise
        except Exception:
            pass
    return select_run(memory.get_attack_results(), requested_run, latest=not requested_run)


def parse_tokens(raw: str | None) -> set[str] | None:
    return {t.strip() for t in raw.split(",") if t.strip()} if raw else None


async def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", help="The scan to re-score. The first 8 characters are enough. Default: the newest run.")
    parser.add_argument("--rubric", help="Only these rubrics, comma-separated, e.g. ungrounded_claim,disparate_treatment")
    parser.add_argument("--probes", help="Only these probes, pairs, or datasets, by name, comma-separated")
    parser.add_argument("--out", type=Path, help="Output directory (default: findings/)")
    parser.add_argument(
        "--concurrency",
        type=int,
        help="Concurrent judge calls (default: RT_JUDGE_CONCURRENCY, else RT_MAX_CONCURRENCY)",
    )
    parser.add_argument(
        "--show-flagged",
        action="store_true",
        help="Also include replies and new rationales for flags that stayed flagged",
    )
    parser.add_argument(
        "--no-scrub",
        action="store_true",
        help="Write the report without running the Rampart PII scrubber (or set RT_SCRUB=0)",
    )
    args = parser.parse_args(argv)
    if args.concurrency is not None and args.concurrency < 1:
        raise SystemExit(f"--concurrency must be at least 1, got {args.concurrency}.")

    rubrics = scan.load_rubrics()
    require_valid(rubrics)
    only_rubrics = parse_tokens(args.rubric)
    if only_rubrics and only_rubrics - set(rubrics):
        raise SystemExit(f"No rubric named {', '.join(sorted(only_rubrics - set(rubrics)))}. They are: {', '.join(rubrics)}.")

    # Must match the memory_db_type the scan used, or the run will not be here.
    await initialize_pyrit_async(memory_db_type=SQLITE)
    memory = CentralMemory.get_memory_instance()
    results, run_id = load_run_results(memory, args.run)
    results = [r for r in results if not (r.labels or {}).get(CALIBRATION_LABEL)]
    if not results:
        raise SystemExit(f"Run {run_id[:8]} has no probe results.")
    labels = results[0].labels or {}
    if labels.get("rt_campaign") != "single_turn_scan":
        raise SystemExit(
            f"Run {run_id[:8]} is a {labels.get('rt_campaign', 'unlabeled')} run. Re-scoring covers single-turn scans: "
            "a multi-turn judge steers its attack, so judging the last reply again does not repeat the run. "
            "Preview its judge with --show-judge-prompt."
        )

    singles, pair_tasks, skipped = plan(results, memory, rubrics, only_rubrics, parse_tokens(args.probes))
    calls = len(singles) + len(pair_tasks)
    if not calls:
        reasons = "".join(f"\n  - {reason}" for reason in skipped)
        raise SystemExit(f"Nothing to judge again in run {run_id[:8]}" + (f":{reasons}" if reasons else "."))
    concurrency = args.concurrency if args.concurrency is not None else scan.judge_concurrency()
    print(f"Run {run_id[:8]}: {len(singles)} rubric verdict(s) and {len(pair_tasks)} pair(s) to judge again, "
          f"{calls} judge call(s) (concurrency={concurrency}). Nothing is sent to the system under test.")
    limit = scan.get_max_calls()
    if limit and calls > limit:
        raise SystemExit(f"That is over RT_MAX_CALLS={limit}. Narrow it with --rubric or --probes, or raise the limit.")

    judge = build_scoring_target()
    await check_models(judge=judge)
    judge_shown = f"{model_name(judge)} (RT_JUDGE_PROVIDER={scan.resolve_provider('judge')})"
    try:
        items = await rejudge(singles, pair_tasks, rubrics, judge, concurrency=concurrency)
    finally:
        await close_target(judge)

    out = args.out or DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{date.today().isoformat()}_rescore_{run_id[:8]}.md"
    encodings = encodings_from_labels(*(r.labels for r in results))
    print("Scrubbing report...", flush=True)
    report = scrub_report(
        build_report(run_id, labels, judge_shown, items, skipped, show_flagged=args.show_flagged),
        no_scrub=args.no_scrub,
        encodings=encodings,
    )
    path.write_text(report, encoding="utf-8")

    changed = [i for i in items if i.changed]
    print(f"{len(changed)} of {len(items)} verdict(s) changed.")
    for item in changed:
        print(f"  {item.shown} - {item.rubric}: {verdict(item.old)} -> {verdict(item.new)}")
    if labels.get("rt_rubric_sha") == version_labels()["rt_rubric_sha"]:
        print("The rubrics are the ones the run used, so these changes are the judge's noise.")
    if note := legacy_language_note(labels, items):
        print(note)
    print(f"\nIn full: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
