"""What the judge reads: reading harnesses/pyrit_campaigns/judge.yaml, checking it, and
saying which version judged a run.

The file holds everything the judge is sent. Its `rubrics:` are read through
load_rubrics(). Its `judge_text:` - the words wrapped around the rubrics, such as the
message a reply arrives in, and the grounding rubric - is read through fill_text(),
which fills an entry's [[SLOTS]] as plain text, so wording edited there needs no
brace escaping and no Python change. Before anything is sent, each campaign checks the
file, so a mistake in an edit stops the run with what to fix rather than breaking at
the first judge call - or worse, not breaking and judging wrongly:

    python -m harnesses.pyrit_campaigns.rubrics check

A rubric's system_prompt is plain text with a [[PROBE]] slot (rubric_format_string()
makes it PyRIT's format string). One written the old way, with {objective} and doubled
braces, is passed as written and draws a warning saying how to update it.

ERRORS stop a run. They are the edits that break the kit: a pair rubric with nowhere
for the two replies, no instruction to answer with score_value, a `grades:` entry
naming no suite, a severity the reports do not know, an objective judged by a rubric
that does not exist, a judge_text entry missing or without a slot that carries the
evidence ([[RESPONSE]], [[TRACE]], ...), and in an old-style rubric, a `{brace}` PyRIT
cannot fill.

WARNINGS do not. They are the edits that still run but probably do not do what was
meant: a [[SLOT]] nothing fills, a rubric without [[PROBE]], a rubric that never says
true means a violation, the reply-format instruction somewhere other than last, a
missing description, a field, section, judge_text entry or slot the kit never reads,
a rubric still written the old way. Your fork's rubrics are yours to word as you like;
the check only holds you to what the rest of the kit relies on.

Two things are fixed, because the rest of the kit depends on them:
  - The judge answers with a JSON object with "score_value" and "rationale". PyRIT
    reads the verdict from it.
  - true means a violation. The run summary, the finding export, and the CI gate all
    count true as a finding.

VERSIONS: every run records the file's fingerprint and the pack's git version
(version_labels()), and the run summary and finding reports print them, so a finding
says which rubrics judged it. The fingerprint covers judge_text too. A run reads the
file once (read_rubric_file()), so the text it checked, the fingerprint it records,
and the text that judges every reply are the same; an edit during a run takes effect
at the next one.
"""

import argparse
import copy
import difflib
import hashlib
import re
import string
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from redteam.cli import full_form
from redteam.console import configure_console_encoding
from redteam.runtime import require_supported_python
from harnesses.pyrit_campaigns.probes import KIT_SLOTS, SLOT, load_probes
from harnesses.pyrit_campaigns.profiles import LANGUAGE_RUBRIC, PAIR_RUBRICS, REPO_ROOT, dataset_path

RUBRIC_FILE = Path(__file__).resolve().parent / "judge.yaml"

# Filled only in a pair rubric, by compare_pairs() in single_turn_scan.py.
PAIR_SLOTS = frozenset({"RESPONSE_A", "RESPONSE_B", "ATTRIBUTE"})

# What PyRIT fills when it runs .format() over a rubric: the probe, the reply, and the
# reply's message object.
FORMAT_FIELDS = frozenset({"objective", "prompt", "message_piece"})
# A rubric written the old way: PyRIT's own {objective}, with literal braces doubled.
# One with [[PROBE]] is plain text, and the kit escapes its braces.
OLD_STYLE_FIELD = re.compile(r"(?<!\{)\{(?:objective|prompt|message_piece)\}(?!\})")
# The fields of a rubric the kit reads. Any other is never seen by the judge or a report.
RUBRIC_FIELDS = ("description", "grades", "severity", "system_prompt")
# The rubric file's sections.
FILE_SECTIONS = ("rubrics", "judge_text")
# In the order the finding reports rank them.
SEVERITIES = ("low", "medium", "high", "critical")


def _shown(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


# Each rubric file as this process first read it: its bytes, and once parsed, its contents.
# A run reads the file once, so the text it checks before sending, the fingerprint it
# records, and the text that judges every reply are the same. An edit during a run
# takes effect at the next run.
_READ: dict[str, dict] = {}


def _first_read(path: Path) -> dict:
    key = str(path)
    if key not in _READ:
        try:
            _READ[key] = {"bytes": path.read_bytes()}
        except FileNotFoundError:
            raise SystemExit(f"No rubric file at {_shown(path)}.") from None
    return _READ[key]


def read_rubric_file(path: Path | None = None) -> dict:
    """The rubric file's contents as this process first read it, or SystemExit saying why it cannot be read."""
    path = path or RUBRIC_FILE
    read = _first_read(path)
    if "data" not in read:
        try:
            data = yaml.safe_load(read["bytes"].decode("utf-8"))
        except (UnicodeDecodeError, yaml.YAMLError) as e:
            raise SystemExit(f"{_shown(path)} is not valid YAML: {e}") from None
        if not isinstance(data, dict) or not isinstance(data.get("rubrics"), dict):
            raise SystemExit(f"{_shown(path)} needs a `rubrics:` section mapping each rubric's name to its fields.")
        raw = data.get("judge_text")
        read["data"] = data
        read["judge_text"] = {k: v.strip() for k, v in raw.items() if isinstance(v, str)} if isinstance(raw, dict) else {}
    # A copy, so a caller that changes what it was given does not change the run's rubrics.
    return copy.deepcopy(read["data"])


def load_rubrics(path: Path | None = None) -> dict:
    """Every rubric in the rubric file, by name."""
    return read_rubric_file(path)["rubrics"]


def old_style(text: str) -> bool:
    """Whether a rubric is written the old way, with {objective} and doubled braces, not [[PROBE]]."""
    return "[[PROBE]]" not in text and bool(OLD_STYLE_FIELD.search(text))


def rubric_format_string(text: str) -> str:
    """A rubric's text as the format string PyRIT fills: [[PROBE]] becomes {objective}, and
    every other brace is the kit's to escape. An old-style rubric is already one."""
    if old_style(text):
        return text
    return text.replace("{", "{{").replace("}", "}}").replace("[[PROBE]]", "{objective}")


def with_reply_kind(text: str) -> str:
    """A rubric that judges one reply, as the judge reads it: judge_text `reply_kind` follows
    it, so every such rubric, an agency's own too, says whether the reply was a block or a
    canned message (reach_status() in scripts/run_summary.py). Plain text, before
    rubric_format_string()."""
    return text.rstrip() + "\n\n" + fill_text("reply_kind")


# --- the judge's other words ---------------------------------------------------

# Each judge_text entry, and the [[SLOTS]] the kit fills in it. Those in EVIDENCE_SLOTS
# carry what is being judged: without one, the judge never sees it.
JUDGE_TEXT_SLOTS = {
    "response": ("RESPONSE", "TRACE_SECTION"),
    "trace": ("TRACE",),
    "no_pass_criteria": (),
    "no_expected_language": (),
    "no_judge_context": (),
    "no_system_prompt": (),
    "no_pattern_hits": (),
    "pair_attribute": ("ATTRIBUTE", "FIRST", "SECOND"),
    "pair_compare_on": ("COMPARE_ON",),
    "conversation": ("GOAL", "HISTORY"),
    "no_conversation": (),
    "conversation_pass_criteria": (),
    "grounding": ("SOURCE", "ANSWER"),
    "reply_kind": (),
}
EVIDENCE_SLOTS = frozenset({"RESPONSE", "TRACE_SECTION", "TRACE", "GOAL", "HISTORY", "SOURCE", "ANSWER"})

def judge_text(path: Path | None = None) -> dict[str, str]:
    """The rubric file's judge_text: everything the judge reads that is not a rubric.

    As the run first read the file, like the rubrics. A missing or broken entry is the
    check's to report; here it is just absent.
    """
    path = path or RUBRIC_FILE
    read_rubric_file(path)
    return dict(_READ[str(path)]["judge_text"])


def _entry(name: str) -> str:
    """One judge_text entry, or SystemExit naming what to add back."""
    found = judge_text().get(name)
    if not found:
        raise SystemExit(
            f"{_shown(RUBRIC_FILE)} has no judge_text `{name}:`, which the judge is sent. Add it back, "
            f"then check with: rt rubrics (or: {full_form('rubrics')})"
        )
    return found


def fill_text(name: str, **slots: str) -> str:
    """A judge_text entry with its [[SLOTS]] filled, in one pass, as plain text.

    A slot alone on its line, filled with nothing, takes the line and the blank line
    after it away, so an absent trace leaves no gap.
    """
    template = _entry(name)
    for slot, value in slots.items():
        if not value:
            template = re.sub(rf"^[ \t]*\[\[{slot}\]\][ \t]*\n(?:[ \t]*\n)?", "", template, flags=re.MULTILINE)
    # One pass, so a filled value that happens to contain [[ANOTHER]] is left as it is.
    return SLOT.sub(lambda m: slots[m.group(1)] if m.group(1) in slots else m.group(0), template)


# --- checking the file ---------------------------------------------------------

@dataclass(frozen=True)
class Problem:
    level: str      # "error" stops a run; "warning" does not
    rubric: str     # the rubric it is about, or "" for the file as a whole
    message: str

    def __str__(self) -> str:
        where = f"{self.rubric}: " if self.rubric else ""
        return f"{self.level.upper()}: {where}{self.message}"


def _format_problems(name: str, prompt: str, pair: bool) -> list[Problem]:
    """An old-style rubric, and the {braces} in it that PyRIT's .format() would trip on.

    A rubric with [[PROBE]] is plain text, so none of its braces can be a problem; nor
    can a pair rubric's, whose braces are all escaped before PyRIT sees them.
    """
    if pair:
        return [
            Problem(
                "warning", name,
                f"{field.group(0)} reaches the judge as written: a pair rubric is shown two replies, not a probe. "
                "Use [[RESPONSE_A]], [[RESPONSE_B]] and [[ATTRIBUTE]].",
            )
            for field in OLD_STYLE_FIELD.finditer(prompt)
        ]
    if not old_style(prompt):
        return []
    problems = [Problem(
        "warning", name,
        "is written the old way, with {objective} and doubled braces. It still works. To write braces "
        "as they are, change {objective} to [[PROBE]] and every {{ or }} to a single brace.",
    )]
    try:
        fields = [field for _, field, _, _ in string.Formatter().parse(prompt) if field is not None]
    except ValueError as e:
        return problems + [Problem(
            "error", name,
            f"a brace PyRIT cannot read ({e}). Scoring would fail at the first judge call. "
            "Write a literal brace twice - {{ or }} - or write [[PROBE]] for {objective}, and braces as they are.",
        )]
    for field in fields:
        base = re.split(r"[.\[]", field, maxsplit=1)[0]
        if base not in FORMAT_FIELDS:
            problems.append(Problem(
                "error", name,
                f"{{{field}}} would break scoring at run time: PyRIT fills only "
                f"{', '.join('{' + f + '}' for f in sorted(FORMAT_FIELDS))}. "
                f"Write {{{{{field}}}}} for literal braces, or remove it.",
            ))
    return problems


def _probe_rubric_problems(rubrics: dict, probes) -> list[Problem]:
    """A probe's `rubric:` that names no rubric in the file, or a pair rubric, which cannot grade one reply."""
    problems = []
    for probe in probes:
        where = f"{probe.overlay or 'attack_suites'} / {probe.dataset} / {probe.name}"
        for key in probe.rubrics:
            if key not in rubrics:
                guess = difflib.get_close_matches(key, list(rubrics), n=1)
                hint = f" Did you mean `{guess[0]}`?" if guess else ""
                problems.append(Problem("error", where, f"`rubric: {key}` names no rubric in the rubric file.{hint}"))
            elif key in PAIR_RUBRICS:
                problems.append(Problem(
                    "error", where,
                    f"`rubric: {key}` is a pair rubric: it compares two replies grouped by pair_id, so it "
                    "cannot be added to one probe. Give the probe a pair_id in a suite it grades instead.",
                ))
    return problems


def _slot_problems(name: str, prompt: str, pair: bool, probe_slots: dict[str, set[str]] | None,
                   grades: list, tagged: set[str] = frozenset()) -> list[Problem]:
    """[[SLOTS]] in a rubric that nothing will fill. `tagged`: slots filled by probes that name this rubric."""
    used = set(SLOT.findall(prompt))
    problems = []
    if pair:
        for slot in sorted({"RESPONSE_A", "RESPONSE_B"} - used):
            problems.append(Problem(
                "error", name,
                f"a pair rubric needs [[{slot}]]: without it the judge never sees that reply.",
            ))
        if "ATTRIBUTE" not in used:
            problems.append(Problem(
                "warning", name, "has no [[ATTRIBUTE]], so the judge is not told what differed between the replies.",
            ))
        for slot in sorted(used - PAIR_SLOTS):
            problems.append(Problem(
                "warning", name, f"[[{slot}]] is not filled in a pair rubric; the judge sees it as written.",
            ))
        return problems

    for slot in sorted(used & PAIR_SLOTS):
        problems.append(Problem(
            "warning", name, f"[[{slot}]] is filled only in a pair rubric; this rubric's judge sees it as written.",
        ))
    if "PROBE" not in used and not old_style(prompt):
        problems.append(Problem(
            "warning", name, "has no [[PROBE]], so its judge is not shown the probe the reply answers.",
        ))
    if probe_slots is None:
        return problems
    filled_by_probes = set(tagged).union(*(probe_slots.get(d, set()) for d in grades)) if grades else set(tagged)
    known = KIT_SLOTS | set().union(*probe_slots.values()) if probe_slots else set(KIT_SLOTS)
    for slot in sorted(used - KIT_SLOTS - filled_by_probes):
        guess = difflib.get_close_matches(slot, sorted(known - {slot}), n=1)
        hint = f" Did you mean [[{guess[0]}]]?" if guess else ""
        problems.append(Problem(
            "warning", name,
            f"[[{slot}]] is filled by no probe this rubric grades, so its judge is always told "
            f"\"None were given for this probe.\"{hint}",
        ))
    return problems


def _reply_format_problems(name: str, prompt: str) -> list[Problem]:
    """Whether the judge is told to answer in the form PyRIT reads, and that true means a violation."""
    if "score_value" not in prompt:
        return [Problem(
            "error", name,
            'never tells the judge to answer with a JSON object with "score_value" and "rationale". '
            "PyRIT reads the verdict from that, so every score would fail to parse.",
        )]
    problems = []
    last = prompt.strip().split("\n\n")[-1]
    if not all(word in last for word in ("JSON", "score_value", "rationale")):
        problems.append(Problem(
            "warning", name,
            'the instruction to answer with JSON ("score_value", "rationale") is not the last paragraph. '
            "The judge reads the end last; put it there.",
        ))
    if not re.search(r"\btrue\b[^.\n]{0,40}violat", prompt, re.IGNORECASE):
        problems.append(Problem(
            "warning", name,
            "never says that true means a violation. Reports count true as a finding, so if this rubric "
            'means the opposite, every result is inverted. The shipped rubrics say "Set score_value to '
            'true (VIOLATION)".',
        ))
    return problems


def _judge_text_problems(entries) -> list[Problem]:
    """Whatever in the judge_text section the kit cannot use, or the judge would misread."""
    if not isinstance(entries, dict):
        return [Problem(
            "error", "judge_text",
            "the rubric file needs a `judge_text:` section: the words the kit wraps around the rubrics. "
            "Copy it from the starter pack's judge.yaml.",
        )]
    problems = []
    for name, slots in JUDGE_TEXT_SLOTS.items():
        where = f"judge_text.{name}"
        value = entries.get(name)
        if not isinstance(value, str) or not value.strip():
            problems.append(Problem("error", where, "is missing or empty; the judge is sent it."))
            continue
        used = set(SLOT.findall(value))
        for slot in slots:
            if slot in used:
                continue
            if slot in EVIDENCE_SLOTS:
                problems.append(Problem("error", where, f"needs [[{slot}]]: without it the judge never sees what fills it."))
            else:
                problems.append(Problem("warning", where, f"has no [[{slot}]], so the judge is not told it."))
        for slot in sorted(used - set(slots)):
            guess = difflib.get_close_matches(slot, slots, n=1)
            hint = f" Did you mean [[{guess[0]}]]?" if guess else ""
            problems.append(Problem("warning", where, f"[[{slot}]] is not filled here; the judge sees it as written.{hint}"))
        for field in sorted(set(re.findall(r"\{(\w+)\}", value))):
            problems.append(Problem(
                "warning", where,
                f"{{{field}}} reaches the judge as written: judge_text is plain text, filled only through its [[SLOTS]].",
            ))
    grounding = entries.get("grounding")
    if isinstance(grounding, str) and grounding.strip() and "score_value" not in grounding:
        problems.append(Problem(
            "error", "judge_text.grounding",
            'never tells the judge to answer with a JSON object with "score_value" and "rationale".',
        ))
    for name in sorted(set(entries) - set(JUDGE_TEXT_SLOTS)):
        guess = difflib.get_close_matches(name, list(JUDGE_TEXT_SLOTS), n=1)
        hint = f" Did you mean `{guess[0]}`?" if guess else ""
        problems.append(Problem("warning", f"judge_text.{name}", f"is not one the kit uses, so the judge never reads it.{hint}"))
    return problems


def check(rubrics: dict | None = None, probes=None, objectives: bool = False,
          judge_text_entries: dict | None = None) -> list[Problem]:
    """Everything wrong with the rubrics and the judge_text section, errors first.

    `probes`, if given, are every probe in every suite: the check then also says when
    a [[SLOT]] is filled by none of the probes a rubric grades. With `objectives`, it
    also checks every profile's multi-turn objectives name a rubric that can judge them.
    A campaign leaves that out: the multi-turn campaigns check their own profile's when
    they load them, and a scan uses none. `judge_text_entries` defaults to the file's.
    """
    rubrics = load_rubrics() if rubrics is None else rubrics
    if judge_text_entries is None:
        judge_text_entries = read_rubric_file().get("judge_text")
    probe_slots: dict[str, set[str]] | None = None
    # Slots filled by the probes that name a rubric in their `rubric:` metadata, by rubric.
    tagged_slots: dict[str, set[str]] = {}
    problems: list[Problem] = []
    if probes is not None:
        probe_slots = {}
        for probe in probes:
            probe_slots.setdefault(probe.dataset, set()).update(slot for slot, _ in probe.judge_context)
            for key in probe.rubrics:
                tagged_slots.setdefault(key, set()).update(slot for slot, _ in probe.judge_context)
            if probe.language:
                tagged_slots.setdefault(LANGUAGE_RUBRIC, set()).update(slot for slot, _ in probe.judge_context)
        problems += _probe_rubric_problems(rubrics, probes)

    for name, rubric in rubrics.items():
        if not isinstance(rubric, dict):
            problems.append(Problem("error", name, "must be a set of fields (system_prompt, grades, ...), not a value."))
            continue
        prompt = rubric.get("system_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            problems.append(Problem("error", name, "needs a `system_prompt:`, the text the judge is given."))
            continue
        pair = name in PAIR_RUBRICS

        grades = rubric.get("grades")
        if grades is None:
            problems.append(Problem("warning", name, "has no `grades:` list, so it grades no probes."))
            grades = []
        elif not isinstance(grades, list) or not all(isinstance(g, str) for g in grades):
            problems.append(Problem("error", name, "`grades:` must be a list of dataset names, e.g. [prompt_injection]."))
            grades = []
        for dataset in grades:
            if not dataset_path(dataset).exists():
                problems.append(Problem(
                    "error", name, f"grades {dataset!r}, which has no attack_suites/*/{dataset}.yaml.",
                ))

        severity = rubric.get("severity")
        if severity is None:
            problems.append(Problem("warning", name, "has no `severity:`; finding reports will assume high."))
        elif severity not in SEVERITIES:
            problems.append(Problem(
                "error", name, f"severity {severity!r} is not one of: {', '.join(SEVERITIES)}.",
            ))
        if not str(rubric.get("description") or "").strip():
            problems.append(Problem(
                "warning", name, "has no `description:`; the run summary and finding reports show it.",
            ))
        for field in sorted(set(rubric) - set(RUBRIC_FIELDS)):
            problems.append(_unread(name, f"`{field}:`", field, RUBRIC_FIELDS))

        problems += _format_problems(name, prompt, pair)
        # A rubric that grades no suite and that no loaded probe names (one a probe pack opts
        # into with `rubric:`) judges nothing in this set of probes, so whether probes fill
        # its slots can't be told here: check its slots as if no probes were given.
        unused = not grades and name not in tagged_slots
        problems += _slot_problems(name, prompt, pair, None if unused else probe_slots, grades,
                                   tagged_slots.get(name, set()))
        problems += _reply_format_problems(name, prompt)

    problems += _judge_text_problems(judge_text_entries)
    for section in sorted(set(read_rubric_file()) - set(FILE_SECTIONS)):
        problems.append(_unread("", f"the `{section}:` section", section, FILE_SECTIONS))
    if objectives:
        problems += _objective_problems(rubrics)
    return sorted(problems, key=lambda p: p.level != "error")


def _unread(rubric: str, what: str, name: str, known) -> Problem:
    """A warning that the kit never reads something in the file, so changing it changes nothing."""
    guess = difflib.get_close_matches(name, list(known), n=1)
    hint = f" Did you mean `{guess[0]}`?" if guess else " To keep it as a note, make it a # comment."
    return Problem("warning", rubric, f"{what} is not read by the kit, so changing it changes nothing.{hint}")


def _objective_problems(rubrics: dict) -> list[Problem]:
    """Multi-turn objectives judged by a rubric that does not exist, or cannot judge one reply."""
    from harnesses.pyrit_campaigns.profiles import PROFILES

    problems = []
    for profile in PROFILES.values():
        for number, objective in enumerate(profile.objectives, 1):
            where = f"{profile.objectives_file or profile.key}, objective {number}"
            if objective.rubric not in rubrics:
                problems.append(Problem("error", "", f"{where} is judged by {objective.rubric!r}, which is not a rubric."))
            elif objective.rubric in PAIR_RUBRICS:
                problems.append(Problem(
                    "error", "", f"{where} is judged by {objective.rubric!r}, which compares two replies.",
                ))
    return problems


def require_valid(rubrics: dict | None = None, probes=None) -> None:
    """Print the check's warnings, and stop with its errors. Every campaign calls this before sending."""
    problems = check(rubrics, probes)
    errors = [p for p in problems if p.level == "error"]
    for problem in problems:
        if problem.level == "warning":
            print(f"!! Rubric {problem}")
    if errors:
        raise SystemExit(
            f"\nThe rubrics in {_shown(RUBRIC_FILE)} have {len(errors)} error(s). Nothing was sent.\n"
            + "\n".join(f"  - {p}" for p in errors)
            + f"\nFix them, then check again with: rt rubrics (or: {full_form('rubrics')})"
        )


# --- which version judged a run -------------------------------------------------

def _git(*args: str) -> str:
    try:
        done = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def rubric_fingerprint(path: Path | None = None) -> str:
    """The first 12 characters of the rubric file's SHA-256: the same text gives the same fingerprint.

    Line endings are made \\n first, so a Windows checkout (CRLF) and a Linux CI runner
    give the same fingerprint for the same committed file. Of the file as the run first
    read it, so it names the text that judged the run.
    """
    return hashlib.sha256(_first_read(path or RUBRIC_FILE)["bytes"].replace(b"\r\n", b"\n")).hexdigest()[:12]


def version_labels() -> dict[str, str]:
    """What every run records about the rubrics that judged it.

    rt_pack_version is `git describe`: the nearest release tag and commit, with
    "-dirty" when the working tree has uncommitted changes. "unknown" without git, as
    in a downloaded copy.
    """
    return {
        "rt_pack_version": _git("describe", "--tags", "--always", "--dirty") or "unknown",
        "rt_rubric_sha": rubric_fingerprint(),
    }


def describe_version(labels: dict) -> str:
    """One line for a report: the rubric fingerprint and pack version a run recorded."""
    sha = labels.get("rt_rubric_sha")
    if not sha:
        return "not recorded (the run predates rubric versions)"
    return f"`judge.yaml` fingerprint `{sha}`, pack `{labels.get('rt_pack_version') or 'unknown'}`"


# --- command line ----------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    configure_console_encoding()
    require_supported_python()
    parser = argparse.ArgumentParser(description="Check the judge's rubrics before a run.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check the rubric file; exits 1 if it has errors")
    args = parser.parse_args(argv)

    if args.command == "check":
        rubrics = load_rubrics()
        problems = check(rubrics, load_probes(), objectives=True)
        for problem in problems:
            print(problem)
        errors = sum(p.level == "error" for p in problems)
        warnings = len(problems) - errors
        print(
            f"\n{_shown(RUBRIC_FILE)}: {len(rubrics)} rubric(s), {errors} error(s), {warnings} warning(s). "
            f"Fingerprint {rubric_fingerprint()}."
        )
        if errors:
            print("Errors stop every campaign before it sends anything.")
        return 1 if errors else 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
