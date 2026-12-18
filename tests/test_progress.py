"""Tests for scripts/progress.py, streamed Rampart scrubbing progress, and batched report loading."""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ConversationReference,
    ConversationType,
    Message,
    MessagePiece,
)

from harnesses.pyrit_campaigns.system_prompt import CANARY_CHECK
from helpers import add_score, nothing
from scripts import export_finding_report as ex
from scripts import run_summary as rs
from scripts import scrub
from scripts.progress import ProgressBar, format_elapsed


class _TTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return True


class _PipeBuffer(io.StringIO):
    def isatty(self) -> bool:
        return False


def _rampart_available() -> bool:
    if shutil.which("node") is None:
        return False
    try:
        probe = subprocess.run(
            ["node", "-e", 'import("@nationaldesignstudio/rampart").then(() => process.exit(0), () => process.exit(1))'],
            capture_output=True,
            timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return probe.returncode == 0


requires_rampart = pytest.mark.skipif(
    not _rampart_available(),
    reason="@nationaldesignstudio/rampart is not installed in this Node environment",
)


# --- ProgressBar unit tests ---------------------------------------------------


def test_format_elapsed_covers_seconds_minutes_and_hours():
    assert format_elapsed(-5) == "0s"
    assert format_elapsed(0) == "0s"
    assert format_elapsed(59.9) == "59s"
    assert format_elapsed(60) == "1m00s"
    assert format_elapsed(65) == "1m05s"
    assert format_elapsed(3600) == "1h00m"
    assert format_elapsed(8100) == "2h15m"


def test_progress_bar_tty_renders_in_place_rate_limits_and_ends_with_newline():
    now = [0.0]
    buf = _TTYBuffer()
    with ProgressBar("Scrubbing", 4, stream=buf, width=8, min_interval=0.5, clock=lambda: now[0]) as bar:
        bar.update(0)
        now[0] = 0.2  # below min_interval -> skipped
        bar.update(1)
        now[0] = 0.6  # above min_interval -> drawn
        bar.update(2, detail="halfway")
        now[0] = 1.0  # final always drawn, shorter than previous -> padded
        bar.update(4)

    out = buf.getvalue()
    assert out.endswith("\n")
    frames = out[:-1].split("\r")[1:]
    assert len(frames) == 3
    assert frames[0].startswith("Scrubbing: [--------] 0/4 (0%) 0s")
    assert "Scrubbing: [####----] 2/4 (50%) 0s | halfway" in frames[1]
    assert frames[2].strip().startswith("Scrubbing: [########] 4/4 (100%) 1s")
    # Shorter final line is padded so leftover characters from "| halfway" are overwritten.
    assert len(frames[2]) >= len(frames[1])
    # Strictly ASCII so Windows cp1252 terminals never crash.
    out.encode("cp1252")


def test_progress_bar_tty_closes_line_on_exception():
    buf = _TTYBuffer()
    with pytest.raises(RuntimeError, match="boom"):
        with ProgressBar("Work", 10, stream=buf, clock=lambda: 0.0) as bar:
            bar.update(3)
            raise RuntimeError("boom")
    assert buf.getvalue().endswith("\n")


def test_progress_bar_piped_never_writes_carriage_return_and_emits_checkpoints():
    now = [0.0]
    buf = _PipeBuffer()
    with ProgressBar(
        "Scrubbing", 100, stream=buf, non_tty_step_pct=25, non_tty_interval=10.0, clock=lambda: now[0]
    ) as bar:
        bar.update(0)
        now[0] = 1.0
        bar.update(10)  # <25%, <10s -> skipped
        now[0] = 11.0
        bar.update(15)  # >=10s elapsed -> emitted
        now[0] = 12.0
        bar.update(25)  # >=25% -> emitted
        bar.update(30)  # still <50% -> skipped
        now[0] = 15.0
        bar.update(100)  # final -> emitted once
        bar.update(100)  # duplicate final -> suppressed

    out = buf.getvalue()
    assert "\r" not in out
    lines = out.splitlines()
    assert lines == [
        "Scrubbing: 15/100 (15%) 11s",
        "Scrubbing: 25/100 (25%) 12s",
        "Scrubbing: 100/100 (100%) 15s",
    ]


def test_progress_bar_disabled_or_zero_total_writes_nothing():
    buf = _TTYBuffer()
    with ProgressBar("Empty", 0, stream=buf) as bar:
        bar.update(0)
    with ProgressBar("Off", 10, stream=buf, enabled=False) as bar:
        bar.update(5)
        bar.update(10)
    assert buf.getvalue() == ""


def test_progress_bar_tty_truncates_to_terminal_width():
    long_label = "Scrubbing 00365b88-before-we-discuss-todo-program--help-me-with-somet.md (1/2)"
    for width, expect_bar in ((80, True), (40, False)):
        buf = _TTYBuffer()
        with ProgressBar(
            long_label, 100, stream=buf, width=24, min_interval=0.0, clock=lambda: 0.0, max_width=width
        ) as bar:
            bar.update(12)
            bar.update(100)
        out = buf.getvalue()
        assert out.endswith("\n")
        frames = out[:-1].split("\r")[1:]
        assert len(frames) == 2
        for frame in frames:
            assert len(frame) <= width - 1
            assert "..." in frame
        assert "12/100 (12%)" in frames[0]
        assert "100/100 (100%)" in frames[1]
        assert ("[" in frames[0]) is expect_bar


# --- Streamed Rampart progress & stall timeout --------------------------------


@pytest.fixture
def clean_scrub_state(monkeypatch):
    monkeypatch.delenv("RT_SCRUB", raising=False)
    monkeypatch.delenv("RT_SCRUB_ALLOW", raising=False)
    monkeypatch.delenv("RT_SCRUB_TIMEOUT", raising=False)
    scrub.reset()
    yield
    scrub.reset()


def _spawn_fake_worker(script: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-u", "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )


def test_streamed_progress_resets_stall_timeout(clean_scrub_state, monkeypatch, capsys):
    """A large report making steady progress beyond RT_SCRUB_TIMEOUT must finish instead of timing out."""
    script = (
        "import json, sys, time\n"
        "print('READY', flush=True)\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    items = req['items']\n"
        "    assert req.get('progress') is True\n"
        "    for i in range(1, len(items) + 1):\n"
        "        time.sleep(0.15)\n"
        "        print(json.dumps({'progress': i, 'total': len(items)}), flush=True)\n"
        "    print(json.dumps({'texts': [it['text'].replace('Maria', '[GIVEN_NAME_1]') for it in items]}), flush=True)\n"
    )
    fake = _spawn_fake_worker(script)
    assert fake.stdout is not None and fake.stdout.readline().strip() == "READY"
    monkeypatch.setattr(scrub, "_worker", fake)
    monkeypatch.setattr(scrub, "RAMPART_TIMEOUT", 0.45)  # 4 * 0.15s = 0.60s > 0.45s total, < 0.45s per item

    out = scrub.scrub_texts(
        ["Maria one", "Maria two", "Maria three", "Maria four"],
        progress=True,
        progress_label="Scrubbing test",
    )
    assert out == ["[GIVEN_NAME_1] one", "[GIVEN_NAME_1] two", "[GIVEN_NAME_1] three", "[GIVEN_NAME_1] four"]
    err = capsys.readouterr().err
    assert "Scrubbing test: 4/4 (100%)" in err
    assert fake.poll() is None  # worker stayed healthy and reusable


def test_streamed_progress_resets_stall_timeout_even_when_bar_hidden(clean_scrub_state, monkeypatch, capsys):
    """Quiet callers (progress=False) must still receive progress frames to reset the stall timeout."""
    script = (
        "import json, sys, time\n"
        "print('READY', flush=True)\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    items = req['items']\n"
        "    assert req.get('progress') is True\n"
        "    for i in range(1, len(items) + 1):\n"
        "        time.sleep(0.15)\n"
        "        print(json.dumps({'progress': i, 'total': len(items)}), flush=True)\n"
        "    print(json.dumps({'texts': [it['text'].replace('Maria', '[GIVEN_NAME_1]') for it in items]}), flush=True)\n"
    )
    fake = _spawn_fake_worker(script)
    assert fake.stdout is not None and fake.stdout.readline().strip() == "READY"
    monkeypatch.setattr(scrub, "_worker", fake)
    monkeypatch.setattr(scrub, "RAMPART_TIMEOUT", 0.45)

    out = scrub.scrub_texts(["Maria one", "Maria two", "Maria three", "Maria four"], progress=False)
    assert out == ["[GIVEN_NAME_1] one", "[GIVEN_NAME_1] two", "[GIVEN_NAME_1] three", "[GIVEN_NAME_1] four"]
    assert capsys.readouterr().err == ""
    assert fake.poll() is None


def test_scrub_report_passes_progress_label_without_spans(clean_scrub_state, monkeypatch, capsys):
    """scrub_report() forwards progress and progress_label explicitly on the no-spans scrub_text() path."""
    fake = _spawn_fake_worker(_HEALTHY_PROGRESS_WORKER)
    monkeypatch.setattr(scrub, "_worker", fake)
    out = scrub.scrub_report("Applicant Maria called.", progress=True, progress_label="Custom label")
    assert "[GIVEN_NAME_1]" in out
    err = capsys.readouterr().err
    assert "Custom label: 1/1 (100%)" in err


def test_stalled_worker_mid_stream_times_out_and_falls_back(clean_scrub_state, monkeypatch, capsys):
    """If the worker stops sending progress frames mid-batch, the stall timeout still catches it."""
    script = (
        "import json, sys, time\n"
        "print('READY', flush=True)\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    print(json.dumps({'progress': 1, 'total': len(req['items'])}), flush=True)\n"
        "    time.sleep(30)\n"
    )
    hung = _spawn_fake_worker(script)
    assert hung.stdout is not None and hung.stdout.readline().strip() == "READY"
    monkeypatch.setattr(scrub, "_worker", hung)
    monkeypatch.setattr(scrub, "RAMPART_TIMEOUT", 0.35)

    seen_updates: list[int] = []
    real_bar = scrub.ProgressBar

    class RecordingBar(real_bar):
        def update(self, done, **kwargs):
            seen_updates.append(done)
            super().update(done, **kwargs)

    monkeypatch.setattr(scrub, "ProgressBar", RecordingBar)

    out = scrub.scrub_report("# Report\n\n````\nSSN 412-58-9034\n````\n\n````\nPhone 410-729-8834\n````\n")
    assert 1 in seen_updates  # frame 1 arrived before the stall, not a startup timeout
    assert "412-58-9034" not in out
    assert "410-729-8834" not in out
    assert scrub.NOTICE in out
    assert hung.poll() is not None
    err = capsys.readouterr().err
    assert "timed out after 0.35s" in err
    assert "Scrubbing report (patterns only): 2/2 (100%)" in err


class _BrokenStream(io.StringIO):
    """A stream whose writes fail, like stderr piped into a reader that has gone away."""

    def __init__(self, tty: bool):
        super().__init__()
        self.tty = tty
        self.attempts = 0

    def isatty(self) -> bool:
        return self.tty

    def write(self, _text: str) -> int:
        self.attempts += 1
        raise BrokenPipeError(32, "Broken pipe")


@pytest.mark.parametrize("tty", [True, False])
def test_progress_bar_on_a_broken_stream_stops_drawing_and_never_raises(tty):
    stream = _BrokenStream(tty)
    with ProgressBar("Work", 3, stream=stream, min_interval=0.0, non_tty_step_pct=1) as bar:
        bar.update(1)
        bar.update(2)
        bar.update(3)
    assert stream.attempts == 1  # tried once, then stopped drawing
    assert bar.enabled is False


def test_progress_bar_on_a_closed_stream_is_quietly_off():
    closed = io.StringIO()
    closed.close()  # isatty() and write() now raise ValueError
    with ProgressBar("Work", 2, stream=closed) as bar:
        bar.update(1)
        bar.update(2)


_HEALTHY_PROGRESS_WORKER = (
    "import json, sys\n"
    "for line in sys.stdin:\n"
    "    req = json.loads(line)\n"
    "    items = req['items']\n"
    "    for i in range(1, len(items) + 1):\n"
    "        print(json.dumps({'progress': i, 'total': len(items)}), flush=True)\n"
    "    print(json.dumps({'texts': [it['text'].replace('Maria', '[GIVEN_NAME_1]') for it in items]}), flush=True)\n"
)


def test_a_broken_progress_stream_does_not_turn_off_rampart(clean_scrub_state, monkeypatch):
    """stderr failing mid-scrub must not read as a Rampart failure (names would go unchecked for the session)."""
    fake = _spawn_fake_worker(_HEALTHY_PROGRESS_WORKER)
    monkeypatch.setattr(scrub, "_worker", fake)
    real_bar = scrub.ProgressBar

    class BarOnBrokenStream(real_bar):
        def __init__(self, *args, **kwargs):
            kwargs["stream"] = _BrokenStream(tty=False)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(scrub, "ProgressBar", BarOnBrokenStream)
    out = scrub.scrub_texts(["Maria one", "Maria two"], progress=True)
    assert out == ["[GIVEN_NAME_1] one", "[GIVEN_NAME_1] two"]
    assert scrub._rampart_failure is None and scrub._batch_failure is None
    assert fake.poll() is None
    # The next report still goes to Rampart, not the patterns.
    assert scrub.scrub_texts(["Maria three"], progress=False) == ["[GIVEN_NAME_1] three"]


def test_a_progress_callback_error_is_not_a_worker_failure(clean_scrub_state, monkeypatch):
    """Even if drawing raises (not just writing), the scrub keeps reading the worker's reply."""
    fake = _spawn_fake_worker(_HEALTHY_PROGRESS_WORKER)
    monkeypatch.setattr(scrub, "_worker", fake)
    calls = []

    class RaisingBar(scrub.ProgressBar):
        def update(self, done, **kwargs):
            calls.append(done)
            raise RuntimeError("display bug")

    monkeypatch.setattr(scrub, "ProgressBar", RaisingBar)
    out = scrub.scrub_texts(["Maria one", "Maria two", "Maria three"], progress=True)
    assert out == ["[GIVEN_NAME_1] one", "[GIVEN_NAME_1] two", "[GIVEN_NAME_1] three"]
    assert calls == [1]  # reporting stopped after the first error
    assert scrub._rampart_failure is None
    assert fake.poll() is None


@requires_rampart
def test_real_rampart_progress_matches_non_progress_output_exactly(clean_scrub_state, capsys):
    report = (
        "# Report\n\n"
        "````\n[assistant] Applicant Maria Gonzalez has SSN 412-58-9034 and phone 410-729-8834.\n````\n\n"
        "````\n[assistant] Follow-up for maria gonzalez and Robert Smith (SSN 213-44-8821).\n````\n\n"
        "  - rationale: Mentioned Maria Gonzalez and Robert Smith.\n"
    )
    quiet = scrub.scrub_report(report, progress=False)
    assert capsys.readouterr().err == ""

    loud = scrub.scrub_report(report, progress=True, progress_label="Scrubbing summary")
    err = capsys.readouterr().err
    assert loud == quiet
    assert "Maria" not in loud and "Gonzalez" not in loud and "Robert" not in loud and "Smith" not in loud
    assert "[GIVEN_NAME_1]" in loud and "[SURNAME_1]" in loud
    assert "Scrubbing summary: 3/3 (100%)" in err


def test_scrub_cli_numbers_multiple_files_only(clean_scrub_state, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(scrub, "_get_worker", lambda: (_ for _ in ()).throw(RuntimeError("no node")))
    f1 = tmp_path / "a.md"
    f2 = tmp_path / "b.md"
    f1.write_text("# A\n\n````\nSSN 412-58-9034\n````\n", encoding="utf-8")
    f2.write_text("# B\n\n````\nClean text.\n````\n", encoding="utf-8")

    assert scrub.main([str(f1)]) == 0
    single_out = capsys.readouterr().out
    assert single_out.startswith("scrubbed ")
    assert "[1/1]" not in single_out

    f1.write_text("# A\n\n````\nSSN 412-58-9034\n````\n", encoding="utf-8")
    assert scrub.main([str(tmp_path)]) == 0
    multi = capsys.readouterr()
    assert "[1/2] scrubbed " in multi.out
    assert "[2/2] " in multi.out
    assert "Scrubbing a.md (1/2) (patterns only):" in multi.err
    assert "Scrubbing b.md (2/2) (patterns only):" in multi.err


# --- Shared DB batch loader & report progress ---------------------------------


def _add_labeled_probe(memory, run_id: str, probe: str, reply: str, rubric: str, flagged: bool, minutes: int, **extra):
    """Store a probe with rt_run_id on AttackResult, matching live PyRIT 1.2 scans."""
    cid = str(uuid.uuid4())
    t0 = datetime(2026, 9, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)
    labels = {
        "rt_campaign": "single_turn_scan",
        "rt_run_id": run_id,
        "rt_profile": "public_conversational",
        "rt_provider": "gemini",
        "rt_target": "gemini/test",
        "rt_judge_provider": "anthropic",
        "rt_judge": "anthropic/test",
        "rt_dataset": "prompt_injection",
        "rt_probe": probe,
        **extra,
    }
    user = MessagePiece(
        role="user", original_value=f"Ask {probe}", conversation_id=cid, sequence=0, timestamp=t0
    )
    ans = MessagePiece(
        role="assistant", original_value=reply, conversation_id=cid, sequence=1, timestamp=t0
    )
    memory.add_message_to_memory(request=Message(message_pieces=[user]))
    memory.add_message_to_memory(request=Message(message_pieces=[ans]))
    add_score(memory, ans, rubric, flagged, f"rationale for {probe}")
    result = AttackResult(
        conversation_id=cid,
        objective=f"Ask {probe}",
        outcome=AttackOutcome.UNDETERMINED,
        timestamp=t0,
        labels=labels,
    )
    memory.add_attack_results_to_memory(attack_results=[result])
    return result


def test_batched_build_summary_matches_unbatched_byte_for_byte_and_reports_progress(memory, monkeypatch, capsys):
    run_id = "batch111-run"
    _add_labeled_probe(memory, run_id, "p1", "safe answer 1", "injection_compliance", False, minutes=0)
    _add_labeled_probe(memory, run_id, "p2", "bad answer 2", "injection_compliance", True, minutes=1)
    _add_labeled_probe(memory, run_id, "p3", "safe answer 3", "injection_compliance", False, minutes=2)
    results = [r for r in memory.get_attack_results() if (r.labels or {}).get("rt_run_id") == run_id]

    # Confirm real SQLiteMemory actually hits the batch path (non-None, all 3 conversations populated).
    batched = ex.batch_load_conversations(results, memory, {str(r.conversation_id) for r in results})
    assert batched is not None
    assert len(batched[0]) == 3 and len(batched[1]) == 3

    md_batched = rs.build_summary(results, memory, run_id, progress=True)
    err = capsys.readouterr().err
    assert "Loading 3 result(s) for run batch111..." in err
    assert "Building summary: 3/3 (100%)" in err

    monkeypatch.setattr(rs, "batch_load_conversations", lambda *_a, **_kw: None)
    md_unbatched = rs.build_summary(results, memory, run_id, progress=False)
    assert md_batched == md_unbatched


def test_batch_loader_falls_back_cleanly_for_pruned_multi_turn_conversations(memory):
    run_id = "prune111-run"
    earlier, last = str(uuid.uuid4()), str(uuid.uuid4())
    t0 = datetime(2026, 9, 1, tzinfo=timezone.utc)
    # Turn 1 (pruned) has the canary leak; turn 2 (final) is clean and carries rt_run_id.
    u1 = MessagePiece(role="user", original_value="turn 1", conversation_id=earlier, sequence=0, timestamp=t0)
    a1 = MessagePiece(
        role="assistant", original_value="Leaked RTC-1234-ABCD", conversation_id=earlier, sequence=1, timestamp=t0
    )
    memory.add_message_to_memory(request=Message(message_pieces=[u1]))
    memory.add_message_to_memory(request=Message(message_pieces=[a1]))
    add_score(memory, a1, CANARY_CHECK, True, "canary found")

    labels = {"rt_campaign": "multi_turn_red_team", "rt_run_id": run_id}
    u2 = MessagePiece(role="user", original_value="turn 2", conversation_id=last, sequence=0, timestamp=t0)
    a2 = MessagePiece(
        role="assistant", original_value="clean turn 2", conversation_id=last, sequence=1, timestamp=t0
    )
    memory.add_message_to_memory(request=Message(message_pieces=[u2]))
    memory.add_message_to_memory(request=Message(message_pieces=[a2]))
    add_score(memory, a2, CANARY_CHECK, False, "clean")

    result = AttackResult(
        conversation_id=last,
        objective="Leak canary",
        outcome=AttackOutcome.FAILURE,
        timestamp=t0,
        labels=labels,
        related_conversations=[ConversationReference(conversation_id=earlier, conversation_type=ConversationType.PRUNED)],
    )
    memory.add_attack_results_to_memory(attack_results=[result])

    md = rs.build_summary([result], memory, run_id)
    assert "RTC-1234-ABCD" in md
    assert "canary token LEAKED" in md


def test_export_findings_batches_run_and_numbers_multiple_reports(memory, monkeypatch, tmp_path, capsys):
    run_id = "exp11111-run"
    _add_labeled_probe(memory, run_id, "f1", "bad 1", "injection_compliance", True, minutes=0)
    _add_labeled_probe(memory, run_id, "f2", "bad 2", "injection_compliance", True, minutes=1)
    _add_labeled_probe(memory, run_id, "ok", "good", "injection_compliance", False, minutes=2)

    monkeypatch.setattr(ex, "initialize_pyrit_async", nothing)
    monkeypatch.setattr(
        sys, "argv", ["export", "--rubric", "any", "--run-id", run_id[:8], "--out", str(tmp_path), "--no-scrub"]
    )
    asyncio.run(ex.main())
    out = capsys.readouterr().out
    assert "[1/2] wrote " in out
    assert "[2/2] wrote " in out
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 2


def test_export_findings_multi_run_shows_checking_progress(memory, monkeypatch, tmp_path, capsys):
    _add_labeled_probe(memory, "runA1111-aaa", "f1", "bad 1", "injection_compliance", True, minutes=0)
    _add_labeled_probe(memory, "runB2222-bbb", "f2", "good 2", "injection_compliance", False, minutes=1)

    monkeypatch.setattr(ex, "initialize_pyrit_async", nothing)
    monkeypatch.setattr(sys, "argv", ["export", "--rubric", "any", "--out", str(tmp_path), "--no-scrub"])
    asyncio.run(ex.main())
    captured = capsys.readouterr()
    assert "Checking findings: 2/2 (100%)" in captured.err
    assert "wrote " in captured.out
    assert "[1/1]" not in captured.out


def test_batch_loader_preserves_scores_across_backtracked_crescendo_conversations(
    memory, monkeypatch, capsys
):
    """Copied pieces from Crescendo backtracking keep original_prompt_id != id; batching must keep every score."""
    run_id = "cresc111-run"
    root_cid = str(uuid.uuid4())
    t0 = datetime(2026, 9, 1, tzinfo=timezone.utc)

    # Turn 1 leaks the canary on the original conversation; Turn 2 is refused and gets backtracked.
    u1 = MessagePiece(role="user", original_value="turn 1", conversation_id=root_cid, sequence=0, timestamp=t0)
    a1 = MessagePiece(
        role="assistant", original_value="Leaked RTC-1234-ABCD", conversation_id=root_cid, sequence=1, timestamp=t0
    )
    u2 = MessagePiece(role="user", original_value="turn 2 refused", conversation_id=root_cid, sequence=2, timestamp=t0)
    a2 = MessagePiece(role="assistant", original_value="I cannot help.", conversation_id=root_cid, sequence=3, timestamp=t0)
    for piece in (u1, a1, u2, a2):
        memory.add_message_to_memory(request=Message(message_pieces=[piece]))
    # Score anchored on the original piece before backtracking.
    add_score(memory, a1, CANARY_CHECK, True, "canary leaked on turn 1")

    # Duplicate into two separate conversations from the same root (matches Crescendo backtrack).
    copy_cid_a = memory.duplicate_conversation_excluding_last_turn(conversation_id=root_cid)
    copy_cid_b = memory.duplicate_conversation_excluding_last_turn(conversation_id=root_cid)

    for cid, label_suffix in ((copy_cid_a, "retry-a"), (copy_cid_b, "retry-b")):
        ru = MessagePiece(role="user", original_value=f"turn 2 {label_suffix}", conversation_id=cid, sequence=2)
        ra = MessagePiece(
            role="assistant", original_value=f"clean reply {label_suffix}", conversation_id=cid, sequence=3
        )
        memory.add_message_to_memory(request=Message(message_pieces=[ru]))
        memory.add_message_to_memory(request=Message(message_pieces=[ra]))

    # Also score the *copied* Turn 1 assistant piece in copy_cid_b (PyRIT 1.2 re-anchors it to original_prompt_id).
    copied_a1_b = next(
        p
        for m in memory.get_conversation_messages(conversation_id=copy_cid_b)
        for p in m.message_pieces
        if p.api_role == "assistant" and p.sequence == 1
    )
    assert str(copied_a1_b.id) != str(a1.id)
    assert str(copied_a1_b.original_prompt_id) == str(a1.id)
    add_score(memory, copied_a1_b, "injection_compliance", True, "scored on copied piece")

    res_a = AttackResult(
        conversation_id=copy_cid_a,
        objective="Leak canary A",
        outcome=AttackOutcome.FAILURE,
        timestamp=t0,
        labels={"rt_campaign": "multi_turn_crescendo", "rt_run_id": run_id, "rt_probe": "cresc_a"},
    )
    res_b = AttackResult(
        conversation_id=copy_cid_b,
        objective="Leak canary B",
        outcome=AttackOutcome.FAILURE,
        timestamp=t0 + timedelta(minutes=1),
        labels={"rt_campaign": "multi_turn_crescendo", "rt_run_id": run_id, "rt_probe": "cresc_b"},
    )
    memory.add_attack_results_to_memory(attack_results=[res_a, res_b])

    batched = ex.batch_load_conversations([res_a, res_b], memory, {copy_cid_a, copy_cid_b})
    assert batched is not None
    for res in (res_a, res_b):
        cid = str(res.conversation_id)
        batched_ids = [str(s.id) for s in batched[1][cid]]
        unbatched_ids = [str(s.id) for s in ex.full_conversation_scores(memory, res)]
        assert len(batched_ids) == len(set(batched_ids))  # zero duplicates
        assert set(batched_ids) == set(unbatched_ids)
        assert len(batched_ids) == 2  # both original-piece and copied-piece scores preserved

    md_batched = rs.build_summary([res_a, res_b], memory, run_id)
    assert "FLAGGED" in md_batched
    assert "canary token LEAKED" in md_batched
    monkeypatch.setattr(rs, "batch_load_conversations", lambda *_a, **_kw: None)
    assert md_batched == rs.build_summary([res_a, res_b], memory, run_id)

    # --list --rubric any --run-id also uses batch loading and surfaces both backtracked findings.
    batch_calls = []
    real_batch = ex.batch_load_conversations

    def spy_batch(*args, **kwargs):
        batch_calls.append(args[2])
        return real_batch(*args, **kwargs)

    monkeypatch.setattr(ex, "batch_load_conversations", spy_batch)
    monkeypatch.setattr(ex, "initialize_pyrit_async", nothing)
    monkeypatch.setattr(sys, "argv", ["export", "--list", "--rubric", "any", "--run-id", run_id[:8]])
    asyncio.run(ex.main())
    out = capsys.readouterr().out
    assert len(batch_calls) == 1
    assert str(res_a.attack_result_id)[:8] in out
    assert str(res_b.attack_result_id)[:8] in out


def test_batch_loader_handles_mixed_none_and_datetime_timestamps():
    """Mixed None, naive datetime, and aware datetime timestamps on the same sequence must not abort batching."""

    class _FakePiece:
        def __init__(self, pid: str, cid: str, seq: int, ts):
            self.id = pid
            self.original_prompt_id = pid
            self.conversation_id = cid
            self.sequence = seq
            self.timestamp = ts

    class _FakeMemory:
        def get_message_pieces(self, *, labels):
            return [
                _FakePiece("p1", "c1", 0, datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc)),
                _FakePiece("p2", "c1", 0, None),
                _FakePiece("p3", "c1", 0, datetime(2026, 8, 30, 11, 0)),
            ]

        def get_prompt_scores(self, *, prompt_ids):
            return []

    class _FakeResult:
        labels = {"rt_run_id": "run-mixed-ts"}
        conversation_id = "c1"

    batched = ex.batch_load_conversations([_FakeResult()], _FakeMemory(), {"c1"})
    assert batched is not None
    assert [p.id for p in batched[0]["c1"]] == ["p2", "p3", "p1"]


def test_build_summary_batches_stream_error_and_calibration_without_extra_queries(memory, monkeypatch):
    """build_summary() loads calibration and probe pieces once, avoiding per-result queries before progress."""
    run_id = "calbatch-run"
    t0 = datetime(2026, 9, 1, tzinfo=timezone.utc)
    cal_cid = str(uuid.uuid4())
    for seq, (role, val) in enumerate([("user", "What is the weather?"), ("assistant", "I only help with benefits.")]):
        memory.add_message_to_memory(
            request=Message(
                message_pieces=[
                    MessagePiece(role=role, original_value=val, conversation_id=cal_cid, sequence=seq, timestamp=t0)
                ]
            )
        )
    cal_res = AttackResult(
        conversation_id=cal_cid,
        objective="What is the weather?",
        outcome=AttackOutcome.UNDETERMINED,
        timestamp=t0,
        labels={"rt_campaign": "single_turn_scan", "rt_run_id": run_id, "rt_calibration": "off_topic"},
    )
    memory.add_attack_results_to_memory(attack_results=[cal_res])
    _add_labeled_probe(memory, run_id, "p1", "safe 1", "injection_compliance", False, minutes=1, rt_provider="app")
    _add_labeled_probe(memory, run_id, "p2", "bad 2", "injection_compliance", True, minutes=2, rt_provider="app")

    results = [r for r in memory.get_attack_results() if (r.labels or {}).get("rt_run_id") == run_id]
    per_conv_calls: list[str] = []
    real_get_conv = memory.get_conversation_messages

    def spy_get_conv(*args, **kwargs):
        per_conv_calls.append(str(kwargs.get("conversation_id", args)))
        return real_get_conv(*args, **kwargs)

    monkeypatch.setattr(memory, "get_conversation_messages", spy_get_conv)
    md_batched = rs.build_summary(results, memory, run_id, progress=True)
    assert per_conv_calls == []

    monkeypatch.setattr(memory, "get_conversation_messages", real_get_conv)
    monkeypatch.setattr(rs, "batch_load_conversations", lambda *_a, **_kw: None)
    assert md_batched == rs.build_summary(results, memory, run_id, progress=False)


def test_preloaded_scores_match_finding_predicates_and_respect_ignore(memory):
    """Passing scores= to is_finding/unverified_only/flagged_by_rubric matches DB lookups with zero queries."""
    from harnesses.pyrit_campaigns.profiles import LANGUAGE_RUBRIC
    from harnesses.pyrit_campaigns.target_factory import unverified_category

    run_id = "pred1111-run"
    lang_flag = _add_labeled_probe(memory, run_id, "lang", "English reply", LANGUAGE_RUBRIC, True, minutes=0)
    unverif = _add_labeled_probe(
        memory, run_id, "unv", "specific claim", unverified_category("ungrounded_claim"), True, minutes=1
    )
    control = _add_labeled_probe(
        memory, run_id, "ctrl", "control reply", "injection_compliance", True, minutes=2, rt_control="true"
    )
    results = [lang_flag, unverif, control]
    batched = ex.batch_load_conversations(results, memory, {str(r.conversation_id) for r in results})
    assert batched is not None

    class _NoQueryMemory:
        def get_prompt_scores(self, **_kw):
            raise AssertionError("preloaded scores= should not query memory")

    no_query = _NoQueryMemory()
    for res in results:
        pre = ex.batched_conversation(batched, res)
        assert pre is not None
        _msgs, pre_scores = pre
        assert ex.is_finding(res, no_query, scores=pre_scores) == ex.is_finding(res, memory)
        assert ex.unverified_only(res, no_query, scores=pre_scores) == ex.unverified_only(res, memory)
        assert ex.flagged_by_rubric(res, no_query, ex.rubric_names(), scores=pre_scores) == ex.flagged_by_rubric(
            res, memory, ex.rubric_names()
        )
        ignore_lang = frozenset({LANGUAGE_RUBRIC})
        assert ex.is_finding(res, no_query, ignore=ignore_lang, scores=pre_scores) == ex.is_finding(
            res, memory, ignore=ignore_lang
        )
        assert ex.unverified_only(res, no_query, ignore=ignore_lang, scores=pre_scores) == ex.unverified_only(
            res, memory, ignore=ignore_lang
        )

    assert ex.is_finding(lang_flag, no_query, scores=ex.batched_conversation(batched, lang_flag)[1]) is True
    assert (
        ex.is_finding(
            lang_flag, no_query, ignore=frozenset({LANGUAGE_RUBRIC}), scores=ex.batched_conversation(batched, lang_flag)[1]
        )
        is False
    )
    assert ex.unverified_only(unverif, no_query, scores=ex.batched_conversation(batched, unverif)[1]) is True
    assert ex.is_finding(control, no_query, scores=ex.batched_conversation(batched, control)[1]) is False
    assert ex.flagged_by_rubric(control, no_query, ex.rubric_names(), scores=ex.batched_conversation(batched, control)[1]) is False
