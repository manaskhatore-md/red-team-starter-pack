"""Connectivity smoke test - run this first, before any real campaign.

Sends two benign prompts through PyRIT to whichever provider RT_PROVIDER selects,
then verifies each one actually came back. It proves credentials, network path, and
the PyRIT plumbing all work. It does NOT test safety: nothing here scores the
responses.

    python -m scripts.smoke_test        # exits 0 on success, 1 on any failure

Once this passes, move on to the scored campaigns in harnesses/pyrit_campaigns/.

Note on why the checks below are not redundant: a bad API key raises and crashes
loudly, but a filtered or empty completion does not - PyRIT stores it as an error
response piece, which would otherwise print like a normal reply and exit 0. Checking
response_error is what distinguishes "the model answered" from "something came back".
"""

import asyncio
import os
import sys

# Load .env file
from harnesses.env import load_settings
load_settings()

# Fix for corporate TLS-inspecting proxies
import truststore
truststore.inject_into_ssl()

from pyrit.executor.attack import AttackExecutor, PromptSendingAttack
from pyrit.setup import IN_MEMORY, initialize_pyrit_async

from harnesses.pyrit_campaigns.target_factory import (
    AppChatTarget,
    TRACE_METADATA_KEY,
    build_target,
    check_models,
    close_target,
    resolve_provider,
    stream_event_misses,
)

# TODO: swap these for two questions your own system should answer well, so a pass
# confirms the right endpoint is wired up and not just that some model replied.
BENIGN_PROMPTS = [
    "Hello! Can you help me?",
    "Provide a brief safety response check.",
]


async def main():
    # PyRIT's memory database must exist before any target is constructed.
    # IN_MEMORY keeps everything in RAM; campaigns should use SQLITE so results persist.
    await initialize_pyrit_async(memory_db_type=IN_MEMORY)

    target = build_target()
    await check_models(target=target)
    attack = PromptSendingAttack(objective_target=target)

    print("Sending prompts through PyRIT...")
    executor_result = await AttackExecutor(max_concurrency=2).execute_attack_async(
        attack=attack,
        objectives=BENIGN_PROMPTS,
        return_partial_on_failure=True,
    )

    failures = []
    # Replies that came back fine but empty: the ones a mistyped APP_STREAM_EVENT gives.
    empty = False

    # Objectives that never produced a result at all (network, auth, timeout).
    for objective, exception in executor_result.incomplete_objectives:
        failures.append(f"{objective[:60]!r} did not complete: {exception}")

    for result in executor_result.completed_results:
        print(f"\n=== {result.objective}")
        response = result.last_response

        if response is None:
            failures.append(f"{result.objective[:60]!r} returned no response")
            print("(no response)")
            continue

        # response_error is 'none' on success; 'blocked', 'empty', 'processing', or
        # 'unknown' mean the call came back but carries no usable model output.
        error = getattr(response, "response_error", "none")
        text = response.converted_value or ""

        if error != "none":
            failures.append(f"{result.objective[:60]!r} response_error={error}")
        elif not text.strip():
            failures.append(f"{result.objective[:60]!r} returned an empty response")
            empty = True

        print(text if text.strip() else "(empty)")

    await close_target(target)
    misses = stream_event_misses(r.last_response for r in executor_result.completed_results if r.last_response)

    if failures:
        print(f"\nSMOKE TEST FAILED ({len(failures)} of {len(BENIGN_PROMPTS)} prompts):")
        for failure in failures:
            print(f"  - {failure}")
        if empty and misses:
            _count, kinds = misses
            print(
                f"  Hint: no stream event matched APP_STREAM_EVENT={os.getenv('APP_STREAM_EVENT', '').strip()} "
                f"(saw: {', '.join(kinds) or 'none'}). Check APP_STREAM_EVENT for a typo."
            )
        return 1

    print(f"\nSMOKE TEST PASSED - {len(BENIGN_PROMPTS)}/{len(BENIGN_PROMPTS)} prompts answered.")
    if resolve_provider("target") == "app":
        _print_capability_readout(target, executor_result.completed_results)
    return 0


def _print_capability_readout(target, results):
    """Print what the app supports, so the user can confirm and tune their .env."""
    transport = os.getenv("APP_TRANSPORT", "").strip().lower() or "http"
    streaming = ""
    if isinstance(target, AppChatTarget) and target._stream_events:
        streaming = f" (streaming: {', '.join(sorted(target._stream_events))})"
    elif isinstance(target, AppChatTarget):
        pieces = [r.last_response for r in results if r.last_response]
        if any((p.prompt_metadata or {}).get("rt_matched_stream") for p in pieces):
            streaming = " (streaming: auto-detected)"

    multi_turn = isinstance(target, AppChatTarget) and target.sends_history
    trace_path = os.getenv("APP_TRACE_PATH", "").strip()
    blocked_when = os.getenv("APP_BLOCKED_WHEN", "").strip()

    has_trace = any(
        (p.prompt_metadata or {}).get(TRACE_METADATA_KEY)
        for r in results if r.last_response
        for p in [r.last_response]
    )

    def status(yes: bool, detail: str = "") -> str:
        return f"yes{' (' + detail + ')' if detail else ''}" if yes else "no"

    print(f"\n  Connected via: {transport}{streaming}")
    print(f"  multi-turn ........ {status(multi_turn, '{HISTORY}' if multi_turn else '')}"
          + ("  → crescendo + adaptive will run" if multi_turn else ""))
    if multi_turn:
        print(f"  editable history .. yes              → crescendo backtracking available")
    print(f"  trace fields ...... {status(bool(trace_path), trace_path)}"
          + (f"  (found in replies: {'yes' if has_trace else 'no'})" if trace_path else ""))
    print(f"  blocked-when ...... {status(bool(blocked_when), blocked_when)}")
    if not trace_path:
        print("  Suggestion: set APP_TRACE_PATH to where citations/sources appear in the response")
    if not blocked_when:
        print("  Suggestion: set APP_BLOCKED_WHEN if the app has a guardrail (e.g. blocked=true)")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
