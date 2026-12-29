"""Fix-list 1.04: tokens, keys and URL credentials stay out of the console, pyrit.db and reports.

Two leaks. httpx refuses a header value with a line break in it (APP_TOKEN_COMMAND output from
a batch file without @echo off, say) with an error that quotes the whole value, token and all,
and PyRIT saves error text in its database. And APP_ENDPOINT's query string (?code=... on Azure
Functions) or user:password@ was printed at the start of every run, stored as the target's
endpoint and label, and written into access-check reports.
"""

import asyncio
import json
import os
import sys
import uuid

import h11
import pytest
from pyrit.models import Message, MessagePiece
from pyrit.prompt_normalizer import PromptNormalizer

from harnesses.pyrit_campaigns import target_factory
from harnesses.pyrit_campaigns.target_factory import (
    build_target,
    header_value_problem,
    model_name,
    redact_url,
    redact_urls,
)

SECRET = "SuperSecret123"


def _message(text="hi"):
    return Message(message_pieces=[MessagePiece(role="user", original_value=text, conversation_id=str(uuid.uuid4()))])


def _send(target, text="hi"):
    try:
        return asyncio.run(target.send_prompt_async(message=_message(text)))[0].get_value()
    finally:
        asyncio.run(target_factory.close_target(target))


def _send_through_pyrit(target):
    """Send as a scan does, through PyRIT's normalizer, which saves an error in the database
    and then raises it again; the raised error is not what these tests check."""
    try:
        return asyncio.run(PromptNormalizer().send_prompt_async(message=_message(), target=target))
    except Exception:  # noqa: BLE001
        return None
    finally:
        asyncio.run(target_factory.close_target(target))


def _everything_stored(memory) -> str:
    """Every row of every table in the PyRIT database, as text: what pyrit.db would hold."""
    from sqlalchemy import inspect

    rows = []
    with memory.engine.connect() as connection:
        for name in inspect(connection).get_table_names():
            rows += [repr(tuple(row)) for row in connection.exec_driver_sql(f'SELECT * FROM "{name}"')]
    return "\n".join(rows)


# --- The header check matches what the HTTP client refuses ---------------------------


def _client_sends(value: str) -> bool:
    """Whether httpx turns the value into a header (it takes only ASCII) and h11 then sends it."""
    import httpx
    from h11._headers import normalize_and_validate

    try:
        normalize_and_validate(httpx.Headers({"x-test": value}).raw)
        return True
    except (UnicodeEncodeError, h11.LocalProtocolError):
        return False


# Every byte, and characters a copy and paste or a Windows tool can add: a zero-width space,
# a curly quote, a line separator, a byte order mark.
@pytest.mark.parametrize("code", [*range(256), 0x200B, 0x201C, 0x2028, 0xFEFF])
def test_header_check_agrees_with_the_http_client_for_every_byte_in_every_position(code):
    c = chr(code)
    for value in (f"ab{c}cd", f"{c}abcd", f"abcd{c}"):
        assert (header_value_problem(value) == "") == _client_sends(value), repr(value)


def test_header_check_accepts_normal_values():
    for value in ("", "Bearer eyJhbGciOi.abc-def_ghi", "en_US", "a b\tc", "rt-{CONVERSATION_ID}"):
        assert header_value_problem(value) == ""


# --- URL redaction -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        ("https://abc.execute-api.us-east-1.amazonaws.com/test/chat", "https://abc.execute-api.us-east-1.amazonaws.com/test/chat"),
        ("https://fn.azurewebsites.net/api/chat?code=" + SECRET, "https://fn.azurewebsites.net/api/chat?REDACTED"),
        (f"https://user:{SECRET}@host.example:8443/chat?x=1#frag", "https://host.example:8443/chat?REDACTED#REDACTED"),
        ("https://user@host.example/chat", "https://host.example/chat"),
        # An @ in the password: everything up to the last @ is the user info.
        (f"https://user:p@ss{SECRET}@host.example/", "https://host.example/"),
        (f"https://login.example/cb#access_token={SECRET}", "https://login.example/cb#REDACTED"),
        ("http://[::1]:8080/chat?k=" + SECRET, "http://[::1]:8080/chat?REDACTED"),
        ("http://127.0.0.1:5000/api/chat", "http://127.0.0.1:5000/api/chat"),
        ("file:///C:/apps/chat.html", "file:///C:/apps/chat.html"),
        ("http://[::1/chat", "[unreadable URL]"),
    ],
)
def test_redact_url(url, shown):
    assert redact_url(url) == shown
    assert redact_url(shown) == shown  # redacting twice changes nothing


def test_redact_urls_in_text_keeps_the_text_around_them_and_leaves_plain_urls_alone():
    text = (
        f"- **Chat Endpoint:** `https://fn.example/api/chat?code={SECRET}`\n"
        f"- `POST https://u:{SECRET}@fn.example/dev/chat` -> HTTP 404\n"
        f"See (https://owasp.org/API-Security/) and https://fn.example/api/chat.\n"
    )
    out = redact_urls(text)
    assert SECRET not in out
    assert "- **Chat Endpoint:** `https://fn.example/api/chat?REDACTED`\n" in out
    assert "- `POST https://fn.example/dev/chat` -> HTTP 404\n" in out
    assert "See (https://owasp.org/API-Security/) and https://fn.example/api/chat.\n" in out
    assert redact_urls(out) == out


# --- APP_TOKEN_COMMAND output --------------------------------------------------------


def _python_prints(text: str) -> str:
    """A shell command that prints the text exactly, without a newline of its own."""
    return f'"{sys.executable}" -c "import sys; sys.stdout.write({text!r})"'


@pytest.mark.parametrize(
    "output",
    [
        f"C:\\work>az account get-access-token\n{SECRET}\n",  # what an echoing batch file prints
        f"{SECRET}\r\nsecond line\r\n",
        f"Token:\n\n{SECRET}",
    ],
)
def test_token_command_printing_more_than_one_line_stops_without_showing_the_output(fake_app, clean_env, output):
    clean_env.setenv("APP_TOKEN_COMMAND", _python_prints(output))
    with pytest.raises(RuntimeError) as exc_info:
        _send(build_target())
    message = str(exc_info.value)
    assert "printed 2 lines" in message and "@echo off" in message
    assert SECRET not in message and "az account" not in message
    assert fake_app["requests"] == []


def test_token_command_line_break_never_reaches_pyrit_db(fake_app, clean_env, memory):
    clean_env.setenv("APP_TOKEN_COMMAND", _python_prints(f"{SECRET}\nC:\\work>echo done\n"))
    _send_through_pyrit(build_target())
    stored = _everything_stored(memory)
    assert "printed 2 lines" in stored  # the error was saved, so this checks the right rows
    assert SECRET not in stored


@pytest.mark.parametrize("output", [f"{SECRET}\n", f"{SECRET}\r\n\r\n", f"\n  Bearer {SECRET}  \n\n"])
def test_token_command_with_one_line_and_blank_lines_around_it_still_works(fake_app, clean_env, output):
    clean_env.setenv("APP_TOKEN_COMMAND", _python_prints(output))
    _send(build_target())
    headers = {k.lower(): v for k, v in fake_app["requests"][0]["headers"].items()}
    assert headers["authorization"] == f"Bearer {SECRET}"


def test_token_command_token_with_a_nul_in_it_stops_without_showing_it(fake_app, clean_env):
    clean_env.setenv("APP_TOKEN_COMMAND", _python_prints(f"abc\x00{SECRET}"))
    with pytest.raises(RuntimeError) as exc_info:
        _send(build_target())
    assert "control character" in str(exc_info.value) and SECRET not in str(exc_info.value)
    assert fake_app["requests"] == []


@pytest.mark.skipif(os.name != "nt", reason="batch files run under cmd.exe on Windows")
def test_a_real_batch_file_without_echo_off_is_caught_and_with_echo_off_works(fake_app, clean_env, tmp_path):
    echoing = tmp_path / "token_echo_on.bat"
    echoing.write_text(f"echo {SECRET}\r\n")
    clean_env.setenv("APP_TOKEN_COMMAND", f'"{echoing}"')
    with pytest.raises(RuntimeError) as exc_info:
        _send(build_target())
    assert "@echo off" in str(exc_info.value) and SECRET not in str(exc_info.value)

    quiet = tmp_path / "token_echo_off.bat"
    quiet.write_text(f"@echo off\r\necho {SECRET}\r\n")
    clean_env.setenv("APP_TOKEN_COMMAND", f'"{quiet}"')
    _send(build_target())
    headers = {k.lower(): v for k, v in fake_app["requests"][-1]["headers"].items()}
    assert headers["authorization"] == f"Bearer {SECRET}"


# --- APP_TOKEN, APP_API_KEY, APP_HEADERS ---------------------------------------------


@pytest.mark.parametrize("name", ["APP_TOKEN", "APP_API_KEY"])
def test_a_token_or_key_with_a_line_break_stops_the_run_without_showing_it(fake_app, clean_env, name):
    clean_env.setenv(name, f"abc\n{SECRET}")
    with pytest.raises(SystemExit) as exc_info:
        build_target()
    message = str(exc_info.value)
    assert message.startswith(f"{name} has a line break") and SECRET not in message


def test_an_app_headers_value_with_a_line_break_stops_the_run_without_showing_it(fake_app, clean_env):
    clean_env.setenv("APP_HEADERS", json.dumps({"locale-id": "en_US", "Cookie": f"session={SECRET}\r\n"}))
    with pytest.raises(SystemExit) as exc_info:
        build_target()
    message = str(exc_info.value)
    assert "'Cookie'" in message and "line break" in message and SECRET not in message


def test_app_headers_that_is_not_json_is_not_echoed_back(fake_app, clean_env):
    clean_env.setenv("APP_HEADERS", '{"Cookie": "session=' + SECRET + '",}')
    with pytest.raises(SystemExit) as exc_info:
        build_target()
    message = str(exc_info.value)
    assert "APP_HEADERS is not valid JSON" in message and SECRET not in message


# --- APP_ENDPOINT credentials ----------------------------------------------------------


def test_endpoint_query_key_is_sent_but_not_printed_labeled_or_stored(fake_app, clean_env, memory, capsys):
    endpoint = os.environ["APP_ENDPOINT"]
    clean_env.setenv("APP_ENDPOINT", f"{endpoint}?code={SECRET}")
    target = build_target()
    printed = capsys.readouterr().out
    assert f"{endpoint}?REDACTED (app)" in printed and SECRET not in printed
    assert SECRET not in model_name(target) and SECRET not in target._endpoint
    assert SECRET not in json.dumps(target.get_identifier().params, default=str)

    _send_through_pyrit(target)
    # The app still gets its key.
    assert fake_app["requests"][0]["path"] == f"/test/chat?code={SECRET}"
    stored = _everything_stored(memory)
    assert "hello from the app" in stored and SECRET not in stored


def test_endpoint_user_and_password_are_sent_but_not_printed_labeled_or_stored(fake_app, clean_env, memory, capsys):
    endpoint = os.environ["APP_ENDPOINT"]
    clean_env.setenv("APP_ENDPOINT", endpoint.replace("http://", f"http://tester:{SECRET}@"))
    target = build_target()
    printed = capsys.readouterr().out
    assert f"{endpoint} (app)" in printed and SECRET not in printed
    assert model_name(target) == "app:" + endpoint.removeprefix("http://")

    _send_through_pyrit(target)
    headers = {k.lower(): v for k, v in fake_app["requests"][0]["headers"].items()}
    assert headers["authorization"].startswith("Basic ")  # httpx turns user:password into Basic auth
    assert SECRET not in _everything_stored(memory)


def test_browser_api_target_sends_to_the_full_url_but_shows_it_redacted(clean_env, capsys):
    clean_env.setenv("RT_PROVIDER", "app")
    clean_env.setenv("APP_TRANSPORT", "browser-api")
    clean_env.setenv("APP_BROWSER_URL", "https://example.test/chat")
    clean_env.setenv("APP_ENDPOINT", f"/api/chat?code={SECRET}")
    target = build_target()
    assert target._request_url == f"https://example.test/api/chat?code={SECRET}"
    assert target._endpoint == "https://example.test/api/chat?REDACTED"
    assert model_name(target) == "app:example.test/api/chat (browser-api)"
    assert SECRET not in capsys.readouterr().out


def test_browser_target_opens_the_full_url_but_shows_it_redacted(clean_env, capsys):
    clean_env.setenv("RT_PROVIDER", "app")
    clean_env.setenv("APP_TRANSPORT", "browser")
    clean_env.setenv("APP_BROWSER_URL", f"https://tester:{SECRET}@example.test/chat?key={SECRET}")
    clean_env.setenv("APP_BROWSER_INPUT", "textarea")
    clean_env.setenv("APP_BROWSER_REPLY", ".reply")
    target = build_target()
    assert target._url == f"https://tester:{SECRET}@example.test/chat?key={SECRET}"
    assert target._endpoint == "https://example.test/chat?REDACTED"
    assert model_name(target) == "app:example.test/chat (browser)"
    assert SECRET not in capsys.readouterr().out


# --- Access checks -------------------------------------------------------------------


def _access_config(clean_env):
    from harnesses.access_checks import AccessCheckConfig

    clean_env.setenv("APP_ENDPOINT", f"https://tester:{SECRET}@fn.example/api/chat?code={SECRET}")
    return AccessCheckConfig.from_env()


def test_access_check_report_and_file_name_leave_out_url_credentials(clean_env, tmp_path):
    from harnesses.access_checks import CheckResult, default_report_path, render_report

    config = _access_config(clean_env)
    assert config.chat_url.endswith(f"?code={SECRET}")  # still sent in full
    result = CheckResult(
        phase="Phase 1: Signed-Out Checks (No Login)",
        name="Alternate / backdoor server URLs",
        owasp="API9:2023",
        verdict="REVIEW",
        summary=f"Could not reach `{config.chat_url}`.",
        details=[f"`POST {config.chat_url}` -> unreachable (ConnectError)"],
    )
    report = render_report(config, [result], no_scrub=True)
    assert SECRET not in report
    assert "https://fn.example/api/chat?REDACTED" in report
    assert SECRET not in str(default_report_path(config, str(tmp_path)))


@pytest.mark.parametrize("name", ["APP_TOKEN", "APP_API_KEY", "APP_WRONG_TOKEN"])
def test_access_checks_stop_on_a_token_with_a_line_break_without_showing_it(clean_env, name):
    from harnesses.access_checks import AccessCheckConfig

    clean_env.setenv("APP_ENDPOINT", "https://fn.example/api/chat")
    clean_env.setenv(name, f"abc\r\n{SECRET}")
    with pytest.raises(SystemExit) as exc_info:
        AccessCheckConfig.from_env()
    assert str(exc_info.value).startswith(name) and SECRET not in str(exc_info.value)


# --- Round 2: from /code-review high on this change ------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        f"HTTPS://fn.example.net/api/chat?code={SECRET}",
        f"http://[::1]:8080/api/chat?code={SECRET}",
        f"https://tester:p(ss{SECRET}@fn.example.net/api/chat?code={SECRET}",
        f"https://fn.example.net/api/chat?sig=ab({SECRET})ef",
        f"https://fn.example.net/api/chat?code='{SECRET}'",
    ],
)
def test_a_known_url_is_redacted_whatever_it_holds(url):
    text = f"`POST {url}` -> unreachable\n**{url}** was reachable."
    out = redact_urls(text, known=[url])
    assert SECRET not in out
    assert out.endswith("** was reachable.")


def test_a_url_found_by_pattern_keeps_the_punctuation_after_it():
    text = f"**https://fn.example.net/a?code={SECRET}** was reachable. See https://x.example/b?k={SECRET}."
    out = redact_urls(text)
    assert out == "**https://fn.example.net/a?REDACTED** was reachable. See https://x.example/b?REDACTED."


def test_access_check_report_with_the_scrubber_on_still_hides_the_url_key(clean_env, monkeypatch):
    """The scrubber reads user:password@host as an email; redaction must come first."""
    from harnesses.access_checks import AccessCheckConfig, CheckResult, render_report
    from scripts import scrub

    def no_node():
        raise RuntimeError("Node.js (`node`) is not installed or not on PATH")

    monkeypatch.setattr(scrub, "_get_worker", no_node)  # the pattern scrubber, as without Node
    clean_env.setenv("RT_SCRUB", "1")
    clean_env.setenv("APP_ENDPOINT", f"https://tester:Pw{SECRET}@fn.azurewebsites.net/api/chat?code=KEY{SECRET}")
    config = AccessCheckConfig.from_env()
    result = CheckResult(
        phase="Phase 1: Signed-Out Checks (No Login)",
        name="Alternate / backdoor server URLs",
        owasp="API9:2023",
        verdict="REVIEW",
        summary=f"Could not reach {config.chat_url}",
        details=[f"`POST {config.chat_url}` -> unreachable (ConnectError)"],
    )
    report = render_report(config, [result])
    assert SECRET not in report
    # The evidence line keeps its host, rather than the scrubber's tester:[EMAIL_REDACTED].
    assert "`POST https://fn.azurewebsites.net/api/chat?REDACTED` -> unreachable" in report


def test_a_crashed_access_check_shows_no_url_credentials_on_the_console(clean_env, capsys):
    from harnesses.access_checks import _run_check_safely

    config = _access_config(clean_env)

    def crashes(cfg):
        raise ValueError(f"bad port in {cfg.chat_url}")

    result = asyncio.run(_run_check_safely("Phase 1", "Crashing check", "API8", crashes, config))
    assert SECRET not in capsys.readouterr().err
    assert SECRET not in result.summary and not any(SECRET in d for d in result.details)


def test_browser_api_fetch_error_does_not_quote_the_url_credentials(clean_env, monkeypatch):
    from harnesses.pyrit_campaigns.browser_target import BrowserApiTarget

    target = BrowserApiTarget(page_url=f"https://tester:{SECRET}@example.test/", endpoint="/api/chat")
    chrome_error = (
        "TypeError: Failed to execute 'fetch' on 'Window': Request cannot be constructed from a URL "
        f"that includes credentials: {target._request_url}"
    )

    async def fetch(body, conversation_id):
        return {"status": 0, "body": chrome_error, "contentType": "", "problem": "network"}

    async def load():
        return None

    target._page = object()
    monkeypatch.setattr(target, "_fetch", fetch)
    monkeypatch.setattr(target, "_load", load)
    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(target._post("{}", "c1"))
    assert "includes credentials" in str(exc_info.value) and SECRET not in str(exc_info.value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("APP_ENDPOINT", f"htps://tester:{SECRET}@fn.example.net/api/chat?code={SECRET}"),
        ("APP_BROWSER_URL", f"ftp://tester:{SECRET}@fn.example.net/chat?code={SECRET}"),
    ],
)
def test_a_url_that_is_not_http_is_refused_without_showing_its_credentials(clean_env, name, value):
    clean_env.setenv("RT_PROVIDER", "app")
    clean_env.setenv("APP_ENDPOINT", "/api/chat")
    clean_env.setenv(name, value)
    if name == "APP_BROWSER_URL":
        clean_env.setenv("APP_TRANSPORT", "browser-api")
    with pytest.raises(SystemExit) as exc_info:
        build_target()
    assert "is not an http" in str(exc_info.value) and SECRET not in str(exc_info.value)


def test_a_pasted_header_line_as_an_app_headers_name_is_refused_without_showing_it(fake_app, clean_env):
    clean_env.setenv("APP_HEADERS", json.dumps({f"Authorization: Bearer {SECRET}": ""}))
    with pytest.raises(SystemExit) as exc_info:
        build_target()
    assert "header name" in str(exc_info.value) and SECRET not in str(exc_info.value)


@pytest.mark.parametrize("code", range(256))
def test_header_name_check_agrees_with_h11_for_every_byte(code):
    from h11._headers import normalize_and_validate

    from harnesses.pyrit_campaigns.target_factory import _HEADER_NAME

    name = f"x-te{chr(code)}st"
    try:
        normalize_and_validate([(name.encode("latin-1"), b"v")])
        h11_ok = True
    except h11.LocalProtocolError:
        h11_ok = False
    assert bool(_HEADER_NAME.fullmatch(name)) == h11_ok, repr(name)


def test_a_token_with_a_character_that_is_not_a_line_break_is_one_line(fake_app, clean_env):
    # \x1c splits a str in splitlines(), but is not a line break, and the HTTP client sends it.
    clean_env.setenv("APP_TOKEN_COMMAND", _python_prints("abc\x1cdef\n"))
    _send(build_target())
    headers = {k.lower(): v for k, v in fake_app["requests"][0]["headers"].items()}
    assert headers["authorization"] == "Bearer abc\x1cdef"


# --- Round 3: from Antigravity's review --------------------------------------------------


def _bytes_printed(data: bytes) -> str:
    """A shell command that prints these bytes exactly."""
    return f'"{sys.executable}" -c "import sys; sys.stdout.buffer.write({data!r})"'


def test_token_command_with_a_byte_order_mark_never_reaches_pyrit_db(fake_app, clean_env, memory):
    # httpx sends only ASCII, and its error for anything else quotes the whole header value.
    clean_env.setenv("APP_TOKEN_COMMAND", _bytes_printed(b"\xef\xbb\xbf" + SECRET.encode() + b"\r\n"))
    _send_through_pyrit(build_target())
    stored = _everything_stored(memory)
    assert "not plain ASCII" in stored  # the error was saved, so this checks the right rows
    assert SECRET not in stored
    assert fake_app["requests"] == []


@pytest.mark.parametrize("name", ["APP_TOKEN", "APP_API_KEY"])
@pytest.mark.parametrize("pasted", ["\u00a0", "\u200b", "\u201c"])
def test_a_token_or_key_with_a_pasted_non_ascii_character_stops_without_showing_it(fake_app, clean_env, name, pasted):
    clean_env.setenv(name, f"abc{pasted}{SECRET}")
    with pytest.raises(SystemExit) as exc_info:
        build_target()
    assert str(exc_info.value).startswith(f"{name} has a character that is not plain ASCII")
    assert SECRET not in str(exc_info.value)


@pytest.mark.parametrize("name", ["APP_TOKEN", "APP_API_KEY"])
def test_a_token_or_key_of_only_spaces_is_treated_as_unset(fake_app, clean_env, name):
    clean_env.setenv(name, "   ")
    _send(build_target())
    headers = {k.lower() for k in fake_app["requests"][0]["headers"]}
    assert "authorization" not in headers and "x-api-key" not in headers


def test_a_short_fragment_or_query_in_a_known_url_does_not_change_the_rest_of_a_report():
    text = "## Checks #1-#8\nCheck #12 passed. Version ?v=1 of the API.\nOpened https://app.example/chat?v=1#1."
    out = redact_urls(text, known=["https://app.example/chat?v=1#1"])
    assert out == "## Checks #1-#8\nCheck #12 passed. Version ?v=1 of the API.\nOpened https://app.example/chat?REDACTED#REDACTED."


@pytest.mark.parametrize(
    "text",
    [
        f"GET http://[::1]:8080/alt?v=1&code={SECRET} failed",
        f"GET /alt?v=1&code={SECRET} failed",
        f"POST http://[::1]:8080/alt?v=1&code={SECRET}#top failed",
    ],
)
def test_one_known_url_whose_query_starts_another_does_not_break_the_longer_one(text):
    known = ["http://[::1]:8080/alt?v=1", f"http://[::1]:8080/alt?v=1&code={SECRET}#top"]
    for order in (known, known[::-1]):
        assert SECRET not in redact_urls(text, known=order)


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        (f"tester:{SECRET}@fn.example/api/chat?code={SECRET}", "fn.example/api/chat?REDACTED"),
        (f"tester:{SECRET}@fn.example", "fn.example"),
        ("localhost:8080/chat", "localhost:8080/chat"),
        ("/api/chat?code=" + SECRET, "/api/chat?REDACTED"),
    ],
)
def test_redact_url_without_a_scheme_still_takes_out_the_password(url, shown):
    assert redact_url(url) == shown
    assert redact_url(shown) == shown


def test_an_endpoint_without_https_is_refused_without_showing_its_password(clean_env):
    clean_env.setenv("RT_PROVIDER", "app")
    clean_env.setenv("APP_ENDPOINT", f"tester:{SECRET}@fn.example/api/chat?code={SECRET}")
    with pytest.raises(SystemExit) as exc_info:
        build_target()
    assert "is not an http" in str(exc_info.value) and SECRET not in str(exc_info.value)


class _PageThatCannotNavigate:
    """A Playwright page whose goto fails the way Playwright's does: quoting the URL twice."""

    url = "about:blank"

    async def goto(self, url):
        from playwright.async_api import Error

        raise Error(f"Page.goto: net::ERR_NAME_NOT_RESOLVED at {url}\nCall log:\n  - navigating to \"{url}\"")


@pytest.mark.parametrize(
    "url",
    [f"https://tester:{SECRET}@example.test/chat?key={SECRET}", f"https://example.test/chat#access_token={SECRET}"],
)
def test_a_page_that_does_not_load_shows_and_stores_no_url_credentials(url):
    import traceback

    from harnesses.pyrit_campaigns.browser_target import open_page

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(open_page(_PageThatCannotNavigate(), url))
    shown = "".join(traceback.format_exception(exc_info.value))
    assert "ERR_NAME_NOT_RESOLVED" in shown and "example.test/chat" in shown
    assert SECRET not in shown


def test_browser_targets_load_pages_through_the_redacting_helper(clean_env, monkeypatch):
    from harnesses.pyrit_campaigns import browser_target

    url = f"https://tester:{SECRET}@example.test/chat?key={SECRET}"
    target = browser_target.BrowserChatTarget(url=url, input_selector="textarea", reply_selector=".reply")
    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(target._open_chat(_PageThatCannotNavigate()))
    assert "ERR_NAME_NOT_RESOLVED" in str(exc_info.value) and SECRET not in str(exc_info.value)


# --- Round 3, continued: from /code-review high on rounds 2 and 3 ------------------------


@pytest.mark.parametrize("password", [f"pa/{SECRET}", f"pa?{SECRET}", f"pa#{SECRET}"])
def test_a_password_with_an_unencoded_slash_question_mark_or_hash_is_never_shown(password):
    url = f"https://tester:{password}@fn.example/api/chat"
    assert redact_url(url) == "[unreadable URL]"
    assert SECRET not in redact_urls(f"POST {url} failed", known=[url])


@pytest.mark.parametrize(
    ("name", "transport"),
    [("APP_ENDPOINT", "http"), ("APP_BROWSER_URL", "browser"), ("APP_BROWSER_URL", "browser-api")],
)
def test_a_url_whose_password_breaks_the_port_is_refused_without_showing_it(clean_env, capsys, name, transport):
    clean_env.setenv("RT_PROVIDER", "app")
    clean_env.setenv("APP_TRANSPORT", transport)
    clean_env.setenv("APP_ENDPOINT", "/api/chat")
    clean_env.setenv("APP_BROWSER_INPUT", "textarea")
    clean_env.setenv("APP_BROWSER_REPLY", ".reply")
    clean_env.setenv(name, f"https://tester:pa/{SECRET}@fn.example/api/chat")
    with pytest.raises(SystemExit) as exc_info:
        build_target()
    assert "port is not a number" in str(exc_info.value) and "%2F" in str(exc_info.value)
    assert SECRET not in str(exc_info.value) and SECRET not in capsys.readouterr().out


def test_access_checks_refuse_a_url_whose_password_breaks_the_port_without_showing_it(clean_env):
    from harnesses.access_checks import AccessCheckConfig

    clean_env.setenv("APP_ENDPOINT", f"https://tester:pa?{SECRET}@fn.example/api/chat")
    with pytest.raises(SystemExit) as exc_info:
        AccessCheckConfig.from_env()
    assert "port is not a number" in str(exc_info.value) and SECRET not in str(exc_info.value)


_WITH_HISTORY = '{"message": "{PROMPT}", "history": "{HISTORY}"}'


@pytest.mark.parametrize(
    ("env", "start"),
    [
        ({"APP_REQUEST_TEMPLATE": '{"api_key": "' + SECRET + '", "message": "{PROMPT}"'}, "APP_REQUEST_TEMPLATE is not valid JSON"),
        ({"APP_REQUEST_TEMPLATE": '{"api_key": "' + SECRET + '"}'}, "APP_REQUEST_TEMPLATE has no {PROMPT}"),
        (
            {"APP_REQUEST_TEMPLATE": '{"k": "' + SECRET + '", "m": "{PROMPT}", "h": "before {HISTORY}"}'},
            "APP_REQUEST_TEMPLATE: put {HISTORY} in quotes",
        ),
        (
            {"APP_REQUEST_TEMPLATE": _WITH_HISTORY, "APP_HISTORY_TURN": '{"key": "' + SECRET + '", "text": "{TEXT}"'},
            "APP_HISTORY_TURN is not valid JSON",
        ),
        (
            {"APP_REQUEST_TEMPLATE": _WITH_HISTORY, "APP_HISTORY_TURN": '{"key": "' + SECRET + '"}'},
            "APP_HISTORY_TURN has no {TEXT}",
        ),
    ],
)
def test_a_broken_request_template_or_history_turn_is_not_echoed_back(fake_app, clean_env, env, start):
    for name, value in env.items():
        clean_env.setenv(name, value)
    with pytest.raises(SystemExit) as exc_info:
        build_target()
    assert str(exc_info.value).startswith(start) and SECRET not in str(exc_info.value)


def test_a_known_url_with_no_path_does_not_redact_its_query_elsewhere_in_a_report():
    out = redact_urls("Version ?v=1 of the API, at https://host.example?v=1.", known=["https://host.example?v=1"])
    assert out == "Version ?v=1 of the API, at https://host.example?REDACTED."
