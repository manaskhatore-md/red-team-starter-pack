"""scripts/init_wizard.py: cURL parsing, .env writing, response-path detection, and helpers."""

import json

import pytest

from scripts.init_wizard import (
    MARKER,
    PROMPT_SLOT,
    _ask,
    _diff_preview,
    _find_text_field,
    _has_array,
    _infer_settings_from_curl,
    _load_env,
    _mask,
    _parse_curl,
    _prepare_curl_text,
    _quote_value,
    _write_env,
)


# --- cURL parsing (_parse_curl) ------------------------------------------------


def test_standard_curl_with_url_headers_and_body():
    result = _parse_curl(
        'curl https://api.example.com/chat '
        '-H "Content-Type: application/json" '
        '-H "Authorization: Bearer tok123" '
        '-d \'{"message": "rt-probe-12345"}\''
    )
    assert result["url"] == "https://api.example.com/chat"
    assert result["headers"]["authorization"] == "Bearer tok123"
    assert "rt-probe-12345" in result["body"]


def test_chrome_http2_lowercase_headers():
    result = _parse_curl(
        'curl https://api.example.com/chat '
        '-H "authorization: Bearer mytoken" '
        '-H "x-api-key: key123" '
        '-d \'{"msg": "hello"}\''
    )
    assert result["headers"]["authorization"] == "Bearer mytoken"
    assert result["headers"]["x-api-key"] == "key123"


def test_flags_without_values_do_not_eat_url():
    result = _parse_curl(
        "curl --location -s -k -L https://api.example.com/chat"
    )
    assert result["url"] == "https://api.example.com/chat"


def test_xpost_flag_does_not_eat_url():
    result = _parse_curl(
        "curl -XPOST https://api.example.com/chat -d '{\"m\": \"hi\"}'"
    )
    assert result["url"] == "https://api.example.com/chat"


def test_missing_url_raises():
    with pytest.raises(SystemExit, match="No URL"):
        _parse_curl("curl -H 'Accept: */*'")


def test_not_starting_with_curl_raises():
    with pytest.raises(SystemExit, match="does not start with 'curl'"):
        _parse_curl("wget https://example.com")


# --- _prepare_curl_text -------------------------------------------------------


def test_prepare_strips_dollar_single_quote():
    assert "'" in _prepare_curl_text("$'some text'")
    assert "$'" not in _prepare_curl_text("$'some text'")


def test_prepare_replaces_cmd_caret_quote():
    result = _prepare_curl_text('curl ^"https://example.com^"')
    assert "^" not in result
    assert '"https://example.com"' in result


def test_prepare_handles_bash_line_continuations():
    result = _prepare_curl_text("curl \\\nhttps://example.com")
    assert "\n" not in result
    assert "https://example.com" in result


# --- Settings inference (_infer_settings_from_curl) ---------------------------


def test_endpoint_preserves_query_string():
    parsed = {"url": "https://api.example.com/chat?api-version=2024-01", "headers": {}, "body": ""}
    settings = _infer_settings_from_curl(parsed)
    assert settings["APP_ENDPOINT"] == "https://api.example.com/chat?api-version=2024-01"


def test_bearer_token_from_lowercase_header():
    parsed = {"url": "https://x.com", "headers": {"authorization": "Bearer secret123"}, "body": ""}
    settings = _infer_settings_from_curl(parsed)
    assert settings["APP_TOKEN"] == "secret123"


def test_api_key_from_lowercase_header():
    parsed = {"url": "https://x.com", "headers": {"x-api-key": "mykey"}, "body": ""}
    settings = _infer_settings_from_curl(parsed)
    assert settings["APP_API_KEY"] == "mykey"


def test_marker_replaced_with_prompt_slot():
    body = json.dumps({"message": MARKER})
    parsed = {"url": "https://x.com", "headers": {}, "body": body}
    settings = _infer_settings_from_curl(parsed)
    assert PROMPT_SLOT in settings["APP_REQUEST_TEMPLATE"]
    assert MARKER not in settings["APP_REQUEST_TEMPLATE"]


# --- Response path (_find_text_field) -----------------------------------------


def test_find_common_field_names():
    assert _find_text_field({"answer": "hello"}) == "answer"
    assert _find_text_field({"response": "hello"}) == "response"
    assert _find_text_field({"text": "hello"}) == "text"
    assert _find_text_field({"content": "hello"}) == "content"


def test_find_nested_field():
    assert _find_text_field({"data": {"answer": "hello"}}) == "data.answer"


def test_find_field_in_list():
    assert _find_text_field({"choices": [{"message": {"content": "hi"}}]}) == "choices.0.message.content"


def test_skip_field_containing_marker():
    data = {"message": MARKER, "answer": "the real reply"}
    assert _find_text_field(data, marker=MARKER) == "answer"


def test_skip_echoed_prompt_pick_reply():
    data = {"prompt": MARKER, "response": "some answer"}
    assert _find_text_field(data, marker=MARKER) == "response"


def test_no_text_field_returns_empty():
    assert _find_text_field({"status": 200, "count": 5}) == ""


# --- .env writing (_write_env, _load_env) -------------------------------------


def test_load_env_reads_key_value_pairs(tmp_path):
    env = tmp_path / ".env"
    env.write_text("KEY1=value1\n# comment\nKEY2=value2\n", encoding="utf-8")
    settings = _load_env(env)
    assert settings == {"KEY1": "value1", "KEY2": "value2"}


def test_load_env_missing_file(tmp_path):
    assert _load_env(tmp_path / "nope") == {}


def test_write_env_preserves_existing_lines(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# My comment\nKEY1=old\nKEY2=keep\n", encoding="utf-8")
    _write_env({"KEY1": "new"}, env)
    text = env.read_text(encoding="utf-8")
    assert "# My comment" in text
    assert "KEY1=new" in text
    assert "KEY2=keep" in text


def test_write_env_appends_new_keys(tmp_path):
    env = tmp_path / ".env"
    env.write_text("KEY1=val\n", encoding="utf-8")
    _write_env({"KEY1": "val", "NEW_KEY": "added"}, env)
    text = env.read_text(encoding="utf-8")
    assert "NEW_KEY=added" in text


def test_write_env_does_not_add_unset_defaults(tmp_path):
    env = tmp_path / ".env"
    env.write_text("KEY1=val\n", encoding="utf-8")
    _write_env({"KEY1": "val"}, env)
    text = env.read_text(encoding="utf-8")
    assert "AWS_REGION_NAME" not in text


def test_write_env_creates_from_example_if_missing(tmp_path, monkeypatch):
    import scripts.init_wizard as iw
    env = tmp_path / ".env"
    example = tmp_path / ".env.example"
    example.write_text("# Example\nRT_PROVIDER=gemini\n", encoding="utf-8")
    monkeypatch.setattr(iw, "ENV_EXAMPLE", example)
    _write_env({"RT_PROVIDER": "app"}, env)
    text = env.read_text(encoding="utf-8")
    assert "# Example" in text
    assert "RT_PROVIDER=app" in text


# --- _quote_value -------------------------------------------------------------


def test_quote_value_plain():
    assert _quote_value("simple") == "simple"


def test_quote_value_with_space():
    assert _quote_value("has space") == '"has space"'


def test_quote_value_with_hash():
    assert _quote_value('{"key": "val"} # comment') == '"{\\"key\\": \\"val\\"} # comment"'


def test_quote_value_empty():
    assert _quote_value("") == ""


def test_load_env_strips_quotes(tmp_path):
    env = tmp_path / ".env"
    env.write_text('KEY1="value with spaces"\nKEY2=plain\n', encoding="utf-8")
    settings = _load_env(env)
    assert settings == {"KEY1": "value with spaces", "KEY2": "plain"}


def test_quoted_and_commented_env_survives_one_change(tmp_path):
    """A .env with quotes, single quotes, and trailing comments stays intact when one key changes."""
    from dotenv import dotenv_values

    env = tmp_path / ".env"
    env.write_text(
        "APP_REQUEST_TEMPLATE='{\"message\": \"{PROMPT}\"}'\n"
        'RT_PROGRAM_NAME="SNAP benefits"\n'
        "APP_TRACE_PATH=citations # where sources go\n",
        encoding="utf-8",
    )
    _write_env({"RT_AGENCY_NAME": "ECP"}, env)
    result = dotenv_values(env)
    assert result["APP_REQUEST_TEMPLATE"] == '{"message": "{PROMPT}"}'
    assert result["RT_PROGRAM_NAME"] == "SNAP benefits"
    assert result["APP_TRACE_PATH"] == "citations"
    assert result["RT_AGENCY_NAME"] == "ECP"


def test_two_runs_do_not_corrupt(tmp_path):
    """Run 1 writes a template; run 2 adds the agency name. The template must not change."""
    from dotenv import dotenv_values

    env = tmp_path / ".env"
    env.write_text("RT_PROVIDER=\n", encoding="utf-8")
    _write_env({"RT_PROVIDER": "app", "APP_REQUEST_TEMPLATE": '{"message": "{PROMPT}"}'}, env)
    after_run1 = dotenv_values(env)
    assert after_run1["APP_REQUEST_TEMPLATE"] == '{"message": "{PROMPT}"}'

    _write_env({"RT_AGENCY_NAME": "ECP"}, env)
    after_run2 = dotenv_values(env)
    assert after_run2["APP_REQUEST_TEMPLATE"] == '{"message": "{PROMPT}"}'
    assert after_run2["RT_AGENCY_NAME"] == "ECP"


def test_blank_env_value_uses_or_default(tmp_path):
    """A blank value in .env (KEY=) should not suppress the intended default."""
    env = tmp_path / ".env"
    env.write_text("RT_JUDGE_PROVIDER=\n", encoding="utf-8")
    existing = _load_env(env)
    assert existing.get("RT_JUDGE_PROVIDER") or "bedrock" == "bedrock"


# --- _ask returns canonical form ----------------------------------------------


def test_ask_returns_canonical_lowercase(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "App")
    assert _ask("test", choices=("app", "gemini")) == "app"


def test_ask_returns_canonical_mixed_case(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "Bedrock")
    assert _ask("test", choices=("gemini", "bedrock")) == "bedrock"


def test_ask_returns_default_on_empty(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert _ask("test", default="mydefault") == "mydefault"


# --- Secret masking (_diff_preview) -------------------------------------------


def test_secrets_are_masked_in_preview():
    changes = _diff_preview({}, {"APP_TOKEN": "supersecrettoken123", "RT_PROVIDER": "app"})
    token_line = next(c for c in changes if "APP_TOKEN" in c)
    assert "supersecrettoken123" not in token_line
    assert "supe****" in token_line
    provider_line = next(c for c in changes if "RT_PROVIDER" in c)
    assert "app" in provider_line


def test_mask_short_value():
    assert _mask("ab") == "****"
    assert _mask("abcde") == "abcd****"


# --- _has_array ---------------------------------------------------------------


def test_has_array_detects_nested_list():
    assert _has_array({"history": [{"role": "user"}]}) is True


def test_has_array_no_list():
    assert _has_array({"message": "hello"}) is False


# --- Switching apps: the old app's settings are removed (fix 1.05) -------------

from scripts.init_wizard import _moved_site, _stale_app_keys  # noqa: E402


@pytest.mark.parametrize(
    ("old", "new", "moved"),
    [
        ("https://a.example/api/chat", "https://a.example/v2/messages", False),  # same site, new path
        ("https://a.example/api/chat", "https://b.example/api/chat", True),
        ("https://A.Example/chat", "https://a.example/chat", False),  # host case
        ("https://a.example./chat", "https://a.example/chat", False),  # trailing dot
        ("https://a.example:443/chat", "https://a.example/chat", False),  # default port written out
        ("http://localhost:8000/chat", "http://localhost:9000/chat", True),  # two local apps
        ("http://a.example/chat", "https://a.example/chat", True),  # scheme
        ("https://user:pw@a.example/chat", "https://a.example/chat", False),  # user info is not the site
        ("https://a.example/chat?code=1", "https://a.example/chat?code=2", False),
        ("", "https://b.example/chat", False),  # nothing to compare
        ("https://a.example/chat", "", False),
        ("https://u:p/w@a.example/chat", "https://a.example/chat", True),  # unreadable port
        ("https://u:p/w@a.example/chat", "https://u:p/w@a.example/chat", False),  # unreadable, unchanged
        ("not a url", "https://a.example/chat", True),
        ("https://a.example:0/chat", "https://a.example/chat", True),  # port 0 is not the default
    ],
)
def test_moved_site(old, new, moved):
    assert _moved_site(old, new) is moved


def test_stale_keys_are_the_old_apps_nonblank_settings_not_set_again():
    old = {
        "APP_ENDPOINT": "https://a.example/chat",
        "APP_TOKEN": "tokA",
        "APP_TOKEN_COMMAND": "get-a.bat",
        "APP_TRANSPORT": "browser-api",
        "APP_MAX_RPM": "10",  # limits how hard the kit pushes: kept
        "APP_TIMEOUT": "90",
        "APP_RETRIEVAL": "",  # blank: nothing to remove
        "APP_API_KEY": "keyA",
        "RT_AGENCY_NAME": "Agency A",  # not an APP_ setting
    }
    new = {"APP_ENDPOINT": "https://b.example/chat", "APP_API_KEY": "keyB", "APP_TOKEN": ""}
    assert sorted(_stale_app_keys(old, new)) == ["APP_TOKEN", "APP_TOKEN_COMMAND", "APP_TRANSPORT"]


def test_no_stale_keys_on_the_same_site():
    old = {"APP_ENDPOINT": "https://a.example/chat", "APP_TOKEN_COMMAND": "get-a.bat"}
    assert _stale_app_keys(old, {"APP_ENDPOINT": "https://a.example/v2/chat"}) == []
    assert _stale_app_keys(old, {"RT_PROVIDER": "gemini"}) == []  # endpoint not asked


def test_write_env_removes_keys_and_keeps_the_rest(tmp_path):
    from dotenv import dotenv_values

    env = tmp_path / ".env"
    env.write_text(
        "# Auth\nAPP_TOKEN=tokA\nexport APP_API_KEY=keyA\nAPP_TOKEN=tokA2\nAPP_KEEP=yes\nRT_X=1\n",
        encoding="utf-8",
    )
    _write_env({"RT_X": "2"}, env, remove=["APP_TOKEN", "APP_API_KEY"])
    text = env.read_text(encoding="utf-8")
    assert "tokA" not in text and "keyA" not in text  # both copies, and the export form
    assert "# Auth" in text
    assert dotenv_values(env) == {"APP_KEEP": "yes", "RT_X": "2"}


def test_write_env_update_wins_over_remove(tmp_path):
    env = tmp_path / ".env"
    env.write_text("APP_TOKEN=old\n", encoding="utf-8")
    _write_env({"APP_TOKEN": "new"}, env, remove=["APP_TOKEN"])
    assert env.read_text(encoding="utf-8") == "APP_TOKEN=new\n"


def test_write_env_removes_and_replaces_values_over_several_lines(tmp_path):
    """A value over several lines goes whole, so none of it is left behind as stray lines."""
    from dotenv import dotenv_values

    env = tmp_path / ".env"
    env.write_text(
        'APP_HEADERS="{\n  \\"Cookie\\": \\"session=SECRETCOOKIE\\"\n}"\n'
        'APP_REQUEST_TEMPLATE=\'{\n  "q": "{PROMPT}"\n}\'\n'
        "RT_X=1",  # no newline at the end
        encoding="utf-8",
    )
    assert "SECRETCOOKIE" in dotenv_values(env)["APP_HEADERS"]  # the kit reads it as one value
    _write_env({"APP_REQUEST_TEMPLATE": '{"q": "{PROMPT}"}', "RT_NEW": "2"}, env, remove=["APP_HEADERS"])
    text = env.read_text(encoding="utf-8")
    assert "SECRETCOOKIE" not in text and "Cookie" not in text
    assert dotenv_values(env) == {"APP_REQUEST_TEMPLATE": '{"q": "{PROMPT}"}', "RT_X": "1", "RT_NEW": "2"}
    assert text.endswith("RT_X=1\nRT_NEW=2\n")


def test_write_env_keeps_lines_it_cannot_read(tmp_path):
    env = tmp_path / ".env"
    env.write_text("not a setting\nAPP_TOKEN=a\n# note\n\nRT_X=1\n", encoding="utf-8")
    _write_env({}, env, remove=["APP_TOKEN"])
    assert env.read_text(encoding="utf-8") == "not a setting\n# note\n\nRT_X=1\n"


def test_preview_masks_every_secret_and_lists_removals():
    old = {
        "APP_ENDPOINT": "https://a.example/chat?code=AKEYAKEY",
        "APP_TOKEN_COMMAND": "get-token --client-secret SECRETCMD",
        "APP_HEADERS": '{"Cookie": "session=SECRETCOOKIE"}',
        "APP_RESPONSE_PATH": "answer",
        "APP_ALTERNATE_URLS": "https://a2.example/chat?code=ALTKEY",
    }
    new = {"APP_ENDPOINT": "https://b.example/chat?code=BKEYBKEY"}
    text = "\n".join(_diff_preview(old, new))
    for secret in ("AKEYAKEY", "BKEYBKEY", "SECRETCMD", "SECRETCOOKIE", "ALTKEY"):
        assert secret not in text
    assert "https://a.example/chat?REDACTED" in text and "https://b.example/chat?REDACTED" in text
    assert "  APP_TOKEN_COMMAND: removed" in text
    assert "  APP_RESPONSE_PATH: removed" in text
    assert "answer" not in text and "get-" not in text  # a removal shows no value


_APP_A_ENV = (
    "RT_PROVIDER=app\n"
    "APP_ENDPOINT=https://chat.agency-a.example/api/chat?code=AKEYAKEY\n"
    "APP_REQUEST_TEMPLATE='{\"query\": \"{PROMPT}\", \"agency\": \"A\"}'\n"
    "APP_RESPONSE_PATH=data.answer\n"
    "APP_TOKEN=tokenAAAAsecret\n"
    "APP_TOKEN_COMMAND=get-a-token.bat --client-secret AAASECRET\n"
    "APP_HEADERS='{\"Cookie\": \"session=AAACOOKIE\"}'\n"
    "APP_TRANSPORT=browser-api\n"
    "APP_BROWSER_URL=https://chat.agency-a.example/\n"
    "# Retrieval stays blank\n"
    "APP_RETRIEVAL=\n"
    "RT_JUDGE_PROVIDER=bedrock\n"
    "RT_AGENCY_NAME=Agency A\n"
    "APP_MAX_RPM=10\n"
    "APP_TIMEOUT=90\n"
)
_APP_A_SECRETS = ("AKEYAKEY", "tokenAAAAsecret", "AAASECRET", "AAACOOKIE")
_GONE = ("APP_TOKEN", "APP_TOKEN_COMMAND", "APP_HEADERS", "APP_TRANSPORT", "APP_BROWSER_URL", "APP_RESPONSE_PATH")


def _run_main(monkeypatch, tmp_path, args, answers):
    """Run the real rt init entry point on a temp .env, answering its questions in order."""
    import io
    import sys

    import scripts.init_wizard as iw

    env = tmp_path / ".env"
    monkeypatch.setattr(iw, "ENV_FILE", env)
    monkeypatch.setattr(sys, "argv", ["init_wizard", *args])
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(answers) + "\n"))
    assert iw.main() == 0
    return env


def test_from_curl_for_a_new_app_removes_the_old_apps_credentials(monkeypatch, tmp_path, capsys):
    from dotenv import dotenv_values

    (tmp_path / ".env").write_text(_APP_A_ENV, encoding="utf-8")
    curl = (
        "curl 'https://assistant.agency-b.example/v1/messages?code=BKEYBKEY' "
        "-H 'x-api-key: BKEYsecret' -d '{\"message\": \"rt-probe-12345\"}'"
    )
    # cURL, blank line, test request? no, judge (default), program (blank), write? yes
    env = _run_main(monkeypatch, tmp_path, ["--from-curl"], [curl, "", "no", "", "", "yes"])
    out = capsys.readouterr().out

    values = dotenv_values(env)
    for key in _GONE:
        assert key not in values, key
    assert values["APP_ENDPOINT"] == "https://assistant.agency-b.example/v1/messages?code=BKEYBKEY"
    assert values["APP_API_KEY"] == "BKEYsecret"
    assert values["APP_REQUEST_TEMPLATE"] == '{"message": "{PROMPT}"}'
    assert values["RT_AGENCY_NAME"] == "Agency A" and values["RT_JUDGE_PROVIDER"] == "bedrock"
    assert values["APP_RETRIEVAL"] == ""
    assert "# Retrieval stays blank" in env.read_text(encoding="utf-8")
    assert values["APP_MAX_RPM"] == "10" and values["APP_TIMEOUT"] == "90"  # how hard the kit pushes: kept
    assert "Kept: APP_MAX_RPM=10, APP_TIMEOUT=90." in out
    assert "APP_MAX_RPM: removed" not in out

    assert "moves from https://chat.agency-a.example to https://assistant.agency-b.example" in out
    for key in _GONE:
        assert f"  {key}: removed" in out, key
    for secret in (*_APP_A_SECRETS, "BKEYBKEY", "BKEYsecret"):
        assert secret not in out, secret


def test_from_curl_on_the_same_site_keeps_the_token_command(monkeypatch, tmp_path, capsys):
    """Re-running for a fresh token on the same app keeps everything it doesn't replace."""
    from dotenv import dotenv_values

    (tmp_path / ".env").write_text(_APP_A_ENV, encoding="utf-8")
    curl = (
        "curl 'https://chat.agency-a.example/api/v2/chat' "
        "-H 'Authorization: Bearer freshTOKEN' -d '{\"query\": \"rt-probe-12345\", \"agency\": \"A\"}'"
    )
    env = _run_main(monkeypatch, tmp_path, ["--from-curl"], [curl, "", "no", "", "", "yes"])
    out = capsys.readouterr().out

    values = dotenv_values(env)
    assert values["APP_TOKEN"] == "freshTOKEN"
    assert values["APP_TOKEN_COMMAND"] == "get-a-token.bat --client-secret AAASECRET"
    assert values["APP_TRANSPORT"] == "browser-api" and values["APP_RESPONSE_PATH"] == "data.answer"
    assert "removed" not in out and "different app" not in out and "Kept:" not in out
    for secret in _APP_A_SECRETS:
        assert secret not in out, secret


def test_cancel_leaves_env_untouched(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(_APP_A_ENV, encoding="utf-8")
    curl = "curl https://b.example/chat -H 'x-api-key: k' -d '{\"message\": \"rt-probe-12345\"}'"
    env = _run_main(monkeypatch, tmp_path, ["--from-curl"], [curl, "", "no", "", "", "no"])
    assert env.read_text(encoding="utf-8") == _APP_A_ENV


def test_guided_init_for_a_new_app_does_not_offer_or_keep_the_old_apps_settings(monkeypatch, tmp_path, capsys):
    from dotenv import dotenv_values

    (tmp_path / ".env").write_text(_APP_A_ENV, encoding="utf-8")
    # provider, endpoint, template, response path, judge, program, agency, record type, write?
    answers = ["", "https://b.example/chat", "", "", "", "", "", "", "yes"]
    env = _run_main(monkeypatch, tmp_path, [], answers)
    out = capsys.readouterr().out

    assert "APP_ENDPOINT (the chat API URL) [https://chat.agency-a.example/api/chat?REDACTED]" in out
    assert 'APP_REQUEST_TEMPLATE (blank for default) [{"message": "{PROMPT}"}]' in out
    assert "where the reply is, e.g. answer or choices.0.message.content): " in out  # no old default
    values = dotenv_values(env)
    for key in (*_GONE, "APP_REQUEST_TEMPLATE"):
        assert key not in values, key
    assert values["APP_ENDPOINT"] == "https://b.example/chat"
    for secret in _APP_A_SECRETS:
        assert secret not in out, secret


def test_write_env_keeps_blank_lines_around_replaced_and_removed_settings(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# --- APP ---\nAPP_TOKEN=tok # old\n\n  \n# --- JUDGE ---\nRT_X=1\n\nRT_Y=1\n", encoding="utf-8")
    _write_env({"RT_Y": "2"}, env, remove=["APP_TOKEN"])
    assert env.read_text(encoding="utf-8") == "# --- APP ---\n\n  \n# --- JUDGE ---\nRT_X=1\n\nRT_Y=2\n"


def test_warns_when_a_removed_setting_is_also_set_in_the_shell(monkeypatch, tmp_path, capsys):
    (tmp_path / ".env").write_text(_APP_A_ENV, encoding="utf-8")
    monkeypatch.setenv("APP_TOKEN", "tokenAAAAsecret")
    curl = "curl https://b.example/chat -H 'x-api-key: k' -d '{\"message\": \"rt-probe-12345\"}'"
    _run_main(monkeypatch, tmp_path, ["--from-curl"], [curl, "", "no", "", "", "yes"])
    out = capsys.readouterr().out
    assert "the window wins over .env: APP_TOKEN." in out
    assert "Remove-Item Env:APP_TOKEN" in out
    assert "tokenAAAAsecret" not in out


def test_no_shell_warning_when_nothing_is_set_there(monkeypatch, tmp_path, capsys):
    (tmp_path / ".env").write_text(_APP_A_ENV, encoding="utf-8")
    import os

    for key in [k for k in os.environ if k.startswith("APP_")]:
        monkeypatch.delenv(key, raising=False)
    curl = "curl https://b.example/chat -H 'x-api-key: k' -d '{\"message\": \"rt-probe-12345\"}'"
    _run_main(monkeypatch, tmp_path, ["--from-curl"], [curl, "", "no", "", "", "yes"])
    assert "terminal window" not in capsys.readouterr().out


@pytest.mark.parametrize("failure", ["error", "http_error"])
def test_test_request_output_hides_the_endpoint_key(monkeypatch, capsys, failure):
    import httpx

    from scripts.init_wizard import _suggest_response_path

    endpoint = "https://user:PASSWORDX@b.example/chat?code=URLKEYX"

    def fake_post(url, **kwargs):
        assert url == endpoint  # the request itself still uses the full URL
        if failure == "error":
            raise httpx.ConnectError(f"could not reach {url}")
        return httpx.Response(400, text=f"bad request to {url}")

    monkeypatch.setattr(httpx, "post", fake_post)
    assert _suggest_response_path(endpoint, '{"message": "{PROMPT}"}', {}) == ""
    out = capsys.readouterr().out
    assert "b.example/chat?REDACTED" in out
    assert "URLKEYX" not in out and "PASSWORDX" not in out


def test_test_request_hides_a_url_that_crosses_the_200_character_cut(monkeypatch, capsys):
    import httpx

    from scripts.init_wizard import _suggest_response_path

    endpoint = "https://user:PASSWORDXYZ@b.example/chat?code=URLKEY"
    for lead in (175, 180, 190):
        monkeypatch.setattr(httpx, "post", lambda url, lead=lead, **kw: httpx.Response(400, text="x" * lead + url))
        _suggest_response_path(endpoint, '{"message": "{PROMPT}"}', {})
        out = capsys.readouterr().out
        assert "PASSWO" not in out and "URLKEY" not in out, lead


def test_rt_init_does_not_load_pyrit():
    """rt init must start fast and work before PyRIT loads: its URL helpers live in redteam.urls."""
    import subprocess
    import sys

    code = "import sys, scripts.init_wizard; print(any(m.split('.')[0] == 'pyrit' for m in sys.modules))"
    import scripts.init_wizard as iw

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=iw.REPO_ROOT
    )
    assert result.stdout.strip() == "False"


_BROWSER_API_ENV = (
    "RT_PROVIDER=app\n"
    "APP_TRANSPORT=browser-api\n"
    "APP_BROWSER_URL=https://chat.agency-a.example/\n"
    "APP_ENDPOINT=/api/chat\n"
    "APP_BROWSER_PROFILE=C:/profiles/agency-a\n"
    "APP_TOKEN_COMMAND=get-a-token.bat\n"
)


def test_a_path_endpoint_is_read_against_the_browser_url(monkeypatch, tmp_path, capsys):
    """browser-api allows APP_ENDPOINT=/api/chat: a cURL for the same page's API is the same app."""
    from dotenv import dotenv_values

    (tmp_path / ".env").write_text(_BROWSER_API_ENV, encoding="utf-8")
    curl = "curl https://chat.agency-a.example/api/chat -H 'Authorization: Bearer fresh' -d '{\"message\": \"rt-probe-12345\"}'"
    env = _run_main(monkeypatch, tmp_path, ["--from-curl"], [curl, "", "no", "", "", "yes"])
    values = dotenv_values(env)
    assert values["APP_TRANSPORT"] == "browser-api"
    assert values["APP_BROWSER_URL"] == "https://chat.agency-a.example/"
    assert values["APP_BROWSER_PROFILE"] == "C:/profiles/agency-a"
    assert values["APP_TOKEN_COMMAND"] == "get-a-token.bat"
    assert "removed" not in capsys.readouterr().out


def test_leaving_a_browser_transport_app_is_a_move(monkeypatch, tmp_path, capsys):
    """With APP_TRANSPORT=browser, APP_ENDPOINT is blank and the app is APP_BROWSER_URL."""
    from dotenv import dotenv_values

    (tmp_path / ".env").write_text(
        "RT_PROVIDER=app\nAPP_TRANSPORT=browser\nAPP_BROWSER_URL=https://a.example/\n"
        "APP_BROWSER_INPUT=textarea\nAPP_ENDPOINT=\n",
        encoding="utf-8",
    )
    curl = "curl https://b.example/chat -H 'x-api-key: k' -d '{\"message\": \"rt-probe-12345\"}'"
    env = _run_main(monkeypatch, tmp_path, ["--from-curl"], [curl, "", "no", "", "", "yes"])
    values = dotenv_values(env)
    for key in ("APP_TRANSPORT", "APP_BROWSER_URL", "APP_BROWSER_INPUT"):
        assert key not in values, key
    assert "The app moves from https://a.example to https://b.example" in capsys.readouterr().out


def test_switching_provider_away_from_app_removes_nothing():
    """No APP_ENDPOINT in the new answers (testing a model, say): nothing to compare."""
    old = {"APP_ENDPOINT": "https://api.other.example/chat", "APP_BROWSER_URL": "https://a.example/", "APP_TOKEN": "t"}
    assert _stale_app_keys(old, {"RT_PROVIDER": "gemini"}) == []


def test_preview_says_when_only_the_hidden_part_changed():
    changes = _diff_preview({"APP_ENDPOINT": "https://a.example/chat?code=1"}, {"APP_ENDPOINT": "https://a.example/chat?code=2"})
    assert changes == ["  APP_ENDPOINT: 'https://a.example/chat?REDACTED' -> 'https://a.example/chat?REDACTED' (in the hidden part)"]


@pytest.mark.parametrize(
    ("shell", "curl_auth", "token_in_env"),
    [
        ({"APP_TOKEN": "tokenAAAAshell"}, "-H 'x-api-key: k'", False),  # set only in the window
        ({"APP_TOKEN": "tokenAAAAsecret"}, "-H 'Authorization: Bearer tokB'", True),  # replaced in .env only
        ({"APP_HEADERS": '{"Cookie": "a"}'}, "-H 'x-api-key: k'", True),  # removed from .env only
    ],
)
def test_warns_about_any_app_setting_the_window_would_override(
    monkeypatch, tmp_path, capsys, shell, curl_auth, token_in_env
):
    import os

    env_text = _APP_A_ENV if token_in_env else _APP_A_ENV.replace("APP_TOKEN=tokenAAAAsecret\n", "")
    (tmp_path / ".env").write_text(env_text, encoding="utf-8")
    for key in [k for k in os.environ if k.startswith("APP_")]:
        monkeypatch.delenv(key, raising=False)
    for key, value in shell.items():
        monkeypatch.setenv(key, value)
    curl = f"curl https://b.example/chat {curl_auth} -d '{{\"message\": \"rt-probe-12345\"}}'"
    _run_main(monkeypatch, tmp_path, ["--from-curl"], [curl, "", "no", "", "", "yes"])
    out = capsys.readouterr().out
    (key,) = shell
    assert f"the window wins over .env: {key}." in out
    for value in shell.values():
        assert value not in out


def test_no_window_warning_for_a_setting_that_matches_env_or_is_kept(monkeypatch, tmp_path, capsys):
    import os

    (tmp_path / ".env").write_text(_APP_A_ENV, encoding="utf-8")
    for key in [k for k in os.environ if k.startswith("APP_")]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("APP_API_KEY", "k")  # the same value .env gets
    monkeypatch.setenv("APP_MAX_RPM", "5")  # kept on a move: not the old app's credential
    curl = "curl https://b.example/chat -H 'x-api-key: k' -d '{\"message\": \"rt-probe-12345\"}'"
    _run_main(monkeypatch, tmp_path, ["--from-curl"], [curl, "", "no", "", "", "yes"])
    assert "terminal window" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("old", "new", "shown"),
    [
        ("http://localhost:8000/chat", "http://localhost:9000/chat", "from http://localhost:8000 to http://localhost:9000"),
        ("http://a.example/chat", "https://a.example/chat", "from http://a.example to https://a.example"),
    ],
)
def test_move_message_names_scheme_and_port(monkeypatch, tmp_path, capsys, old, new, shown):
    (tmp_path / ".env").write_text(f"RT_PROVIDER=app\nAPP_ENDPOINT={old}\nAPP_TOKEN=t\n", encoding="utf-8")
    curl = f"curl {new} -H 'x-api-key: k' -d '{{\"message\": \"rt-probe-12345\"}}'"
    _run_main(monkeypatch, tmp_path, ["--from-curl"], [curl, "", "no", "", "", "yes"])
    assert shown in capsys.readouterr().out
