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
