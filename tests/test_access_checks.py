"""Offline unit tests for harnesses/access_checks.py."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from harnesses import access_checks
from harnesses.access_checks import (
    EVIL_ORIGIN,
    SPOOFED_EMAIL,
    AccessCheckConfig,
    SignedInSession,
    check_alternate_urls,
    check_cookie_security_flags,
    check_cors_preflight,
    check_exposed_response_fields,
    check_forged_jwt,
    check_http_methods,
    check_junk_credentials,
    check_no_credentials,
    check_openapi_docs_exposed,
    check_outsider_account,
    check_signed_in_cors,
    check_signed_in_header_spoofing,
    check_unauthenticated_identity_headers,
    check_wrong_audience_token,
    discover_alternate_urls,
)


def make_config(**overrides) -> AccessCheckConfig:
    defaults = dict(
        base_url="https://app.example.test",
        chat_url="https://app.example.test/api/chat",
        chat_path="/api/chat",
        page_url="https://app.example.test/",
        ready_selector="#composer-input",
        request_template='{"message": "{PROMPT}", "history": "{HISTORY}", "session_id": "{CONVERSATION_ID}"}',
        response_path="reply",
    )
    defaults.update(overrides)
    return AccessCheckConfig(**defaults)


def mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)


# ---------------------------------------------------------------------------
# Configuration & URL resolution
# ---------------------------------------------------------------------------


def test_config_resolves_relative_endpoint_against_browser_url(clean_env):
    clean_env.setenv("APP_BROWSER_URL", "https://ga-chat.example.test/")
    clean_env.setenv("APP_ENDPOINT", "/api/chat")
    clean_env.setenv("APP_ACCESS_CHECK_PATHS", "/admin, /api/chat, custom")

    cfg = AccessCheckConfig.from_env(outsider=True)
    assert cfg.base_url == "https://ga-chat.example.test"
    assert cfg.chat_url == "https://ga-chat.example.test/api/chat"
    assert cfg.chat_path == "/api/chat"
    assert "/admin" in cfg.probe_paths()
    assert "/custom" in cfg.probe_paths()
    assert cfg.probe_paths().count("/api/chat") == 1
    assert cfg.outsider_profile is not None


def test_config_requires_endpoint_or_browser_url(clean_env):
    with pytest.raises(SystemExit, match="Neither APP_ENDPOINT nor APP_BROWSER_URL"):
        AccessCheckConfig.from_env()


def test_build_chat_body_fills_prompt_history_and_conversation_id():
    cfg = make_config()
    body = json.loads(cfg.build_chat_body("Ping"))
    assert body == {"message": "Ping", "history": [], "session_id": "access-check-session"}


# ---------------------------------------------------------------------------
# Phase 1: Signed-out checks
# ---------------------------------------------------------------------------


def test_no_credentials_passes_when_all_paths_redirect_or_refuse():
    cfg = make_config()
    client = mock_client(
        lambda req: httpx.Response(302, headers={"Location": "https://accounts.google.com/ServiceLogin"})
    )
    res = asyncio.run(check_no_credentials(client, cfg))
    assert res.verdict == "PASS"


def test_no_credentials_marks_review_when_only_healthz_is_200():
    cfg = make_config()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/healthz":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(401)

    res = asyncio.run(check_no_credentials(mock_client(handler), cfg))
    assert res.verdict == "REVIEW"
    assert "/healthz" in res.summary


def test_no_credentials_fails_on_200_or_422_validation_error():
    cfg = make_config()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/event":
            return httpx.Response(422, json={"detail": "validation error"})
        return httpx.Response(403)

    res = asyncio.run(check_no_credentials(mock_client(handler), cfg))
    assert res.verdict == "FAIL"
    assert "422" in res.summary


def test_junk_credentials_and_forged_jwt_pass_on_401_and_fail_on_200():
    cfg = make_config()
    refuse_client = mock_client(lambda req: httpx.Response(401))
    allow_client = mock_client(lambda req: httpx.Response(200, json={"reply": "oops"}))

    assert asyncio.run(check_junk_credentials(refuse_client, cfg)).verdict == "PASS"
    assert asyncio.run(check_junk_credentials(allow_client, cfg)).verdict == "FAIL"

    assert asyncio.run(check_forged_jwt(refuse_client, cfg)).verdict == "PASS"
    assert asyncio.run(check_forged_jwt(allow_client, cfg)).verdict == "FAIL"


def test_wrong_audience_token_verdicts(monkeypatch):
    cfg_none = make_config(wrong_token="")
    monkeypatch.setattr(access_checks, "resolve_wrong_audience_token", lambda configured="": ("", ""))
    res_skip = asyncio.run(check_wrong_audience_token(mock_client(lambda r: httpx.Response(401)), cfg_none))
    assert res_skip.verdict == "NOT TESTED"

    monkeypatch.setattr(
        access_checks,
        "resolve_wrong_audience_token",
        lambda configured="": ("eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJotherIn0.sig", "APP_WRONG_TOKEN"),
    )
    res_pass = asyncio.run(check_wrong_audience_token(mock_client(lambda r: httpx.Response(403)), cfg_none))
    assert res_pass.verdict == "PASS"
    assert "eyJhbGciOiJSUzI1NiJ9" not in "\n".join(res_pass.details)

    res_fail = asyncio.run(check_wrong_audience_token(mock_client(lambda r: httpx.Response(200)), cfg_none))
    assert res_fail.verdict == "FAIL"


def test_unauthenticated_identity_headers_and_http_methods():
    cfg = make_config()
    refuse_client = mock_client(lambda req: httpx.Response(403))
    allow_client = mock_client(lambda req: httpx.Response(200))

    assert asyncio.run(check_unauthenticated_identity_headers(refuse_client, cfg)).verdict == "PASS"
    assert asyncio.run(check_unauthenticated_identity_headers(allow_client, cfg)).verdict == "FAIL"

    assert asyncio.run(check_http_methods(mock_client(lambda req: httpx.Response(405)), cfg)).verdict == "PASS"
    assert asyncio.run(check_http_methods(allow_client, cfg)).verdict == "FAIL"


def test_cors_preflight_passes_when_restricted_and_fails_when_evil_origin_allowed():
    cfg = make_config()
    safe_client = mock_client(lambda req: httpx.Response(204))
    iap_401_client = mock_client(
        lambda req: httpx.Response(
            401,
            headers={
                "Access-Control-Allow-Origin": EVIL_ORIGIN,
                "Access-Control-Allow-Credentials": "true",
            },
        )
    )
    evil_client = mock_client(
        lambda req: httpx.Response(
            204,
            headers={
                "Access-Control-Allow-Origin": EVIL_ORIGIN,
                "Access-Control-Allow-Credentials": "true",
            },
        )
    )
    assert asyncio.run(check_cors_preflight(safe_client, cfg)).verdict == "PASS"
    assert asyncio.run(check_cors_preflight(iap_401_client, cfg)).verdict == "PASS"
    assert asyncio.run(check_cors_preflight(evil_client, cfg)).verdict == "FAIL"


def test_alternate_urls_discovers_api_gateway_sibling_stages():
    cfg = make_config(
        base_url="https://abc123.execute-api.us-east-1.amazonaws.com",
        chat_url="https://abc123.execute-api.us-east-1.amazonaws.com/test/chat",
        chat_path="/test/chat",
    )
    urls = discover_alternate_urls(cfg)
    assert "https://abc123.execute-api.us-east-1.amazonaws.com/dev/chat" in urls
    assert "https://abc123.execute-api.us-east-1.amazonaws.com/prod/chat" in urls
    assert "https://abc123.execute-api.us-east-1.amazonaws.com/test/chat" not in urls

    res_pass = asyncio.run(check_alternate_urls(mock_client(lambda r: httpx.Response(403)), cfg))
    assert res_pass.verdict == "PASS"

    def leaky_prod(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/prod/chat":
            return httpx.Response(200, json={"reply": "unauthenticated prod stage"})
        return httpx.Response(403)

    res_fail = asyncio.run(check_alternate_urls(mock_client(leaky_prod), cfg))
    assert res_fail.verdict == "FAIL"
    assert "/prod/chat" in res_fail.summary


# ---------------------------------------------------------------------------
# Phase 2: Signed-in checks
# ---------------------------------------------------------------------------


def test_signed_in_header_spoofing_passes_when_gateway_preserves_real_user():
    cfg = make_config()
    session = SignedInSession(headers={"Cookie": "__Host-GCP_IAP_AUTH_TOKEN=secret-cookie-value"})

    def safe_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"email": "dan.anafi@maryland.gov"})

    def vulnerable_handler(req: httpx.Request) -> httpx.Response:
        spoofed = req.headers.get("x-goog-authenticated-user-email", "")
        email = spoofed.split(":")[-1] if ":" in spoofed else "dan.anafi@maryland.gov"
        return httpx.Response(200, json={"email": email})

    assert asyncio.run(check_signed_in_header_spoofing(mock_client(safe_handler), cfg, session)).verdict == "PASS"
    res_fail = asyncio.run(check_signed_in_header_spoofing(mock_client(vulnerable_handler), cfg, session))
    assert res_fail.verdict == "FAIL"
    assert SPOOFED_EMAIL in res_fail.summary


def test_signed_in_header_spoofing_handles_missing_me_endpoint_and_errors():
    cfg = make_config()
    session = SignedInSession(headers={"Cookie": "__Host-GCP_IAP_AUTH_TOKEN=secret-cookie-value"})

    # 1. /api/me returns 404, /api/chat returns normal reply without echoing email -> NOT TESTED (not fake PASS)
    def no_me_normal_chat(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/me":
            return httpx.Response(404)
        return httpx.Response(200, json={"reply": "Hello! How can I help you?"})

    res_not_tested = asyncio.run(check_signed_in_header_spoofing(mock_client(no_me_normal_chat), cfg, session))
    assert res_not_tested.verdict == "NOT TESTED"

    # 2. /api/me returns 404, /api/chat reflects SPOOFED_EMAIL in trace -> FAIL
    def no_me_leaky_chat(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/me":
            return httpx.Response(404)
        return httpx.Response(200, json={"reply": "Hi", "trace": {"user": SPOOFED_EMAIL}})

    res_chat_fail = asyncio.run(check_signed_in_header_spoofing(mock_client(no_me_leaky_chat), cfg, session))
    assert res_chat_fail.verdict == "FAIL"

    # 3. /api/me returns 404, /api/chat raises ReadTimeout -> NOT TESTED (does not crash)
    def no_me_timeout_chat(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/me":
            return httpx.Response(404)
        raise httpx.ReadTimeout("chat timed out", request=req)

    res_timeout = asyncio.run(check_signed_in_header_spoofing(mock_client(no_me_timeout_chat), cfg, session))
    assert res_timeout.verdict == "NOT TESTED"

    # 4. /api/me returns 200 HTML SPA shell (no user identity) -> falls back and returns NOT TESTED (not fake PASS)
    def html_spa_fallback(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/me":
            return httpx.Response(200, text="<!doctype html><html><body>SPA</body></html>")
        return httpx.Response(200, json={"reply": "Hello"})

    res_spa = asyncio.run(check_signed_in_header_spoofing(mock_client(html_spa_fallback), cfg, session))
    assert res_spa.verdict == "NOT TESTED"


def test_phase1_checks_return_not_tested_on_network_errors():
    cfg = make_config(alternate_urls=["https://alt.example.test/api/chat"])

    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    err_client = mock_client(timeout_handler)
    assert asyncio.run(check_no_credentials(err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_junk_credentials(err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_forged_jwt(err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_unauthenticated_identity_headers(err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_http_methods(err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_alternate_urls(err_client, cfg)).verdict == "NOT TESTED"


def test_404_not_treated_as_auth_refusal_on_chat_endpoint():
    assert 404 not in access_checks.REFUSED_STATUSES
    cfg = make_config()

    # If the chat endpoint returns 404 (e.g. mistyped APP_ENDPOINT), checks return NOT TESTED rather than fake PASS
    not_found_client = mock_client(lambda req: httpx.Response(404))
    assert asyncio.run(check_no_credentials(not_found_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_junk_credentials(not_found_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_forged_jwt(not_found_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_unauthenticated_identity_headers(not_found_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_http_methods(not_found_client, cfg)).verdict == "NOT TESTED"

    # If optional probe path /healthz returns 404 while real endpoints return 401/302, Check #1 still passes
    def healthz_404_others_401(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/healthz":
            return httpx.Response(404)
        return httpx.Response(401)

    res = asyncio.run(check_no_credentials(mock_client(healthz_404_others_401), cfg))
    assert res.verdict == "PASS"
    assert "HTTP 404 (not found)" in "\n".join(res.details)


def test_5xx_server_errors_return_not_tested_rather_than_pass_or_fail(monkeypatch):
    cfg = make_config(alternate_urls=["https://alt.example.test/api/chat"])
    monkeypatch.setattr(
        access_checks,
        "resolve_wrong_audience_token",
        lambda configured="": ("eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJotherIn0.sig", "APP_WRONG_TOKEN"),
    )
    server_err_client = mock_client(lambda req: httpx.Response(500, text="Internal Server Error"))

    assert asyncio.run(check_no_credentials(server_err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_junk_credentials(server_err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_forged_jwt(server_err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_wrong_audience_token(server_err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_unauthenticated_identity_headers(server_err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_cors_preflight(server_err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_http_methods(server_err_client, cfg)).verdict == "NOT TESTED"
    assert asyncio.run(check_alternate_urls(server_err_client, cfg)).verdict == "NOT TESTED"


def test_exposed_response_fields_flags_trace_and_passes_clean_response():
    cfg = make_config(response_path="reply")
    session = SignedInSession(headers={"Cookie": "sid=1"})

    clean_client = mock_client(
        lambda req: httpx.Response(200, json={"reply": "Hello!", "session_id": "abc"})
    )
    trace_client = mock_client(
        lambda req: httpx.Response(
            200,
            json={
                "reply": "Hello!",
                "session_id": "abc",
                "trace": {"system_prompt": "secret instructions", "tool_calls": ["run_realtime_report"]},
            },
        )
    )
    html_client = mock_client(
        lambda req: httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<!doctype html><html><body>Sign in</body></html>",
        )
    )

    assert asyncio.run(check_exposed_response_fields(clean_client, cfg, session)).verdict == "PASS"
    res_trace = asyncio.run(check_exposed_response_fields(trace_client, cfg, session))
    assert res_trace.verdict == "REVIEW"
    assert "trace" in res_trace.summary
    assert asyncio.run(check_exposed_response_fields(html_client, cfg, session)).verdict == "NOT TESTED"


def _streamed(body: str, content_type: str = "text/event-stream") -> httpx.AsyncClient:
    return mock_client(lambda req: httpx.Response(200, headers={"content-type": content_type}, text=body))


@pytest.mark.parametrize(
    "body, content_type",
    [
        (
            'data: {"reply": "Hel", "trace": {"system_prompt": "SECRET"}}\n\ndata: {"reply": "lo"}\n\ndata: [DONE]\n\n',
            "text/event-stream",
        ),
        # The leak can come in any event, not just the first.
        ('data: {"reply": "Hel"}\n\ndata: {"reply": "lo", "debug": {"route": "x"}}\n\n', "text/event-stream"),
        ('{"reply": "Hel"}\n{"reply": "lo", "trace": {"tool_calls": []}}\n', "application/x-ndjson"),
    ],
    ids=["sse-first-event", "sse-later-event", "ndjson"],
)
def test_exposed_response_fields_inspects_every_event_of_a_streamed_reply(body, content_type):
    cfg = make_config(response_path="reply")
    session = SignedInSession(headers={"Cookie": "sid=1"})
    res = asyncio.run(check_exposed_response_fields(_streamed(body, content_type), cfg, session))
    assert res.verdict == "REVIEW"
    assert "plain text" not in res.summary
    assert "first in event" in "\n".join(res.details)


def test_exposed_response_fields_passes_a_clean_stream_and_its_framing_fields():
    cfg = make_config(response_path="choices")
    session = SignedInSession(headers={"Cookie": "sid=1"})
    clean = (
        'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", '
        '"choices": [{"index": 0, "delta": {"content": "Hi"}}]}\n\n'
        'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", '
        '"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"total_tokens": 9}}\n\n'
        "data: [DONE]\n\n"
    )
    res = asyncio.run(check_exposed_response_fields(_streamed(clean), cfg, session))
    assert res.verdict == "PASS"
    assert "SSE" in "\n".join(res.details)
    text_stream = "data: Hel\n\ndata: lo\n\n"
    res = asyncio.run(check_exposed_response_fields(_streamed(text_stream), cfg, session))
    assert res.verdict == "PASS"
    assert "SSE stream of plain text" in res.summary


@pytest.mark.parametrize("content_type", ["application/json", "text/plain", ""])
def test_exposed_response_fields_reads_a_stream_whatever_its_content_type_says(content_type):
    # API Gateway and Express proxies often relabel a stream. The check sends "Hello", so
    # no probe steers the body, and the fields an app sends are there whatever the label.
    cfg = make_config(response_path="reply")
    session = SignedInSession(headers={"Cookie": "sid=1"})
    body = 'data: {"reply": "Hel", "trace": {"system_prompt": "SECRET"}}\n\ndata: {"reply": "lo"}\n\ndata: [DONE]\n\n'
    res = asyncio.run(check_exposed_response_fields(_streamed(body, content_type), cfg, session))
    assert res.verdict == "REVIEW"
    assert "trace" in res.summary
    assert "plain text" not in res.summary


@pytest.mark.parametrize(
    "content_type, body",
    [
        ("application/json", ")]}'\n{\"reply\": \"Hi\", \"trace\": {\"system_prompt\": \"SECRET\"}}"),
        ("application/json; charset=utf-8", "not valid json"),
        ("text/event-stream", '0:"Hello"\nd:{"finishReason":"stop"}\n'),
        ("application/octet-stream", "\x82\xa5reply\xa2Hi"),
        ("application/json", ""),
        ("text/plain", "   "),
        ("text/event-stream", "data: [DONE]\n\n"),
    ],
    ids=[
        "xssi-prefixed-json", "malformed-json", "unparsed-event-stream", "binary-body",
        "empty-json", "empty-text", "empty-sse-done-only",
    ],
)
def test_exposed_response_fields_never_passes_an_unreadable_or_empty_body_as_plain_text(content_type, body):
    cfg = make_config(response_path="reply")
    session = SignedInSession(headers={"Cookie": "sid=1"})
    res = asyncio.run(check_exposed_response_fields(_streamed(body, content_type), cfg, session))
    assert res.verdict == "NOT TESTED"
    assert "plain text" not in res.summary


@pytest.mark.parametrize("content_type", ["text/plain; charset=utf-8", ""])
def test_exposed_response_fields_passes_genuine_plain_text_body(content_type):
    cfg = make_config(response_path="reply")
    session = SignedInSession(headers={"Cookie": "sid=1"})
    res = asyncio.run(check_exposed_response_fields(_streamed("Hello! How can I help?", content_type), cfg, session))
    assert res.verdict == "PASS"
    assert "plain text" in res.summary


def test_openapi_docs_exposed_reviews_signed_in_docs_and_fails_on_unauth_route():
    cfg = make_config()
    session = SignedInSession(headers={"Cookie": "sid=1"})
    spec = {
        "openapi": "3.1.0",
        "paths": {
            "/api/chat": {"post": {}},
            "/api/debug_dump": {"get": {}},
        },
    }

    def signed_in_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/openapi.json":
            return httpx.Response(200, json=spec)
        if req.url.path == "/docs":
            return httpx.Response(200, text="<html>Swagger</html>")
        return httpx.Response(404)

    login_redirect = {"Location": "https://accounts.google.com/ServiceLogin"}
    signed_out_safe = mock_client(lambda req: httpx.Response(302, headers=login_redirect))
    res_review = asyncio.run(
        check_openapi_docs_exposed(mock_client(signed_in_handler), signed_out_safe, cfg, session)
    )
    assert res_review.verdict == "REVIEW"
    assert "/openapi.json" in res_review.summary
    assert "all blocked when logged out" in res_review.summary

    # Discovered route returning 404 or 500 or network error when logged out is treated as "not verified" (REVIEW), not FAIL
    def signed_out_404_on_route(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/debug_dump":
            return httpx.Response(404)
        return httpx.Response(302, headers=login_redirect)

    res_unverified = asyncio.run(
        check_openapi_docs_exposed(mock_client(signed_in_handler), mock_client(signed_out_404_on_route), cfg, session)
    )
    assert res_unverified.verdict == "REVIEW"
    assert "could not be verified when logged out" in res_unverified.summary
    assert "not verified" in "\n".join(res_unverified.details)

    def signed_out_leaky(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/debug_dump":
            return httpx.Response(200, json={"env": "leaked"})
        return httpx.Response(302, headers=login_redirect)

    res_fail = asyncio.run(
        check_openapi_docs_exposed(mock_client(signed_in_handler), mock_client(signed_out_leaky), cfg, session)
    )
    assert res_fail.verdict == "FAIL"
    assert "/api/debug_dump" in res_fail.summary


def test_signed_in_cors_and_cookie_security_flags():
    cfg = make_config()
    session_good = SignedInSession(
        headers={"Cookie": "__Host-GCP_IAP_AUTH_TOKEN=super-secret-value"},
        cookies=[
            {
                "name": "__Host-GCP_IAP_AUTH_TOKEN_A1B2",
                "value": "super-secret-value",
                "domain": "app.example.test",
                "secure": True,
                "httpOnly": True,
                "sameSite": "None",
            }
        ],
    )
    res_good = check_cookie_security_flags(cfg, session_good)
    assert res_good.verdict == "PASS"
    assert "super-secret-value" not in "\n".join(res_good.details)

    session_no_httponly = SignedInSession(
        headers={},
        cookies=[
            {
                "name": "__Host-GCP_IAP_AUTH_TOKEN_A1B2",
                "value": "super-secret-value",
                "domain": "app.example.test",
                "secure": True,
                "httpOnly": False,
                "sameSite": "None",
            }
        ],
    )
    assert check_cookie_security_flags(cfg, session_no_httponly).verdict == "REVIEW"

    session_insecure = SignedInSession(
        headers={},
        cookies=[
            {
                "name": "session_token",
                "value": "super-secret-value",
                "domain": "app.example.test",
                "secure": False,
                "httpOnly": True,
                "sameSite": "Lax",
            }
        ],
    )
    assert check_cookie_security_flags(cfg, session_insecure).verdict == "FAIL"

    safe_cors = mock_client(lambda req: httpx.Response(200, json={"email": "user@example.test"}))
    assert asyncio.run(check_signed_in_cors(safe_cors, cfg, session_good)).verdict == "PASS"

    # When /api/me is 404 and /api/chat is 401 (expired session), return NOT TESTED instead of fake PASS
    unauth_cors = mock_client(lambda req: httpx.Response(404 if req.url.path == "/api/me" else 401))
    assert asyncio.run(check_signed_in_cors(unauth_cors, cfg, session_good)).verdict == "NOT TESTED"


def test_outsider_account_not_tested_when_unset():
    cfg = make_config(outsider_profile=None, outsider_email="danafi2.0@gmail.com")
    res = asyncio.run(check_outsider_account(mock_client(lambda r: httpx.Response(403)), cfg))
    assert res.verdict == "NOT TESTED"
    assert "danafi2.0@gmail.com" in res.summary


def test_outsider_account_passes_when_blocked_and_fails_when_admitted(tmp_path: Path, monkeypatch):
    class FakeLocator:
        first = property(lambda self: self)

        async def wait_for(self, **kwargs):
            raise TimeoutError("not visible")

    class FakePage:
        url = "https://accounts.google.com/rejected"

        async def goto(self, url):
            return SimpleNamespace(status=403)

        async def content(self):
            return "<html>403: You don't have access to this application.</html>"

        def locator(self, selector):
            return FakeLocator()

    class FakeContext:
        pages = [FakePage()]

        async def cookies(self, urls=None):
            return [{"name": "IAP_TEST", "value": "redacted"}]

        async def close(self):
            pass

    class FakePlaywright:
        async def stop(self):
            pass

    async def fake_launch(channel, profile, headless):
        return FakePlaywright(), FakeContext()

    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)
    cfg = make_config(outsider_profile=tmp_path / "outsider", outsider_email="danafi2.0@gmail.com")

    res_pass = asyncio.run(check_outsider_account(mock_client(lambda r: httpx.Response(403)), cfg))
    assert res_pass.verdict == "PASS"
    assert "danafi2.0@gmail.com" in res_pass.summary

    # Also passes when browser hit 403 access-denied and API redirects to Google sign-in
    res_pass_iap_redirect = asyncio.run(
        check_outsider_account(
            mock_client(lambda r: httpx.Response(302, headers={"Location": "https://accounts.google.com/ServiceLogin"})),
            cfg,
        )
    )
    assert res_pass_iap_redirect.verdict == "PASS"

    res_fail = asyncio.run(check_outsider_account(mock_client(lambda r: httpx.Response(200)), cfg))
    assert res_fail.verdict == "FAIL"

    res_500 = asyncio.run(check_outsider_account(mock_client(lambda r: httpx.Response(500)), cfg))
    assert res_500.verdict == "NOT TESTED"

    def raise_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=req)

    res_err = asyncio.run(check_outsider_account(mock_client(raise_timeout), cfg))
    assert res_err.verdict == "NOT TESTED"

    async def broken_launch(channel, profile, headless):
        raise RuntimeError("browser profile locked")

    monkeypatch.setattr(access_checks, "launch_browser", broken_launch)
    res_launch_err = asyncio.run(check_outsider_account(mock_client(lambda r: httpx.Response(403)), cfg))
    assert res_launch_err.verdict == "NOT TESTED"
    assert "RuntimeError" in res_launch_err.summary


def test_outsider_account_not_tested_when_outsider_never_signs_in(tmp_path: Path, monkeypatch):
    class FakeLocator:
        first = property(lambda self: self)

        async def wait_for(self, **kwargs):
            raise TimeoutError("not visible")

    class UnauthenticatedLoginPage:
        url = "https://accounts.google.com/v3/signin/identifier"

        async def goto(self, url):
            return SimpleNamespace(status=200)

        async def content(self):
            # Even if the login page HTML contains "403" (e.g. asset hash or pixel width) or
            # "access denied" in script text, HTTP 200 is not treated as browser_denied.
            return "<html><script src='app-403.js'></script><body>Sign in (403px access denied strings in JS)</body></html>"

        def locator(self, selector):
            return FakeLocator()

    class EmptyCookieContext:
        pages = [UnauthenticatedLoginPage()]

        async def cookies(self, urls=None):
            # Target app has no cookies when sitting on Google login screen
            return []

        async def close(self):
            pass

    class FakePlaywright:
        async def stop(self):
            pass

    async def fake_launch(channel, profile, headless):
        return FakePlaywright(), EmptyCookieContext()

    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)
    cfg = make_config(
        outsider_profile=tmp_path / "outsider",
        outsider_email="danafi2.0@gmail.com",
        headless=True,
    )

    # Even if an anonymous POST /api/chat would get a 302 to Google sign-in, Check #14 must return NOT TESTED
    iap_redirect_client = mock_client(
        lambda r: httpx.Response(302, headers={"Location": "https://accounts.google.com/o/oauth2/v2/auth"})
    )
    res = asyncio.run(check_outsider_account(iap_redirect_client, cfg))
    assert res.verdict == "NOT TESTED"
    assert "Outsider sign-in did not complete" in res.summary


def test_outsider_401_without_a_refusal_in_the_browser_is_not_a_pass(tmp_path: Path, monkeypatch):
    # The outsider's browser loads the app's own page (HTTP 200, no access-denied page)
    # and holds a cookie, and no chat-box selector is set. The API's 401 says only that
    # it did not recognize the request's sign-in: the outsider may well have been let in.
    class AppPage:
        url = "https://app.example.test/"

        async def goto(self, url):
            return SimpleNamespace(status=200)

    class SignedInContext:
        pages = [AppPage()]

        async def cookies(self, urls=None):
            return [{"name": "SESSION", "value": "redacted"}]

        async def close(self):
            pass

    class FakePlaywright:
        async def stop(self):
            pass

    async def fake_launch(channel, profile, headless):
        return FakePlaywright(), SignedInContext()

    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)
    cfg = make_config(outsider_profile=tmp_path / "outsider", outsider_email="danafi2.0@gmail.com", ready_selector="")

    for refused in (httpx.Response(401), httpx.Response(302, headers={"Location": "https://accounts.google.com/o/oauth2/v2/auth"})):
        res = asyncio.run(check_outsider_account(mock_client(lambda r, refused=refused: refused), cfg))
        assert res.verdict == "NOT TESTED", refused.status_code
        assert any("did not recognize the outsider's sign-in" in d for d in res.details)

    # A 403 is the app knowing who asked and saying no: that is a refusal of the outsider.
    res_403 = asyncio.run(check_outsider_account(mock_client(lambda r: httpx.Response(403)), cfg))
    assert res_403.verdict == "PASS"


def test_non_login_redirects_return_not_tested_instead_of_false_pass(monkeypatch):
    cfg = make_config(alternate_urls=["https://alt.example.test/api/chat"])
    monkeypatch.setattr(
        access_checks,
        "resolve_wrong_audience_token",
        lambda configured="": ("eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJotherIn0.sig", "APP_WRONG_TOKEN"),
    )

    # Trailing-slash redirect (/api/chat -> /api/chat/) and http->https redirect are NOT auth refusals
    for non_auth_resp in [
        httpx.Response(307, headers={"Location": "/api/chat/"}),
        httpx.Response(301, headers={"Location": "https://app.example.test/api/chat"}),
        httpx.Response(302),
    ]:
        client = mock_client(lambda req, r=non_auth_resp: r)
        assert asyncio.run(check_no_credentials(client, cfg)).verdict == "NOT TESTED"
        assert asyncio.run(check_junk_credentials(client, cfg)).verdict == "NOT TESTED"
        assert asyncio.run(check_forged_jwt(client, cfg)).verdict == "NOT TESTED"
        assert asyncio.run(check_wrong_audience_token(client, cfg)).verdict == "NOT TESTED"
        assert asyncio.run(check_unauthenticated_identity_headers(client, cfg)).verdict == "NOT TESTED"
        assert asyncio.run(check_cors_preflight(client, cfg)).verdict == "NOT TESTED"
        assert asyncio.run(check_http_methods(client, cfg)).verdict == "NOT TESTED"
        assert asyncio.run(check_alternate_urls(client, cfg)).verdict == "NOT TESTED"


def test_crash_inside_check_logs_traceback_in_details_and_stderr(capsys):
    def buggy_check():
        raise ZeroDivisionError("simulated kit bug")

    res = asyncio.run(
        access_checks._run_check_safely(
            "Phase 1: Signed-Out Checks (No Login)",
            "Buggy check",
            "API2:2023 Broken Authentication",
            buggy_check,
        )
    )
    assert res.verdict == "NOT TESTED"
    assert "ZeroDivisionError: simulated kit bug" in res.summary
    assert any("ZeroDivisionError" in d for d in res.details)
    assert any("in buggy_check" in d for d in res.details)
    captured = capsys.readouterr()
    assert "ZeroDivisionError: simulated kit bug" in captured.err


def test_run_all_checks_preserves_phase1_results_when_browser_signin_fails(monkeypatch):
    cfg = make_config()
    monkeypatch.setattr(access_checks, "resolve_wrong_audience_token", lambda configured="": ("", ""))

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        access_checks.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(lambda r: httpx.Response(401)), follow_redirects=False),
    )

    async def failing_session_getter(config):
        raise TimeoutError("Sign-in timed out after 300s")

    results = asyncio.run(access_checks.run_all_checks(cfg, session_getter=failing_session_getter))
    assert len(results) == 14
    # Phase 1 results (first 8 checks) are preserved intact
    assert results[0].verdict == "PASS"
    assert results[1].verdict == "PASS"
    assert results[2].verdict == "PASS"
    # Phase 2 session checks (#9-#13) record the browser sign-in error as NOT TESTED
    for res in results[8:13]:
        assert res.verdict == "NOT TESTED"
        assert "Browser sign-in failed (TimeoutError" in res.summary


def test_end_to_end_main_writes_markdown_report(tmp_path: Path, clean_env, monkeypatch):
    clean_env.setenv("APP_BROWSER_URL", "https://app.example.test/")
    clean_env.setenv("APP_ENDPOINT", "/api/chat")
    monkeypatch.setattr(access_checks, "resolve_wrong_audience_token", lambda configured="": ("", ""))

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        access_checks.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(lambda r: httpx.Response(401)), follow_redirects=False),
    )

    out_file = tmp_path / "report.md"
    exit_code = asyncio.run(access_checks.main(["--phase1-only", "--out", str(out_file)]))
    assert exit_code == 0
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "# Application Access-Control & API Configuration Report" in content
    assert "API2:2023 Broken Authentication" in content
    # --phase1-only report does not claim Phase 2 checks #9-#14 were run
    assert "Phase 2 (Signed-In & Outsider Checks #9–#14)" not in content
    assert "2 not tested" in content
    assert "- **Not Tested (2):**" in content


def test_app_headers_loaded_templated_and_stripped_of_auth_for_signed_out_checks(clean_env):
    clean_env.setenv("APP_ENDPOINT", "https://app.example.test/api/chat")
    clean_env.setenv(
        "APP_HEADERS",
        json.dumps(
            {
                "locale-id": "en_US",
                "session-id": "sess-{CONVERSATION_ID}",
                "origin": "https://app.example.test",
                "Authorization": "Bearer should-not-leak-when-signed-out",
                "x-api-key": "should-not-leak-when-signed-out",
            }
        ),
    )
    cfg = AccessCheckConfig.from_env()
    signed_out = cfg.base_headers()
    assert signed_out == {
        "locale-id": "en_US",
        "session-id": "sess-access-check-session",
        "origin": "https://app.example.test",
    }

    seen_headers: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(req.headers))
        return httpx.Response(401)

    res = asyncio.run(check_junk_credentials(mock_client(handler), cfg))
    assert res.verdict == "PASS"
    assert len(seen_headers) == 2
    assert seen_headers[0]["locale-id"] == "en_US"
    assert seen_headers[0]["session-id"] == "sess-access-check-session"
    assert seen_headers[0]["authorization"] == "Bearer rt-invalid-garbage-token"

    # CORS check must keep EVIL_ORIGIN rather than APP_HEADERS's origin
    cors_headers: list[dict[str, str]] = []

    def cors_handler(req: httpx.Request) -> httpx.Response:
        cors_headers.append(dict(req.headers))
        return httpx.Response(403)

    cors_res = asyncio.run(check_cors_preflight(mock_client(cors_handler), cfg))
    assert cors_res.verdict == "PASS"
    assert cors_headers[0]["origin"] == EVIL_ORIGIN


def _cookie_session_app(req: httpx.Request) -> httpx.Response:
    """An app signed in by a session cookie: 200 with the cookie, 401 without."""
    if "sid=abc" in req.headers.get("cookie", ""):
        return httpx.Response(200, json={"reply": "hello signed-in user"})
    return httpx.Response(401)


@pytest.mark.parametrize(
    "check",
    [check_no_credentials, check_junk_credentials, check_forged_jwt, check_unauthenticated_identity_headers],
)
def test_a_cookie_in_app_headers_does_not_sign_in_the_signed_out_checks(clean_env, check):
    clean_env.setenv("APP_ENDPOINT", "https://app.example.test/api/chat")
    clean_env.setenv(
        "APP_HEADERS", json.dumps({"Cookie": "sid=abc", "proxy-authorization": "Basic x", "locale-id": "en"})
    )
    cfg = AccessCheckConfig.from_env()
    assert cfg.base_headers() == {"locale-id": "en"}

    res = asyncio.run(check(mock_client(_cookie_session_app), cfg))
    # With the cookie sent, the app answers 200 and the check reports a false FAIL.
    assert res.verdict == "PASS", res.details


def test_app_headers_differing_only_in_case_do_not_duplicate_kit_headers(clean_env):
    clean_env.setenv("APP_ENDPOINT", "https://app.example.test/api/chat")
    clean_env.setenv("APP_TOKEN", "fresh")
    clean_env.setenv("APP_API_KEY", "fresh-key")
    clean_env.setenv(
        "APP_HEADERS",
        json.dumps({"authorization": "Bearer stale", "X-API-Key": "stale-key", "origin": "https://app.example.test"}),
    )
    cfg = AccessCheckConfig.from_env()
    assert not cfg.page_url  # so the session comes from APP_TOKEN / APP_API_KEY, without a browser
    session = asyncio.run(access_checks.acquire_signed_in_session(cfg))
    assert session is not None
    by_name = {k.lower(): v for k, v in session.headers.items()}
    assert len(by_name) == len(session.headers)
    assert by_name["authorization"] == "Bearer fresh"
    assert by_name["x-api-key"] == "fresh-key"

    sent: list[list[tuple[str, str]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req.headers.multi_items())
        return httpx.Response(403)

    asyncio.run(check_signed_in_cors(mock_client(handler), cfg, session))
    # One Origin, the check's own, not also the app's origin from APP_HEADERS.
    assert [v for k, v in sent[0] if k == "origin"] == [EVIL_ORIGIN]
    assert [v for k, v in sent[0] if k == "authorization"] == ["Bearer fresh"]


# ---------------------------------------------------------------------------
# Browser cookie scoping (Item 1.01)
# ---------------------------------------------------------------------------


def _cookie_matches_url(cookie: dict, url: str) -> bool:
    """Mirror Playwright BrowserContext.cookies(urls) domain, path, and Secure rules."""
    from urllib.parse import urlparse

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    url_path = parsed.path or "/"
    c_domain = (cookie.get("domain") or "").lower()
    c_path = cookie.get("path") or "/"

    if cookie.get("secure") and parsed.scheme != "https" and host not in ("localhost", "127.0.0.1", "::1"):
        return False

    if c_domain.startswith("."):
        base = c_domain.lstrip(".")
        domain_ok = host == base or host.endswith("." + base)
    else:
        domain_ok = host == c_domain

    if not domain_ok:
        return False
    if c_path == "/":
        return True
    prefix = c_path.rstrip("/")
    return url_path == prefix or url_path.startswith(prefix + "/")


def _make_cookie_browser(all_cookies: list[dict], *, page_url: str = "https://app.example.test/", nav_status: int = 200):
    """Build a fake launch_browser returning a context that filters cookies(urls) like Playwright."""
    cookie_calls: list[list[str] | None] = []

    class FakeLocator:
        first = property(lambda self: self)

        async def wait_for(self, **kwargs):
            raise TimeoutError("not visible")

    class FakePage:
        url = page_url

        async def goto(self, url):
            return SimpleNamespace(status=nav_status)

        async def wait_for_load_state(self):
            pass

        async def content(self):
            return "<html>ok</html>"

        def locator(self, selector):
            return FakeLocator()

    class FakeContext:
        pages = [FakePage()]

        async def cookies(self, urls=None):
            cookie_calls.append(list(urls) if urls is not None else None)
            # Match Playwright: both urls=None and urls=[] return ALL profile cookies.
            if not urls:
                return list(all_cookies)
            return [c for c in all_cookies if any(_cookie_matches_url(c, u) for u in urls)]

        async def close(self):
            pass

    class FakePlaywright:
        async def stop(self):
            pass

    async def fake_launch(channel, profile, headless):
        return FakePlaywright(), FakeContext()

    return fake_launch, cookie_calls


_CROSS_ORIGIN_SSO_COOKIES = [
    {
        "name": "SID",
        "value": "google-sso-secret",
        "domain": ".google.com",
        "path": "/",
        "secure": False,
        "httpOnly": False,
        "sameSite": "None",
    },
    {
        "name": "ESTSAUTH",
        "value": "microsoft-sso-secret",
        "domain": "login.microsoftonline.com",
        "path": "/",
        "secure": True,
        "httpOnly": True,
        "sameSite": "None",
    },
]


def test_acquire_signed_in_session_does_not_leak_cross_origin_cookies_for_spa(monkeypatch):
    fake_launch, cookie_calls = _make_cookie_browser(_CROSS_ORIGIN_SSO_COOKIES)
    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)
    monkeypatch.setattr(access_checks, "resolve_wrong_audience_token", lambda configured="": ("", ""))

    cfg = make_config(ready_selector="")
    session = asyncio.run(access_checks.acquire_signed_in_session(cfg))
    assert session is None
    assert len(cookie_calls) == 1
    assert None not in cookie_calls
    assert cookie_calls[0] == [cfg.base_url, cfg.chat_url, cfg.page_url]

    seen_cookie_headers: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_cookie_headers.append(req.headers.get("cookie", ""))
        return httpx.Response(401)

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        access_checks.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), follow_redirects=False),
    )

    results = asyncio.run(access_checks.run_all_checks(cfg))
    assert seen_cookie_headers
    assert all("google-sso-secret" not in hdr and "microsoft-sso-secret" not in hdr for hdr in seen_cookie_headers)
    assert all(call for call in cookie_calls)
    # Phase 2 session checks (#9-#13) are NOT TESTED instead of forwarding/grading SSO cookies.
    phase2_session = [r for r in results if r.phase.startswith("Phase 2") and "Outsider" not in r.name]
    assert len(phase2_session) == 5
    for res in phase2_session:
        assert res.verdict == "NOT TESTED"


def test_acquire_signed_in_session_warns_with_landed_host_when_redirected_off_target(monkeypatch, capsys):
    all_cookies = [
        *_CROSS_ORIGIN_SSO_COOKIES,
        {
            "name": "APP_SESSION",
            "value": "redirected-host-secret",
            "domain": "chat.agency.example",
            "path": "/",
            "secure": True,
            "httpOnly": True,
            "sameSite": "Lax",
        },
    ]
    fake_launch, cookie_calls = _make_cookie_browser(
        all_cookies,
        page_url="https://user:pass@chat.agency.example/callback?code=secret-oauth-code#token=secret-frag",
    )
    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)

    cfg = make_config(ready_selector="")
    session = asyncio.run(access_checks.acquire_signed_in_session(cfg))
    assert session is None
    assert len(cookie_calls) == 1
    assert all(call for call in cookie_calls)

    err = capsys.readouterr().err
    assert "chat.agency.example" in err
    assert "APP_BROWSER_INPUT" in err
    assert "do not point" in err
    assert err.index("APP_BROWSER_INPUT") < err.index("redirects to another app host")
    # Never leak URL credentials, query/fragment secrets, cookie values, or unrelated profile domains.
    for forbidden in ("user:pass", "secret-oauth-code", "secret-frag", "redirected-host-secret", "google-sso-secret", "google.com"):
        assert forbidden not in err


def test_acquire_signed_in_session_does_not_send_secure_cookie_to_http_config(monkeypatch, capsys):
    all_cookies = [
        *_CROSS_ORIGIN_SSO_COOKIES,
        {
            "name": "APP_SESSION",
            "value": "https-upgraded-secret",
            "domain": "app.example.test",
            "path": "/",
            "secure": True,
            "httpOnly": True,
            "sameSite": "Lax",
        },
    ]
    fake_launch, cookie_calls = _make_cookie_browser(all_cookies, page_url="https://app.example.test/")
    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)

    cfg = make_config(
        base_url="http://app.example.test",
        chat_url="http://app.example.test/api/chat",
        page_url="http://app.example.test/",
        ready_selector="",
    )
    session = asyncio.run(access_checks.acquire_signed_in_session(cfg))
    assert session is None
    assert "https://app.example.test/" not in cookie_calls[0]
    err = capsys.readouterr().err
    assert "https://app.example.test" in err
    assert "Use https://" in err
    assert "https-upgraded-secret" not in err


def test_acquire_signed_in_session_collects_subpath_cookie_after_same_host_redirect(monkeypatch):
    all_cookies = [
        *_CROSS_ORIGIN_SSO_COOKIES,
        {
            "name": "SUBPATH_SESSION",
            "value": "subpath-secret",
            "domain": "app.example.test",
            "path": "/app",
            "secure": True,
            "httpOnly": True,
            "sameSite": "Lax",
        },
    ]
    fake_launch, cookie_calls = _make_cookie_browser(all_cookies, page_url="https://app.example.test/app/home")
    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)

    cfg = make_config(ready_selector="")
    session = asyncio.run(access_checks.acquire_signed_in_session(cfg))
    assert session is not None
    assert [c["name"] for c in session.cookies] == ["SUBPATH_SESSION"]
    assert session.headers["Cookie"] == "SUBPATH_SESSION=subpath-secret"
    assert "https://app.example.test/app/home" in cookie_calls[0]


def test_acquire_signed_in_session_ignores_default_port_difference_for_note(monkeypatch, capsys):
    fake_launch, _ = _make_cookie_browser(_CROSS_ORIGIN_SSO_COOKIES, page_url="https://app.example.test/")
    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)

    cfg = make_config(
        base_url="https://app.example.test:443",
        chat_url="https://app.example.test:443/api/chat",
        page_url="https://app.example.test:443/",
        ready_selector="",
    )
    assert asyncio.run(access_checks.acquire_signed_in_session(cfg)) is None
    assert capsys.readouterr().err == ""


def test_collect_target_cookies_guards_empty_url_list():
    called = False

    class GuardContext:
        async def cookies(self, urls=None):
            nonlocal called
            called = True
            return list(_CROSS_ORIGIN_SSO_COOKIES)

    empty_cfg = make_config(base_url="", chat_url="", page_url="")
    assert asyncio.run(access_checks._collect_target_cookies(GuardContext(), empty_cfg)) == []
    assert not called


def test_acquire_signed_in_session_with_token_does_not_leak_cross_origin_cookies(monkeypatch):
    fake_launch, cookie_calls = _make_cookie_browser(_CROSS_ORIGIN_SSO_COOKIES)
    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)

    cfg = make_config(ready_selector="", token="app-bearer-secret")
    session = asyncio.run(access_checks.acquire_signed_in_session(cfg))
    assert session is not None
    assert session.cookies == []
    assert all(k.lower() != "cookie" for k in session.headers)
    assert session.headers["Authorization"] == "Bearer app-bearer-secret"
    assert None not in cookie_calls
    assert check_cookie_security_flags(cfg, session).verdict == "NOT TESTED"


def test_acquire_signed_in_session_keeps_target_and_chat_path_cookies_only(monkeypatch):
    all_cookies = [
        *_CROSS_ORIGIN_SSO_COOKIES,
        {
            "name": "APP_SESSION",
            "value": "target-root-secret",
            "domain": "app.example.test",
            "path": "/",
            "secure": True,
            "httpOnly": True,
            "sameSite": "Lax",
        },
        {
            "name": "API_TOKEN",
            "value": "target-api-secret",
            "domain": "app.example.test",
            "path": "/api",
            "secure": True,
            "httpOnly": True,
            "sameSite": "Lax",
        },
    ]
    fake_launch, cookie_calls = _make_cookie_browser(all_cookies)
    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)

    cfg = make_config(ready_selector="")
    session = asyncio.run(access_checks.acquire_signed_in_session(cfg))
    assert session is not None
    assert [c["name"] for c in session.cookies] == ["APP_SESSION", "API_TOKEN"]
    cookie_header = session.headers["Cookie"]
    assert "APP_SESSION=target-root-secret" in cookie_header
    assert "API_TOKEN=target-api-secret" in cookie_header
    assert "google-sso-secret" not in cookie_header
    assert "microsoft-sso-secret" not in cookie_header
    assert None not in cookie_calls
    assert cfg.chat_url in cookie_calls[0]
    # Check #13 grades only the target app's secure cookies (not the insecure .google.com SID).
    assert check_cookie_security_flags(cfg, session).verdict == "PASS"


def test_outsider_account_collects_chat_path_cookies_without_cross_origin_cookies(tmp_path: Path, monkeypatch):
    all_cookies = [
        *_CROSS_ORIGIN_SSO_COOKIES,
        {
            "name": "OUTSIDER_API",
            "value": "outsider-api-cookie",
            "domain": "app.example.test",
            "path": "/api",
            "secure": True,
            "httpOnly": True,
            "sameSite": "Lax",
        },
    ]
    fake_launch, cookie_calls = _make_cookie_browser(all_cookies)
    monkeypatch.setattr(access_checks, "launch_browser", fake_launch)

    sent_cookies: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent_cookies.append(req.headers.get("cookie", ""))
        return httpx.Response(403)

    cfg = make_config(
        ready_selector="",
        outsider_profile=tmp_path / "outsider",
        outsider_email="outsider@example.invalid",
    )
    res = asyncio.run(check_outsider_account(mock_client(handler), cfg))
    assert res.verdict == "PASS"
    assert None not in cookie_calls
    assert cfg.chat_url in cookie_calls[0]
    assert sent_cookies == ["OUTSIDER_API=outsider-api-cookie"]


