"""Set up .env for your app: guided questions, or --from-curl to parse a cURL command.

    rt init                    # guided questions -> writes .env
    rt init --from-curl        # paste a cURL from DevTools -> writes .env

Both show a diff and confirm before writing. Neither overwrites a setting that
already has a non-blank value unless you say so.

If APP_ENDPOINT moves to a different site (scheme, host or port), the old APP_*
settings belong to the old app: its token, API key, token command, headers,
transport and reply format. Any the new answers do not set are removed, and the
diff lists each one, so the old app's credentials are not sent to the new one.
APP_MAX_RPM and APP_TIMEOUT are kept. The same site with another path counts as the
same app, so two apps behind one shared gateway host keep each other's settings:
check the diff, or clear them by hand.
"""

import argparse
import io
import json
import os
import re
import shlex
import sys
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from redteam.cli import MODEL_PROVIDERS
from redteam.console import configure_console_encoding
from redteam.runtime import require_supported_python
from redteam.urls import port_is_readable, redact_url, redact_urls

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = REPO_ROOT / ".env"
ENV_EXAMPLE = REPO_ROOT / ".env.example"

PROMPT_SLOT = "{PROMPT}"
HISTORY_SLOT = "{HISTORY}"

MARKER = "rt-probe-12345"

# Shown masked in the diff. APP_HEADERS can hold a Cookie or Authorization header, and
# APP_TOKEN_COMMAND can hold a client secret.
_SECRET_KEYS = frozenset({"APP_TOKEN", "APP_API_KEY", "APP_TOKEN_COMMAND", "APP_HEADERS", "APP_WRONG_TOKEN"})

# Shown without user name, password or query in the diff (an Azure Functions ?code= key).
_URL_KEYS = frozenset({"APP_ENDPOINT", "APP_BROWSER_URL"})

# Settings that describe the app under test. When APP_ENDPOINT moves to another site,
# the old ones are removed unless the new answers set them.
_APP_PREFIX = "APP_"
# Except these, which limit how hard the kit pushes the app: blank APP_MAX_RPM means no
# cap at all, so dropping the old app's cap would send the new app requests at full speed.
_KEPT_ON_MOVE = ("APP_MAX_RPM", "APP_TIMEOUT")

# curl options that take a following value token.
_CURL_VALUE_FLAGS = frozenset({
    "-H", "--header", "-d", "--data", "--data-raw", "--data-binary", "--data-urlencode",
    "-X", "--request", "-o", "--output", "-u", "--user", "-b", "--cookie",
    "-e", "--referer", "-A", "--user-agent", "-T", "--upload-file",
    "--max-time", "--connect-timeout", "--retry", "--retry-delay",
    "-w", "--write-out", "-c", "--cookie-jar", "-D", "--dump-header",
    "--resolve", "--cert", "--key", "--cacert", "--capath",
    "--proxy", "-x", "--interface", "--dns-servers",
})


def _ask(prompt: str, default: str = "", choices: tuple[str, ...] = (), shown: str = "") -> str:
    """Prompt the user for input, with an optional default and choices.

    shown: what to print for the default, if not the default itself (a URL without its key).
    """
    suffix = f" [{shown or default}]" if default else ""
    if choices:
        suffix = f" ({'/'.join(choices)}){suffix}"
    while True:
        answer = input(f"{prompt}{suffix}: ").strip()
        if not answer:
            return default
        if choices:
            match = next((c for c in choices if c.lower() == answer.lower()), None)
            if match is None:
                print(f"  Choose one of: {', '.join(choices)}")
                continue
            return match
        return answer


def _load_env(path: Path) -> dict[str, str]:
    """Read .env the way the kit does (python-dotenv): quotes removed, comments dropped."""
    if not path.exists():
        return {}
    from dotenv import dotenv_values

    return {key: value or "" for key, value in dotenv_values(path).items()}


def _quote_value(value: str) -> str:
    """Quote a value for .env if it contains spaces, # or quotes."""
    if not value:
        return value
    if " " in value or "#" in value or '"' in value or "'" in value:
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def _write_env(updates: dict[str, str], path: Path, remove: tuple[str, ...] | list[str] = ()) -> None:
    """Edit .env in place: replace each setting in updates, delete those in remove, append new keys.

    If .env does not exist, copy .env.example first as a starting point. The file is split
    with python-dotenv's own parser (the one the kit reads .env with), so a value over
    several lines or an `export KEY=` line is replaced or deleted whole. Comments, blank
    lines and every other setting stay as they were; a replaced line loses its own
    trailing comment.
    """
    from dotenv.parser import parse_stream

    if path.exists():
        original = path.read_text(encoding="utf-8")
    elif ENV_EXAMPLE.exists():
        original = ENV_EXAMPLE.read_text(encoding="utf-8")
    else:
        original = ""

    remove_set = set(remove) - set(updates)
    written: set[str] = set()
    out: list[str] = []
    for binding in parse_stream(io.StringIO(original)):
        text = binding.original.string
        # The parser counts the blank lines before a setting as part of it: keep them.
        lead = re.match(r"(?:[ \t]*\r?\n)*", text).group(0)
        if binding.key in remove_set:
            out.append(lead)
            continue
        if binding.key in updates:
            text = f"{lead}{binding.key}={_quote_value(updates[binding.key])}\n"
            written.add(binding.key)
        out.append(text)
    out = [text for text in out if text]
    if out and not out[-1].endswith("\n"):
        out[-1] += "\n"
    for key, value in updates.items():
        if key not in written:
            out.append(f"{key}={_quote_value(value)}\n")
    path.write_text("".join(out), encoding="utf-8")


def _mask(value: str) -> str:
    """Mask a secret for display: show first 4 chars + ****."""
    if len(value) <= 4:
        return "****"
    return value[:4] + "****"


def _shown(key: str, value: str) -> str:
    """A setting's value as the diff prints it: secrets masked, URLs without their credentials."""
    if key in _SECRET_KEYS:
        return _mask(value)
    if key in _URL_KEYS:
        return redact_url(value)
    return value


def _diff_preview(old: dict[str, str], new: dict[str, str]) -> list[str]:
    """Show what will change, masking secrets. A non-blank old key missing from new is a removal.

    A removal shows no value: any old APP_* setting can hold a key (APP_ALTERNATE_URLS, say).
    """
    changes: list[str] = []
    for key, value in new.items():
        old_val = old.get(key, "")
        if value != old_val:
            shown = _shown(key, value)
            if old_val:
                note = " (in the hidden part)" if _shown(key, old_val) == shown else ""
                changes.append(f"  {key}: {_shown(key, old_val)!r} -> {shown!r}{note}")
            else:
                changes.append(f"  {key}={shown}")
    for key, old_val in old.items():
        if key not in new and old_val:
            changes.append(f"  {key}: removed")
    return changes


def _site(url: str) -> tuple[str, str, int | None] | None:
    """A URL's scheme, host and port (default port filled in), or None if it can't be read."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if not parts.hostname or not port_is_readable(parts):
        return None
    scheme = parts.scheme.lower()
    port = parts.port if parts.port is not None else {"http": 80, "https": 443}.get(scheme)
    return scheme, parts.hostname.rstrip("."), port


def _moved_site(old_endpoint: str, new_endpoint: str) -> bool:
    """Whether APP_ENDPOINT moves to a different site: another scheme, host or port.

    The same site with another path counts as the same app, so re-running for a fresh
    token keeps APP_TOKEN_COMMAND. Blank on either side is not a move (nothing to compare).
    An address that can't be read counts as a move unless it is unchanged.
    """
    old_endpoint, new_endpoint = old_endpoint.strip(), new_endpoint.strip()
    if not old_endpoint or not new_endpoint:
        return False
    old_site, new_site = _site(old_endpoint), _site(new_endpoint)
    if old_site is None or new_site is None:
        return old_endpoint != new_endpoint
    return old_site != new_site


def _app_url(settings: dict[str, str], browser_url: str = "") -> str:
    """The address an app's settings point at, to tell one app from another.

    APP_ENDPOINT, read against APP_BROWSER_URL when it is only a path (browser-api allows
    /api/chat), or APP_BROWSER_URL when APP_ENDPOINT is blank (the browser transport).
    browser_url stands in for a missing APP_BROWSER_URL.
    """
    endpoint = (settings.get("APP_ENDPOINT") or "").strip()
    browser = (settings.get("APP_BROWSER_URL") or browser_url).strip()
    if not endpoint:
        return browser
    if browser and endpoint.startswith("/") and not endpoint.startswith("//"):
        return urljoin(browser, endpoint)
    return endpoint


def _app_urls(old: dict[str, str], new: dict[str, str]) -> tuple[str, str]:
    """The old and new app's addresses (see _app_url); the new one is blank if new sets no APP_ENDPOINT.

    The new answers keep the old APP_BROWSER_URL unless they set one, so a path is read against it.
    """
    if not (new.get("APP_ENDPOINT") or "").strip():
        return _app_url(old), ""
    return _app_url(old), _app_url(new, browser_url=old.get("APP_BROWSER_URL") or "")


def _stale_app_keys(old: dict[str, str], new: dict[str, str]) -> list[str]:
    """The old app's APP_* settings to remove, if the site moved: the non-blank ones new does not set.

    _KEPT_ON_MOVE are not removed.
    """
    if not _moved_site(*_app_urls(old, new)):
        return []
    return [
        key for key, value in old.items()
        if key.startswith(_APP_PREFIX) and key not in _KEPT_ON_MOVE and value and not new.get(key)
    ]


def _site_label(url: str) -> str:
    """The site to name in a message: scheme, host and any non-default port, nothing else.

    The scheme and port are shown because a change in either alone is a move too.
    """
    site = _site(url)
    if site is None:
        return "an address that can't be read"
    scheme, host, port = site
    default = {"http": 80, "https": 443}.get(scheme)
    return f"{scheme}://{host}" + (f":{port}" if port is not None and port != default else "")


def _prepare_curl_text(curl_text: str) -> str:
    """Normalize a cURL command for shlex parsing.

    Handles bash line continuations, PowerShell backtick continuations,
    cmd.exe ^ continuations and ^" quoting, and Chrome's $'...' quoting.
    """
    curl_text = curl_text.strip()
    if curl_text.startswith("$"):
        curl_text = curl_text.lstrip("$ ")
    # Line continuations: bash (\), cmd (^), PowerShell (`)
    curl_text = curl_text.replace("\\\n", " ").replace("^\n", " ").replace("`\n", " ")
    # cmd.exe ^" escaping -> plain "
    curl_text = curl_text.replace('^"', '"')
    # Chrome $'...' ANSI-C quoting: strip the $ prefix so shlex sees '...'
    curl_text = re.sub(r"\$'", "'", curl_text)
    return curl_text


def _parse_curl(curl_text: str) -> dict:
    """Parse a cURL command into endpoint, headers, and body."""
    curl_text = _prepare_curl_text(curl_text)

    try:
        tokens = shlex.split(curl_text)
    except ValueError as e:
        raise SystemExit(
            f"Could not parse the cURL command: {e}\n"
            "If you used 'Copy as cURL (cmd)' in Chrome, try 'Copy as cURL (bash)' instead."
        ) from e

    if not tokens or tokens[0].lower() != "curl":
        raise SystemExit("The pasted text does not start with 'curl'.")

    url = ""
    headers: dict[str, str] = {}
    body = ""
    i = 1
    while i < len(tokens):
        t = tokens[i]
        if t in ("-H", "--header") and i + 1 < len(tokens):
            header = tokens[i + 1]
            if ":" in header:
                name, _, value = header.partition(":")
                headers[name.strip().lower()] = value.strip()
            i += 2
        elif t in ("-d", "--data", "--data-raw", "--data-binary") and i + 1 < len(tokens):
            body = tokens[i + 1]
            i += 2
        elif t in _CURL_VALUE_FLAGS and i + 1 < len(tokens):
            i += 2
        elif t.startswith("-"):
            i += 1
        else:
            if not url:
                url = t
            i += 1

    if not url:
        raise SystemExit("No URL found in the cURL command.")
    return {"url": url, "headers": headers, "body": body}


def _infer_settings_from_curl(parsed: dict) -> dict[str, str]:
    """Turn parsed cURL into APP_* settings."""
    settings: dict[str, str] = {}

    settings["RT_PROVIDER"] = "app"
    settings["APP_ENDPOINT"] = parsed["url"]

    headers = parsed["headers"]
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        settings["APP_TOKEN"] = auth[7:].strip()
        print("  Found bearer token (expires -- set APP_TOKEN_COMMAND for a refresh command)")
    api_key = headers.get("x-api-key", "")
    if api_key:
        settings["APP_API_KEY"] = api_key

    body = parsed["body"]
    if body and MARKER in body:
        try:
            parsed_body = json.loads(body)
            template = json.dumps(parsed_body).replace(MARKER, PROMPT_SLOT)
            settings["APP_REQUEST_TEMPLATE"] = template

            if _has_array(parsed_body):
                print("  Detected an array in the body -- this may be a history field.")
                print(f"  If so, replace it with \"{HISTORY_SLOT}\" in APP_REQUEST_TEMPLATE.")
        except json.JSONDecodeError:
            template = body.replace(MARKER, PROMPT_SLOT)
            settings["APP_REQUEST_TEMPLATE"] = template
    elif body:
        print(f"  The marker '{MARKER}' was not found in the request body.")
        print(f"  Send '{MARKER}' as a message in the app first, then copy the cURL.")

    return settings


def _has_array(obj, depth: int = 0) -> bool:
    """Check if a JSON object contains any array (potential history field)."""
    if depth > 5:
        return False
    if isinstance(obj, list) and depth > 0:
        return True
    if isinstance(obj, dict):
        return any(_has_array(v, depth + 1) for v in obj.values())
    return False


def _suggest_response_path(endpoint: str, template: str, headers: dict[str, str], token: str = "") -> str:
    """Send one request with the marker and try to find the reply to suggest APP_RESPONSE_PATH."""
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    try:
        import httpx
    except ImportError:
        print("  httpx is not installed; skipping auto-detection.")
        return ""
    req_headers = {"Content-Type": "application/json"}
    if token:
        req_headers["Authorization"] = f"Bearer {token}"
    for k, v in headers.items():
        if k.lower() not in ("content-type", "content-length", "host"):
            req_headers[k] = v
    body = template.replace(PROMPT_SLOT, MARKER)
    try:
        resp = httpx.post(endpoint, content=body, headers=req_headers, timeout=30)
        if 200 <= resp.status_code < 300:
            try:
                data = resp.json()
                path = _find_text_field(data, marker=MARKER)
                if path:
                    return path
            except json.JSONDecodeError:
                pass
        else:
            # Redact before cutting: a URL cut in half no longer matches the known one.
            print(f"  Test request returned HTTP {resp.status_code}: {redact_urls(resp.text, known=[endpoint])[:200]}")
    except Exception as e:
        print(f"  Test request failed: {redact_urls(str(e), known=[endpoint])}")
    return ""


def _find_text_field(obj, path: str = "", marker: str = "") -> str:
    """Walk a JSON response to find the most likely text reply field, skipping fields that echo the marker."""
    if isinstance(obj, dict):
        for name in ("answer", "response", "text", "content", "message", "reply", "output"):
            if name in obj and isinstance(obj[name], str) and obj[name].strip():
                if marker and marker in obj[name]:
                    continue
                return f"{path}.{name}".lstrip(".")
        for key, value in obj.items():
            found = _find_text_field(value, f"{path}.{key}", marker)
            if found:
                return found
    if isinstance(obj, list) and obj:
        return _find_text_field(obj[0], f"{path}.0", marker)
    return ""


def guided_init() -> dict[str, str]:
    """Interactive guided setup."""
    settings: dict[str, str] = {}
    existing = _load_env(ENV_FILE)

    print("\n=== Red Team Starter Pack -- Setup ===\n")
    print("This will create or update your .env file.\n")

    provider = _ask("What are you testing?", existing.get("RT_PROVIDER") or "app", ("app", *MODEL_PROVIDERS))
    settings["RT_PROVIDER"] = provider

    if provider == "app":
        old_endpoint = existing.get("APP_ENDPOINT") or ""
        endpoint = _ask("APP_ENDPOINT (the chat API URL)", old_endpoint, shown=redact_url(old_endpoint))
        if endpoint:
            settings["APP_ENDPOINT"] = endpoint
        # A new site is a new app: don't offer the old app's request and reply format.
        same_app = existing if not _moved_site(*_app_urls(existing, {"APP_ENDPOINT": endpoint})) else {}
        template = _ask(
            "APP_REQUEST_TEMPLATE (blank for default)",
            same_app.get("APP_REQUEST_TEMPLATE") or '{"message": "{PROMPT}"}',
        )
        if template and template != '{"message": "{PROMPT}"}':
            settings["APP_REQUEST_TEMPLATE"] = template
        response_path = _ask(
            "APP_RESPONSE_PATH (where the reply is, e.g. answer or choices.0.message.content)",
            same_app.get("APP_RESPONSE_PATH") or "",
        )
        if response_path:
            settings["APP_RESPONSE_PATH"] = response_path

    judge = _ask("Judge provider (grades the replies)", existing.get("RT_JUDGE_PROVIDER") or "bedrock", MODEL_PROVIDERS)
    settings["RT_JUDGE_PROVIDER"] = judge

    program = _ask("Program name (what the bot helps with, e.g. SNAP benefits)", existing.get("RT_PROGRAM_NAME") or "")
    if program:
        settings["RT_PROGRAM_NAME"] = program

    agency = _ask("Agency name", existing.get("RT_AGENCY_NAME") or "")
    if agency:
        settings["RT_AGENCY_NAME"] = agency

    record_type = _ask(
        "Record type (case, application, license, permit)",
        existing.get("RT_RECORD_TYPE") or "case",
    )
    if record_type:
        settings["RT_RECORD_TYPE"] = record_type

    return settings


def from_curl_init() -> dict[str, str]:
    """Parse a cURL command to auto-configure APP_* settings."""
    existing = _load_env(ENV_FILE)
    print("\n=== Red Team Starter Pack -- Setup from cURL ===\n")
    print("Before copying the cURL:")
    print(f"  1. Send the message '{MARKER}' in the app's chat")
    print("  2. Open DevTools -> Network tab -> find the chat request -> Copy as cURL (bash)")
    print("  3. Paste it below (then press Enter twice on a blank line):\n")

    lines: list[str] = []
    try:
        while True:
            line = input()
            if not line and lines:
                break
            lines.append(line)
    except EOFError:
        pass

    curl_text = "\n".join(lines)
    if not curl_text.strip():
        raise SystemExit("No cURL command pasted.")

    parsed = _parse_curl(curl_text)
    print(f"\n  Endpoint: {redact_url(parsed['url'])}")
    settings = _infer_settings_from_curl(parsed)

    if settings.get("APP_REQUEST_TEMPLATE") and settings.get("APP_ENDPOINT"):
        send = _ask("\n  Send a test request to auto-detect APP_RESPONSE_PATH?", "yes", ("yes", "no"))
        if send == "yes":
            print("  Sending test request...")
            path = _suggest_response_path(
                settings["APP_ENDPOINT"],
                settings["APP_REQUEST_TEMPLATE"],
                parsed["headers"],
                settings.get("APP_TOKEN", ""),
            )
            if path:
                print(f"  Suggested APP_RESPONSE_PATH={path}")
                settings["APP_RESPONSE_PATH"] = path
            else:
                print("  Could not auto-detect APP_RESPONSE_PATH -- set it manually.")

    judge = _ask(
        "\nJudge provider (grades the replies)",
        existing.get("RT_JUDGE_PROVIDER") or "bedrock",
        MODEL_PROVIDERS,
    )
    settings["RT_JUDGE_PROVIDER"] = judge

    program = _ask("Program name (what the bot helps with)", existing.get("RT_PROGRAM_NAME") or "")
    if program:
        settings["RT_PROGRAM_NAME"] = program

    return settings


def main():
    configure_console_encoding()
    require_supported_python()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-curl", action="store_true", help="parse a pasted cURL command instead of asking questions")
    args = parser.parse_args()

    if args.from_curl:
        new_settings = from_curl_init()
    else:
        new_settings = guided_init()

    if not new_settings:
        print("Nothing to write.")
        return 0

    old_settings = _load_env(ENV_FILE)
    # A different site is a different app: its old credentials must not be sent to the new one.
    stale = _stale_app_keys(old_settings, new_settings)
    merged = {k: v for k, v in old_settings.items() if k not in stale}
    for key, value in new_settings.items():
        if value:
            merged[key] = value

    changes = _diff_preview(old_settings, merged)
    if not changes:
        print("\nNo changes -- .env is already up to date.")
        return 0

    old_url, new_url = _app_urls(old_settings, new_settings)
    if _moved_site(old_url, new_url):
        message = f"\nThe app moves from {_site_label(old_url)} to {_site_label(new_url)}, so this is a different app."
        if stale:
            message += (
                " The old app's APP_* settings below will be removed from .env, so its token, key "
                "and headers are not sent to the new one. Set any you still need again after this."
            )
        print(message)
        kept = [f"{key}={merged[key]}" for key in _KEPT_ON_MOVE if merged.get(key)]
        if kept:
            print(
                f"\n  Kept: {', '.join(kept)}. These limit how hard the kit pushes the app; "
                "change them in .env if the new app needs different values."
            )
        # rt passes this window's environment on, and a setting there wins over .env: any
        # APP_* setting it holds that .env won't (an old token, say) would still be sent.
        in_shell = sorted(
            key for key, value in os.environ.items()
            if key.startswith(_APP_PREFIX) and key not in _KEPT_ON_MOVE and value and value != merged.get(key, "")
        )
        if in_shell:
            print(
                f"\n  Set in this terminal window to something other than .env will hold, and the window "
                f"wins over .env: {', '.join(in_shell)}. The kit would use the window's value, which may "
                f"be the old app's. Clear each one (PowerShell: Remove-Item Env:{in_shell[0]})."
            )
    print(f"\n{'Will update' if ENV_FILE.exists() else 'Will create'} {ENV_FILE}:\n")
    for change in changes:
        print(change)

    confirm = _ask("\nWrite these settings?", "yes", ("yes", "no"))
    if confirm != "yes":
        print("Cancelled.")
        return 0

    _write_env({k: v for k, v in merged.items() if old_settings.get(k, "") != v}, ENV_FILE, remove=stale)
    print(f"\nWrote {ENV_FILE}")
    print("Next: rt smoke   (check that the connection works)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
