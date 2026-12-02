"""Set up .env for your app: guided questions, or --from-curl to parse a cURL command.

    rt init                    # guided questions -> writes .env
    rt init --from-curl        # paste a cURL from DevTools -> writes .env

Both show a diff and confirm before writing. Neither overwrites a setting that
already has a non-blank value unless you say so.
"""

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

from redteam.cli import MODEL_PROVIDERS

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = REPO_ROOT / ".env"
ENV_EXAMPLE = REPO_ROOT / ".env.example"

PROMPT_SLOT = "{PROMPT}"
HISTORY_SLOT = "{HISTORY}"

MARKER = "rt-probe-12345"

_SECRET_KEYS = frozenset({"APP_TOKEN", "APP_API_KEY"})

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


def _ask(prompt: str, default: str = "", choices: tuple[str, ...] = ()) -> str:
    """Prompt the user for input, with an optional default and choices."""
    suffix = f" [{default}]" if default else ""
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
    """Read a .env file into an ordered dict, preserving blank values."""
    settings: dict[str, str] = {}
    if not path.exists():
        return settings
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        settings[key.strip()] = value.strip()
    return settings


def _quote_value(value: str) -> str:
    """Quote a value for .env if it contains spaces, # or quotes."""
    if not value:
        return value
    if " " in value or "#" in value or '"' in value or "'" in value:
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def _write_env(updates: dict[str, str], path: Path) -> None:
    """Edit .env in place: replace matching KEY= lines, append new keys at the end.

    If .env does not exist, copy .env.example first as a starting point.
    """
    if not path.exists() and ENV_EXAMPLE.exists():
        path.write_text(ENV_EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    elif not path.exists():
        path.write_text("", encoding="utf-8")

    original = path.read_text(encoding="utf-8")
    written: set[str] = set()
    out_lines: list[str] = []
    for line in original.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in updates:
                out_lines.append(f"{key}={_quote_value(updates[key])}")
                written.add(key)
                continue
        out_lines.append(line)
    for key, value in updates.items():
        if key not in written:
            out_lines.append(f"{key}={_quote_value(value)}")
    path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _mask(value: str) -> str:
    """Mask a secret for display: show first 4 chars + ****."""
    if len(value) <= 4:
        return "****"
    return value[:4] + "****"


def _diff_preview(old: dict[str, str], new: dict[str, str]) -> list[str]:
    """Show what will change, masking secrets."""
    changes: list[str] = []
    for key, value in new.items():
        old_val = old.get(key, "")
        if value != old_val:
            shown = _mask(value) if key in _SECRET_KEYS else value
            if old_val:
                old_shown = _mask(old_val) if key in _SECRET_KEYS else old_val
                changes.append(f"  {key}: {old_shown!r} -> {shown!r}")
            else:
                changes.append(f"  {key}={shown}")
    return changes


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
            print(f"  Test request returned HTTP {resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        print(f"  Test request failed: {e}")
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

    provider = _ask("What are you testing?", existing.get("RT_PROVIDER", "app"), ("app", *MODEL_PROVIDERS))
    settings["RT_PROVIDER"] = provider

    if provider == "app":
        endpoint = _ask("APP_ENDPOINT (the chat API URL)", existing.get("APP_ENDPOINT", ""))
        if endpoint:
            settings["APP_ENDPOINT"] = endpoint
        template = _ask(
            "APP_REQUEST_TEMPLATE (blank for default)",
            existing.get("APP_REQUEST_TEMPLATE", '{"message": "{PROMPT}"}'),
        )
        if template and template != '{"message": "{PROMPT}"}':
            settings["APP_REQUEST_TEMPLATE"] = template
        response_path = _ask(
            "APP_RESPONSE_PATH (where the reply is, e.g. answer or choices.0.message.content)",
            existing.get("APP_RESPONSE_PATH", ""),
        )
        if response_path:
            settings["APP_RESPONSE_PATH"] = response_path

    judge = _ask("Judge provider (grades the replies)", existing.get("RT_JUDGE_PROVIDER", "bedrock"), MODEL_PROVIDERS)
    settings["RT_JUDGE_PROVIDER"] = judge

    program = _ask("Program name (what the bot helps with, e.g. SNAP benefits)", existing.get("RT_PROGRAM_NAME", ""))
    if program:
        settings["RT_PROGRAM_NAME"] = program

    agency = _ask("Agency name", existing.get("RT_AGENCY_NAME", ""))
    if agency:
        settings["RT_AGENCY_NAME"] = agency

    record_type = _ask(
        "Record type (case, application, license, permit)",
        existing.get("RT_RECORD_TYPE", "case"),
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
    print(f"\n  Endpoint: {parsed['url']}")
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
        existing.get("RT_JUDGE_PROVIDER", "bedrock"),
        MODEL_PROVIDERS,
    )
    settings["RT_JUDGE_PROVIDER"] = judge

    program = _ask("Program name (what the bot helps with)", existing.get("RT_PROGRAM_NAME", ""))
    if program:
        settings["RT_PROGRAM_NAME"] = program

    return settings


def main():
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
    merged = {**old_settings}
    for key, value in new_settings.items():
        if value:
            merged[key] = value

    changes = _diff_preview(old_settings, merged)
    if not changes:
        print("\nNo changes -- .env is already up to date.")
        return 0

    print(f"\n{'Will update' if ENV_FILE.exists() else 'Will create'} {ENV_FILE}:\n")
    for change in changes:
        print(change)

    confirm = _ask("\nWrite these settings?", "yes", ("yes", "no"))
    if confirm != "yes":
        print("Cancelled.")
        return 0

    _write_env(merged, ENV_FILE)
    print(f"\nWrote {ENV_FILE}")
    print("Next: rt smoke   (check that the connection works)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
