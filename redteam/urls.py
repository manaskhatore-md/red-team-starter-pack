"""URL helpers with no PyRIT import, so `rt init` can use them without loading PyRIT.

harnesses.pyrit_campaigns.target_factory imports them back; import them from either place.
"""

import re


def port_is_readable(parts) -> bool:
    """Whether a parsed URL's port is a number or absent.

    A password with an unencoded /, ? or # in it ends the host early, so what is left
    after the colon (part of the password) reads as the port. Such a URL never works.
    """
    try:
        return parts.port is None or parts.port >= 0
    except ValueError:
        return False


def redact_url(url: str) -> str:
    """The URL to show or store: without a user name and password, query string or fragment.

    An Azure Functions key (?code=...) or a user:password@ in APP_ENDPOINT is a credential,
    and the URL is printed at the start of every run, saved in the PyRIT database, and
    written into reports. A sign-in page's address can end in #access_token=... too.
    Requests still go to the full URL. The query becomes ?REDACTED and the fragment
    #REDACTED, so a reader can tell there was one (and redacting twice changes nothing).
    A secret in the path itself is not hidden.
    """
    from urllib.parse import urlsplit, urlunsplit

    try:
        parts = urlsplit(url)
    except ValueError:
        return "[unreadable URL]"
    # No scheme (https:// left off): urlsplit reads user:password@host/... as a scheme
    # and a path. Read it as a host instead, and give it back without the //.
    schemeless = not parts.netloc and "://" not in url and not url.startswith("/")
    if schemeless:
        try:
            parts = urlsplit("//" + url)
        except ValueError:
            return "[unreadable URL]"
    if not port_is_readable(parts):
        return "[unreadable URL]"
    host = parts.netloc.rpartition("@")[2]
    safe = urlunsplit((parts.scheme, host, parts.path, "", ""))
    if schemeless:
        safe = safe.removeprefix("//")
    return safe + ("?REDACTED" if parts.query else "") + ("#REDACTED" if parts.fragment else "")


def _url_secrets(url: str) -> list[tuple[str, str]]:
    """The forms of a URL's secrets to replace in text, each with its replacement.

    Each form carries some of the URL around the secret, so a short one (a query of v=1, a
    fragment of 1) does not replace the same characters elsewhere in a report.
    """
    from urllib.parse import urlsplit

    if not url:
        return []
    try:
        parts = urlsplit(url)
    except ValueError:
        return [(url, "[unreadable URL]")]
    pairs = [(url, redact_url(url))]
    without_fragment = url.partition("#")[0]
    if without_fragment != url:  # an HTTP client's error shows the URL it sent, which has no fragment
        pairs.append((without_fragment, redact_url(without_fragment)))
    if "@" in parts.netloc:
        pairs.append((parts.netloc, parts.netloc.rpartition("@")[2]))
    if parts.query and parts.path:  # with no path, a bare ?v=1 would match anywhere
        pairs.append((f"{parts.path}?{parts.query}", f"{parts.path}?REDACTED"))
    return [(old, new) for old, new in pairs if old != new]


# A URL in free text, up to whitespace or a character that usually ends a URL in a report.
_URL_IN_TEXT = re.compile(r"https?://[^\s`'\"<>()\[\]]+", re.IGNORECASE)
# Left outside a URL found in text: a sentence's full stop, Markdown bold, a table's pipe.
_AFTER_URL = ".,;:!*|\\"


def redact_urls(text: str, known: tuple[str, ...] | list[str] = ()) -> str:
    """The text with URL credentials taken out: user names and passwords, query strings, fragments.

    known: the URLs the run was given (APP_ENDPOINT and the like). Their user info, query
    and fragment are replaced wherever they appear, word for word, whatever surrounds them;
    that is the guarantee. Then any other http(s) URL with a user name, query or fragment
    is found by pattern and redacted, as far as the pattern can tell where it ends (a
    sign-in page's address, say). The pattern misses a URL in brackets or with no scheme.
    """
    # Longest first across all the URLs, so one URL's query that starts another's (?v=1 and
    # ?v=1&code=...) does not break the longer one before it is replaced.
    pairs = {pair for url in known for pair in _url_secrets(url)}
    for old, new in sorted(pairs, key=lambda pair: -len(pair[0])):
        text = text.replace(old, new)

    def one(m: re.Match) -> str:
        url = m.group(0)
        core = url.rstrip(_AFTER_URL)
        authority = core.split("://", 1)[1].split("/", 1)[0]
        if "@" in authority or "?" in core or "#" in core:
            return redact_url(core) + url[len(core):]
        return url

    return _URL_IN_TEXT.sub(one, text)
