"""Console output helpers shared by the `rt` CLI and kit entry points (stdlib-only)."""

import sys

# Error handlers that never raise UnicodeEncodeError on unencodable characters.
# Every other handler (including 'strict', 'surrogateescape', 'surrogatepass', or None)
# can still crash on narrow streams such as Windows cp1252 pipes or LANG=C containers.
_NON_RAISING_HANDLERS = frozenset({
    "replace",
    "backslashreplace",
    "ignore",
    "xmlcharrefreplace",
    "namereplace",
})


def configure_console_encoding() -> None:
    """Keep prints from crashing with UnicodeEncodeError on narrow streams (e.g. Windows cp1252 pipes).

    Switches stdout and stderr to 'backslashreplace' when their current error handler can
    raise, while keeping their encoding untouched (so UTF-8 terminals print Unicode
    natively) and leaving any non-raising handler the caller configured as is.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure) and getattr(stream, "errors", None) not in _NON_RAISING_HANDLERS:
            try:
                reconfigure(errors="backslashreplace")
            except (OSError, ValueError):
                pass
