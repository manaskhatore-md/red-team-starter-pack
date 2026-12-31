"""Runtime environment checks shared by the `rt` CLI and kit entry points (stdlib-only)."""

from __future__ import annotations

import sys

# Keep equal to requires-python in pyproject.toml (checked by tests/test_lint_config.py).
MIN_PYTHON = (3, 12)


def require_supported_python(version_info=None) -> None:
    """Fail with a clear message if the kit is started on an older Python.

    pyproject.toml's requires-python blocks pip/uv installs on older interpreters, but
    someone running from a clone with an older venv bypasses pip. This guarantees a
    clear startup error on `rt`, `rt init`, and `load_settings()` (direct `python -m`
    runs of modules that import PyRIT at top level can still fail during import).
    """
    current = sys.version_info if version_info is None else version_info
    if tuple(current[:2]) < MIN_PYTHON:
        found = ".".join(str(part) for part in current[:3])
        needed = ".".join(str(part) for part in MIN_PYTHON)
        raise SystemExit(
            f"This kit requires Python {needed}+ (found Python {found} at {sys.executable}). "
            f"Install or activate Python {needed}+ and try again."
        )
