"""Where settings come from: .env, another file named by RT_ENV_FILE, or only the environment."""

import io
import os
import subprocess
import sys

import dotenv.main
import pytest

from harnesses import env

# Settings the files below define. Each test starts and ends with none of them set.
NAMES = ("RT_ENV_TEST_A", "RT_ENV_TEST_B")


@pytest.fixture
def settings(clean_env, monkeypatch, tmp_path):
    """A fresh load_settings(): the real load_dotenv (conftest stubs it), and a .env path in tmp_path."""
    monkeypatch.setattr(dotenv, "load_dotenv", dotenv.main.load_dotenv)
    monkeypatch.setattr(env, "_loaded", None)
    monkeypatch.setattr(env, "DEFAULT_ENV_FILE", tmp_path / ".env")
    for name in NAMES:
        # Recorded as unset, so monkeypatch removes whatever load_dotenv sets.
        clean_env.setenv(name, "")
        clean_env.delenv(name)
    return tmp_path


def _write(path, **values):
    path.write_text("".join(f"{name}={value}\n" for name, value in values.items()))
    return path


def test_without_a_env_file_settings_come_from_the_environment(settings, clean_env, capsys):
    clean_env.setenv("RT_ENV_TEST_A", "from-shell")
    assert env.load_settings() == "environment variables (no .env)"
    assert env.os.environ["RT_ENV_TEST_A"] == "from-shell"
    assert "No .env found: reading settings from environment variables only" in capsys.readouterr().err


def test_a_env_file_is_loaded_and_the_environment_wins(settings, clean_env, capsys):
    _write(settings / ".env", RT_ENV_TEST_A="from-file", RT_ENV_TEST_B="from-file")
    clean_env.setenv("RT_ENV_TEST_A", "from-shell")
    assert env.load_settings() == ".env and environment variables"
    assert env.os.environ["RT_ENV_TEST_A"] == "from-shell"
    assert env.os.environ["RT_ENV_TEST_B"] == "from-file"
    assert capsys.readouterr().err == ""


def test_rt_env_file_names_another_file(settings, clean_env):
    _write(settings / ".env", RT_ENV_TEST_A="from-default")
    other = _write(settings / "pilot.env", RT_ENV_TEST_A="from-other")
    clean_env.setenv("RT_ENV_FILE", str(other))
    assert env.load_settings() == f"{other} and environment variables"
    assert env.os.environ["RT_ENV_TEST_A"] == "from-other"


def test_a_missing_rt_env_file_stops(settings, clean_env):
    # Running on the wrong settings is worse than not running.
    clean_env.setenv("RT_ENV_FILE", str(settings / "missing.env"))
    with pytest.raises(SystemExit, match="missing.env is not a file.*RT_ENV_FILE=none"):
        env.load_settings()


@pytest.mark.parametrize("value", ["none", "None", "off", "0"])
def test_rt_env_file_none_skips_the_env_file(settings, clean_env, capsys, value):
    _write(settings / ".env", RT_ENV_TEST_A="from-file")
    clean_env.setenv("RT_ENV_FILE", value)
    assert env.load_settings() == "environment variables (RT_ENV_FILE=none)"
    assert "RT_ENV_TEST_A" not in env.os.environ
    # Asked for on purpose, so no note.
    assert capsys.readouterr().err == ""


def test_settings_load_once_per_process(settings, capsys):
    env.load_settings()
    capsys.readouterr()
    _write(settings / ".env", RT_ENV_TEST_A="too-late")
    assert env.load_settings() == "environment variables (no .env)"
    assert "RT_ENV_TEST_A" not in env.os.environ
    assert capsys.readouterr().err == ""


def test_every_entry_point_loads_settings_through_load_settings():
    # A module calling load_dotenv() itself would skip RT_ENV_FILE.
    offenders = [
        str(path.relative_to(env.REPO_ROOT))
        for folder in ("harnesses", "scripts", "redteam")
        for path in (env.REPO_ROOT / folder).rglob("*.py")
        if path.name != "env.py" and "load_dotenv(" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_load_settings_configures_cp1252_stdout_and_stderr_for_non_ascii(settings, monkeypatch):
    out_buf, err_buf = io.BytesIO(), io.BytesIO()
    fake_out = io.TextIOWrapper(out_buf, encoding="cp1252")
    fake_err = io.TextIOWrapper(err_buf, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", fake_out)
    monkeypatch.setattr(sys, "stderr", fake_err)

    sample = "ASCII 你好 안녕하세요 مرحبا A\u200bB"
    with pytest.raises(UnicodeEncodeError):
        print(sample, file=sys.stdout)
    with pytest.raises(UnicodeEncodeError):
        print(sample, file=sys.stderr)

    env.load_settings()
    assert fake_out.encoding == "cp1252" and fake_out.errors == "backslashreplace"
    assert fake_err.encoding == "cp1252" and fake_err.errors == "backslashreplace"

    print(sample, file=sys.stdout)
    print(sample, file=sys.stderr)
    fake_out.flush()
    fake_err.flush()

    for buf in (out_buf, err_buf):
        text = buf.getvalue().decode("cp1252")
        assert "ASCII" in text
        assert "\\u4f60\\u597d" in text
        assert "\\u200b" in text


def test_configure_console_encoding_keeps_utf8_and_custom_error_handlers(monkeypatch):
    utf8_buf = io.BytesIO()
    utf8_out = io.TextIOWrapper(utf8_buf, encoding="utf-8")
    custom_err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="replace")
    monkeypatch.setattr(sys, "stdout", utf8_out)
    monkeypatch.setattr(sys, "stderr", custom_err)

    env.configure_console_encoding()
    assert utf8_out.encoding == "utf-8" and utf8_out.errors == "backslashreplace"
    assert custom_err.errors == "replace"

    print("你好", file=sys.stdout)
    utf8_out.flush()
    assert "你好" in utf8_buf.getvalue().decode("utf-8")

    # surrogateescape (e.g. LANG=C containers) still raises on CJK and must be upgraded.
    ascii_buf = io.BytesIO()
    ascii_out = io.TextIOWrapper(ascii_buf, encoding="ascii", errors="surrogateescape")
    monkeypatch.setattr(sys, "stdout", ascii_out)
    with pytest.raises(UnicodeEncodeError):
        print("你好", file=sys.stdout)
    env.configure_console_encoding()
    assert ascii_out.encoding == "ascii" and ascii_out.errors == "backslashreplace"
    print("你好", file=sys.stdout)
    ascii_out.flush()
    assert b"\\u4f60\\u597d" in ascii_buf.getvalue()

    # Streams without reconfigure (StringIO, None) or whose reconfigure raises do not fail.
    class BrokenStream:
        errors = "strict"

        def reconfigure(self, **_kwargs):
            raise OSError("not reconfigurable")

    for pair in ((io.StringIO(), None), (BrokenStream(), io.StringIO())):
        monkeypatch.setattr(sys, "stdout", pair[0])
        monkeypatch.setattr(sys, "stderr", pair[1])
        env.configure_console_encoding()


def _has_main_guard(tree):
    import ast

    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
        ):
            sides = (test.left, test.comparators[0])
            has_name = any(isinstance(s, ast.Name) and s.id == "__name__" for s in sides)
            has_main = any(isinstance(s, ast.Constant) and s.value == "__main__" for s in sides)
            if has_name and has_main:
                return True
    return False


def _cli_entry_point_calls():
    import ast

    results = []
    for folder in ("harnesses", "scripts", "redteam"):
        for path in sorted((env.REPO_ROOT / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            if not _has_main_guard(tree):
                continue
            called = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        called.add(node.func.id)
                    elif isinstance(node.func, ast.Attribute):
                        called.add(node.func.attr)
            results.append((path.relative_to(env.REPO_ROOT).as_posix(), called))
    return results


def test_every_cli_entry_point_configures_console_encoding():
    entry_points = _cli_entry_point_calls()
    missing = [rel for rel, called in entry_points if not (called & {"load_settings", "configure_console_encoding"})]
    assert len(entry_points) >= 14
    assert missing == []


def test_subprocess_with_cp1252_pipe_prints_non_ascii_without_crashing():
    sub_env = {
        **os.environ,
        "PYTHONIOENCODING": "cp1252",
        "PYTHONUTF8": "0",
        "RT_ENV_FILE": "none",
        "PYTHONPATH": str(env.REPO_ROOT),
    }
    # load_settings() upgrades strict cp1252 stdout so non-ASCII prints escape instead of crashing.
    code = (
        "import sys; assert sys.stdout.errors == 'strict'; "
        "from harnesses.env import load_settings; load_settings(); "
        "print('probe: 我有两份工作 A\\u200bB')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=sub_env, capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode("cp1252", errors="replace")
    assert b"\\u6211\\u6709" in proc.stdout
    assert b"\\u200b" in proc.stdout

    # rt itself (stdlib-only) upgrades strict cp1252 stdout in redteam.cli.main().
    rt_code = (
        "import sys; assert sys.stdout.errors == 'strict'; "
        "import redteam.cli as cli; assert cli.main(['--help']) == 0; "
        "print('rt stdout: 你好')"
    )
    rt_proc = subprocess.run([sys.executable, "-c", rt_code], env=sub_env, capture_output=True)
    assert rt_proc.returncode == 0, rt_proc.stderr.decode("cp1252", errors="replace")
    assert b"\\u4f60\\u597d" in rt_proc.stdout


def test_non_load_settings_entry_points_configure_cp1252_console(monkeypatch):
    from harnesses.pyrit_campaigns import rubrics
    from scripts import init_wizard

    # rubrics.main() configures stdout/stderr without calling load_settings().
    rubric_out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", rubric_out)
    assert rubrics.main(["check"]) == 0
    assert rubric_out.errors == "backslashreplace"

    # init_wizard.main() configures stdout/stderr before reading input or printing previews.
    init_out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", init_out)
    monkeypatch.setattr(sys, "argv", ["init_wizard", "--from-curl"])
    monkeypatch.setattr("builtins.input", lambda *_args: "")
    with pytest.raises(SystemExit, match="No cURL command pasted"):
        init_wizard.main()
    assert init_out.errors == "backslashreplace"


@pytest.mark.parametrize("version", [(3, 12, 0), (3, 13, 1), (3, 14, 0), (4, 0, 0)])
def test_require_supported_python_accepts_python_312_and_newer(version):
    from redteam.runtime import require_supported_python

    require_supported_python(version)


@pytest.mark.parametrize("version", [(3, 10, 14), (3, 11, 9)])
def test_require_supported_python_rejects_older_python_with_clear_message(version):
    from redteam.runtime import require_supported_python

    found = ".".join(str(part) for part in version)
    with pytest.raises(SystemExit) as exc_info:
        require_supported_python(version)
    message = str(exc_info.value)
    assert "Python 3.12+" in message
    assert f"found Python {found}" in message
    assert sys.executable in message


def test_every_cli_entry_point_checks_python_version():
    entry_points = _cli_entry_point_calls()
    missing = [rel for rel, called in entry_points if not (called & {"load_settings", "require_supported_python"})]
    assert len(entry_points) >= 14
    assert missing == []


def test_entry_points_stop_cleanly_on_older_python(settings, monkeypatch):
    from harnesses.pyrit_campaigns import rubrics
    from redteam import cli
    from scripts import init_wizard

    monkeypatch.setattr(sys, "version_info", (3, 11, 9, "final", 0))

    with pytest.raises(SystemExit, match=r"requires Python 3\.12\+.*found Python 3\.11\.9"):
        env.load_settings()

    with pytest.raises(SystemExit, match=r"requires Python 3\.12\+.*found Python 3\.11\.9"):
        cli.main(["--help"])

    with pytest.raises(SystemExit, match=r"requires Python 3\.12\+.*found Python 3\.11\.9"):
        rubrics.main(["check"])

    monkeypatch.setattr(sys, "argv", ["init_wizard"])
    with pytest.raises(SystemExit, match=r"requires Python 3\.12\+.*found Python 3\.11\.9"):
        init_wizard.main()
