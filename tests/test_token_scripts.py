"""
set_token.sh and fix.sh.

What went wrong that they answer: a Hugging Face token was typed into .env as a bare
line (no HF_TOKEN=), which made the server refuse to start, and the same token was
pasted in a chat. These tests pin that

  * the .env rewrite (the one part that is Python, so it runs on any machine) repairs
    exactly that, keeps everything else, and never leaves two HF_TOKEN lines;
  * the token is never printed or put on a command line;
  * fix.sh cannot go back to older code, cannot touch models/data/venv, and cannot be
    broken by unpacking a zip over itself.

The shell parts that need a real bash (curl, ps, kill, restart) are exercised only where
a working bash exists; on this Windows machine they are skipped. Those lines were
reviewed by hand, NOT run.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SET = ROOT / "set_token.sh"
FIX = ROOT / "fix.sh"

# fake, but shaped like the real thing: hf_ and 34 letters/digits
TOKEN = "hf_" + "aB3dE5gH7jK9mN1pQ3sT5vX7zA9cD1fG3h"
OLDTOKEN = "hf_" + "Zy8xW6vU4tS2rQ0pO8nM6lK4jI2hG0fE8d"


def _text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _snippet(p: Path) -> str:
    m = re.search(r"<<'PYEOF'\n(.*?)\nPYEOF\n", _text(p), re.S)
    assert m, f"{p.name} has no PYEOF block"
    return m.group(1)


def _edit(tmp_path, mode: str, env_text: str | bytes, token: str = ""):
    path = tmp_path / ".env"
    if env_text is not None:
        path.write_bytes(env_text if isinstance(env_text, bytes) else env_text.encode())
    env = {**os.environ, "HF_NEW_TOKEN": token}
    r = subprocess.run([sys.executable, "-I", "-c", _snippet(SET), mode, str(path)],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    res = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    return path, res


# --- the files themselves ------------------------------------------------------------

@pytest.mark.parametrize("p", [SET, FIX])
def test_scripts_exist_with_unix_line_ends(p):
    raw = p.read_bytes()
    assert raw.startswith(b"#!/usr/bin/env bash\n")
    assert b"\r" not in raw, f"{p.name} must use LF line ends (bash fails on CR)"


def test_both_scripts_edit_env_with_the_same_code():
    assert _snippet(SET) == _snippet(FIX)


# --- the .env rewrite ------------------------------------------------------------------

def test_repair_fixes_the_broken_env_from_the_server(tmp_path):
    broken = (f"BOSS_SERVER_PORT=8713\r\nBOSS_GPU_ENABLED=true\r\nHF_TOKEN=hf_APNA_TOKEN_YAHAN\r\n"
              f"{OLDTOKEN}\r\n# my note\r\nBOSS_VIDEO_CARDS=2")
    path, res = _edit(tmp_path, "repair", broken)
    assert path.read_text() == ("BOSS_SERVER_PORT=8713\nBOSS_GPU_ENABLED=true\n# my note\n"
                                "BOSS_VIDEO_CARDS=2\n")
    assert res["dropped"] == "2" and res["odd"] == ""


def test_repair_keeps_a_real_token_and_every_other_line(tmp_path):
    text = f"A=1\nHF_TOKEN={TOKEN}\nB=\"two words\"\n\nC=3\n"
    path, res = _edit(tmp_path, "repair", text)
    assert path.read_text() == text
    assert res["dropped"] == "0"


def test_repair_reports_lines_that_are_not_name_equals_value(tmp_path):
    path, res = _edit(tmp_path, "repair", "A=1\nthis is wrong\n# fine\n\nB=2\nalso wrong\n")
    assert res["odd"] == "2,6"
    assert "this is wrong" in path.read_text()          # reported, never deleted


def test_set_replaces_every_old_token_line_with_exactly_one(tmp_path):
    text = f"A=1\nHF_TOKEN=hf_APNA_TOKEN_YAHAN\nHF_TOKEN={OLDTOKEN}\n{OLDTOKEN}\nB=2\n"
    path, res = _edit(tmp_path, "set", text, TOKEN)
    out = path.read_text()
    assert out == f"A=1\nB=2\nHF_TOKEN={TOKEN}\n"
    assert OLDTOKEN not in out
    assert out.count("HF_TOKEN=") == 1


def test_set_creates_env_when_there_is_none(tmp_path):
    path, _ = _edit(tmp_path, "set", None, TOKEN)
    assert path.read_text() == f"HF_TOKEN={TOKEN}\n"


def test_set_refuses_an_empty_token(tmp_path):
    path = tmp_path / ".env"
    path.write_text("A=1\n")
    r = subprocess.run([sys.executable, "-I", "-c", _snippet(SET), "set", str(path)],
                       capture_output=True, text=True, env={**os.environ, "HF_NEW_TOKEN": ""},
                       timeout=60)
    assert r.returncode != 0
    assert path.read_text() == "A=1\n"                   # untouched


def test_remove_deletes_the_token_only(tmp_path):
    path, res = _edit(tmp_path, "remove", f"A=1\nHF_TOKEN={TOKEN}\nB=2\n")
    assert path.read_text() == "A=1\nB=2\n"
    assert res["dropped"] == "1"


def test_remove_without_env_does_nothing(tmp_path):
    path, res = _edit(tmp_path, "remove", None)
    assert not path.exists() and res["dropped"] == "0"


@pytest.mark.skipif(os.name == "nt", reason="file modes are POSIX")
def test_env_is_private_after_a_rewrite(tmp_path):
    path, _ = _edit(tmp_path, "set", "A=1\n", TOKEN)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [f.name for f in tmp_path.iterdir()] == [".env"]      # no temp file left behind


# --- the token never leaks ---------------------------------------------------------------

def test_set_token_never_prints_or_passes_the_token_on_a_command_line():
    code = [ln for ln in _text(SET).splitlines() if not ln.lstrip().startswith("#")]
    users = [ln for ln in code if re.search(r"\$\{?TOKEN\b|\"\$TOKEN\"", ln)]
    assert users, "expected the script to use the token"
    for ln in users:
        shown = re.split(r"\b(?:echo|say|die)\b", ln, maxsplit=1)
        if len(shown) == 2:                                   # what comes after the printing command
            assert not re.search(r"\$\{?TOKEN\b", shown[1]), f"prints the token: {ln.strip()}"
        if "printf" in ln:
            assert "header = " in ln and "Authorization: Bearer" in ln, ln.strip()
    # the only place that sends it anywhere is curl's standard input
    curl = [ln for ln in code if "curl" in ln]
    assert curl and all("-K -" in ln for ln in curl)
    assert not any("$TOKEN" in ln or "${TOKEN" in ln for ln in curl)
    assert "set -x" not in _text(SET) and "set -x" not in _text(FIX)


def test_the_token_reaches_python_in_the_environment_not_in_arguments():
    code = _text(SET)
    assert 'export HF_NEW_TOKEN="$TOKEN"' in code
    assert re.search(r'"\$PY" - "\$1" "\$ENV" <<', code)


def test_a_token_is_never_written_into_the_repository_files():
    for p in (SET, FIX, ROOT / "diagnose.sh", ROOT / ".env.example"):
        assert not re.search(r"hf_[A-Za-z0-9]{30,}", _text(p)), p.name


# --- ltx.sh says WHY it cannot download -----------------------------------------------------

def test_ltx_tells_a_wrong_token_from_a_missing_licence():
    """Dashboard said only "your HF_TOKEN cannot download LTX-2.5 yet" for every cause (a
    placeholder in .env, a revoked token, a licence not accepted, no internet)."""
    code = _text(ROOT / "ltx.sh")
    assert "-w '%{http_code}'" in code
    block = code[code.index("checking your access to LTX-2.5"):code.index("Hugging Face answered HTTP")]
    for http in ("200)", "401)", "403)", '000|"")'):
        assert http in block, http
    assert "Agree and access" in block and "set_token.sh" in block
    assert code.index('hf_*) ;;') < code.index("checking your access")      # a placeholder is caught first


def test_ltx_sends_the_token_to_curl_on_stdin_only():
    live = [ln for ln in _text(ROOT / "ltx.sh").splitlines() if not ln.lstrip().startswith("#")]
    curls = [ln for ln in live if re.search(r"\bcurl\b", ln)]
    assert curls
    for ln in curls:
        assert "HF_TOKEN" not in ln, ln.strip()
    assert any("-K -" in ln for ln in curls)


def test_dashboard_points_to_set_token_not_to_echo_into_env():
    js = _text(ROOT / "app" / "static" / "dashboard.js")
    assert "set_token.sh" in js
    assert "echo 'HF_TOKEN=" not in js


# --- fix.sh is careful --------------------------------------------------------------------

def test_fix_never_goes_back_to_older_code():
    code = _text(FIX)
    i_check = code.index("cat-file -e origin/main:set_token.sh")
    i_reset = code.index("reset -q --hard origin/main")
    assert i_check < i_reset                                  # GitHub must have the new files first
    assert "git clean" not in code and "--force" not in code


def test_fix_keeps_the_users_settings_and_never_touches_models_or_data():
    code = _text(FIX)
    for name in ("models.yaml", "routing.yaml", "settings.yaml"):
        assert name in code
    live = [ln for ln in code.splitlines() if not ln.lstrip().startswith("#")]
    for ln in live:
        assert not re.search(r"\b(rm|mv)\b[^\n]*(comfyui|/models|/data|venv)", ln), ln.strip()
        assert not re.search(r"(^|[;&|]\s*)(bash|sh|source|\.)\s+\S*vast_setup", ln), ln.strip()
    for ln in live:                                           # rm only ever removes temp folders
        if re.search(r"\brm -rf\b", ln):
            assert '"$tmp"' in ln or '"$KEEP"' in ln, ln.strip()


def test_fix_survives_being_overwritten_by_the_zip_it_unpacks():
    last = [ln for ln in _text(FIX).splitlines() if ln.strip()][-1]
    assert last == 'main "$@"; exit $?'
    assert re.search(r"^main\(\) \{", _text(FIX), re.M)


def test_fix_only_stops_install_programs_of_this_folder():
    code = _text(FIX)
    assert 'index($0, p) > 0' in code                         # "this folder"
    assert "main\\.py" in code                                # never ComfyUI's own server
    assert "uvicorn" not in code and "ollama" not in code     # never the app or the chat engine


# --- needs a real bash (skipped where there is none) -------------------------------------

def _bash_works() -> bool:
    exe = shutil.which("bash")
    if not exe or os.name == "nt":
        return False
    try:
        r = subprocess.run([exe, "-c", "echo ok"], capture_output=True, text=True, timeout=20)
    except Exception:  # noqa: BLE001
        return False
    return r.returncode == 0 and r.stdout.strip() == "ok"


needs_bash = pytest.mark.skipif(not _bash_works(), reason="no working bash on this machine")


def _project(tmp_path, env_text="A=1\n"):
    proj = tmp_path / "proj"
    (proj / "app").mkdir(parents=True)
    (proj / "app" / "main.py").write_text("")
    (proj / ".env").write_text(env_text)
    fake = tmp_path / "bin"
    fake.mkdir()
    curl = fake / "curl"
    curl.write_text('#!/usr/bin/env bash\ncat >/dev/null\nprintf "%s" "${FAKE_HF_CODE:-200}"\n')
    curl.chmod(0o755)
    return proj, fake


def _run_set(tmp_path, args=(), stdin="", code="200", env_text="A=1\n"):
    proj, fake = _project(tmp_path, env_text)
    env = {**os.environ, "BOSS_DIR": str(proj), "FAKE_HF_CODE": code,
           "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(SET), *args], input=stdin, capture_output=True, text=True,
                       env=env, timeout=60)
    return r, proj / ".env"


@needs_bash
def test_bash_saves_a_good_token_once_and_never_prints_it(tmp_path):
    r, env = _run_set(tmp_path, stdin=TOKEN + "\n", env_text=f"A=1\nHF_TOKEN=old\n{OLDTOKEN}\n")
    assert r.returncode == 0, r.stderr
    assert env.read_text() == f"A=1\nHF_TOKEN={TOKEN}\n"
    assert TOKEN not in r.stdout + r.stderr


@needs_bash
def test_bash_refuses_a_token_hugging_face_rejects(tmp_path):
    r, env = _run_set(tmp_path, stdin=TOKEN + "\n", code="401")
    assert r.returncode != 0
    assert env.read_text() == "A=1\n"
    assert TOKEN not in r.stdout + r.stderr


@needs_bash
def test_bash_refuses_something_that_is_not_a_token(tmp_path):
    for bad in ("hello\n", "hf_short\n", "\n", "HF_TOKEN=\n"):
        r, env = _run_set(tmp_path, stdin=bad)
        assert r.returncode != 0, bad
        assert env.read_text() == "A=1\n"


@needs_bash
def test_bash_accepts_a_token_pasted_with_its_name_and_quotes(tmp_path):
    r, env = _run_set(tmp_path, stdin=f'HF_TOKEN="{TOKEN}"\n')
    assert r.returncode == 0, r.stderr
    assert env.read_text() == f"A=1\nHF_TOKEN={TOKEN}\n"


@needs_bash
def test_bash_check_and_remove(tmp_path):
    r, _ = _run_set(tmp_path, args=["--check"], env_text="A=1\n")
    assert r.returncode != 0 and "No Hugging Face token" in r.stdout
    r, _ = _run_set(tmp_path, args=["--check"], env_text=f"HF_TOKEN={TOKEN}\n")
    assert r.returncode == 0 and TOKEN not in r.stdout
    r, env = _run_set(tmp_path, args=["--remove"], env_text=f"A=1\nHF_TOKEN={TOKEN}\n")
    assert r.returncode == 0 and env.read_text() == "A=1\n"


@needs_bash
def test_bash_fix_help_and_unknown_option():
    ok = subprocess.run(["bash", str(FIX), "--help"], capture_output=True, text=True, timeout=30)
    assert ok.returncode == 0 and "--zip" in ok.stdout
    bad = subprocess.run(["bash", str(FIX), "--nope"], capture_output=True, text=True, timeout=30)
    assert bad.returncode == 2
