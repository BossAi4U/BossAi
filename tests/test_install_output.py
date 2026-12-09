"""
The install scripts must show their progress while a step runs.

On a fresh server `bash ollama.sh | sed '1,2d' | tee log | sed ...` looked frozen
for as long as Ollama took to install: sed holds its output back in a buffer when
it writes into a pipe, so the lines of a long step (Ollama installing, models
pulling, the tunnel starting) only appeared once the step was over. `sed -u`
passes every line on at once.

These are plain text checks of the scripts, so they run on any machine.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _live_pipelines(name: str):
    """Lines that run another BOSS script and filter its output with sed.
    (healthcheck.sh is left out: it is filtered down to a few lines at the end.)"""
    text = (ROOT / name).read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), 1):
        if 'bash "${HERE}/' in line and "| sed" in line and "healthcheck.sh" not in line:
            yield number, line.strip()


@pytest.mark.parametrize("name", ["install.sh", "boot.sh"])
def test_live_steps_pass_their_output_on_through_unbuffered_sed(name):
    lines = list(_live_pipelines(name))
    assert lines, f"{name}: expected at least one step piped through sed"
    buffered = [f"{name}:{n}: {line}" for n, line in lines if re.search(r"\bsed (?!-u\b)", line)]
    assert not buffered, "these steps show nothing until they finish:\n" + "\n".join(buffered)


def test_ollama_installer_download_cannot_hang_for_ever():
    text = (ROOT / "ollama.sh").read_text(encoding="utf-8")
    at = text.index("https://ollama.com/install.sh -o")
    command = text[text.rindex("curl", 0, at):at]
    assert "--connect-timeout" in command and "--max-time" in command


def test_setup_scripts_never_wait_for_ever_on_a_git_download():
    """A bare `git clone` waits without end when the connection stalls, which left the
    video setup at "getting ComfyUI 3%". Every download goes through git_net (it drops a
    transfer under 1 KB/s for 60 s) or git_clone (the same, tried up to 4 times)."""
    bare = re.compile(r"\bgit (-C \S+ )?(clone|fetch|pull)\b")
    found = [f"{p.name}:{n}: {line.strip()}"
             for p in sorted(ROOT.glob("*.sh"))
             for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
             if bare.search(line) and not line.lstrip().startswith("#")]
    assert not found, "use git_net / git_clone from _common.sh:\n" + "\n".join(found)
    common = (ROOT / "_common.sh").read_text(encoding="utf-8")
    assert "http.lowSpeedLimit" in common and "git_clone()" in common
