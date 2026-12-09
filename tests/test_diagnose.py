"""
diagnose.sh prints a report that the user pastes into a chat. So it must

  * only READ (it is run on a server that is already in trouble), and
  * never let a password, API key or token reach the screen.

These are text checks of the script, so they run on any machine. The hiding rules
are the sed expressions inside the script itself, run here with Python's regex
engine (the patterns use nothing that differs between the two).
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "diagnose.sh").read_text(encoding="utf-8")


def _code_lines():
    for line in SCRIPT.splitlines():
        if not line.lstrip().startswith("#"):
            yield line


def test_diagnose_only_reads():
    forbidden = re.compile(
        r"(?<![\w-])(rm|mv|cp|kill|pkill|killall|chmod|chown|apt|apt-get|systemctl|reboot|shutdown)\s"
        r"|pip install|git (pull|reset|checkout|clone|fetch|commit|push)")
    bad = [line.strip() for line in _code_lines() if forbidden.search(line)]
    assert not bad, "diagnose.sh must not change anything:\n" + "\n".join(bad)


def test_the_hugging_face_token_is_only_ever_sent_to_curl():
    uses = [line.strip() for line in _code_lines() if re.search(r"\$\{?T\}?(?![A-Za-z_])", line)]
    assert uses, "expected the token check to use the token"
    bad = [line for line in uses if "curl" not in line and '-z "$T"' not in line]
    assert not bad, "the token must never be printed:\n" + "\n".join(bad)


def _rules():
    body = SCRIPT.split("redact() {", 1)[1].split("\n}\n", 1)[0]
    rules = []
    for expr in re.findall(r"-e '(s.*)'", body):
        delim = expr[1]
        pattern, replacement, flags = expr[2:].split(delim)
        pattern = pattern.replace("[:space:]", r"\s")      # POSIX class -> Python's, also inside [^...]
        rules.append((re.compile(pattern, re.I if "I" in flags else 0), replacement))
    return rules


def _hide(text: str) -> str:
    for pattern, replacement in _rules():
        text = pattern.sub(replacement, text)
    return text


def test_secrets_never_reach_the_report():
    secrets = {
        "HF_TOKEN=hf_" + "a" * 34: "a" * 20,
        "BOSS_ADMIN_PASSWORD=S3cretPass!word": "S3cretPass",
        "BOSS_API_KEYS=key-one-abcdefgh,key-two-ijklmnop": "key-two-ijklmnop",
        "curl -H Authorization: Bearer hf_" + "B" * 34 + " https://huggingface.co": "B" * 20,
        '{"password": "hunter2hunter2"}': "hunter2hunter2",
        "token ghp_" + "c" * 30: "c" * 20,
        "tunnel eyJ" + "d" * 30: "d" * 20,
        "open https://example-fake-words-here.trycloudflare.com/dashboard": "example-fake",
    }
    for text, secret in secrets.items():
        shown = _hide(text)
        assert secret not in shown, f"leaked: {text!r} -> {shown!r}"


def test_the_report_keeps_what_it_is_for():
    for text in ("  4  seconds  video.sh setup  running 12 min", "HTTP 200  connect 0.02s",
                 "Hugging Face token is set", "ComfyUI: downloaded", "progress: 6%",
                 # a real report lost its "HTTP" here once, to the hiding rule for "token: value"
                 "LTX-2.5 download test: HTTP 403   (200 = ok, 403 = licence not accepted yet)",
                 "Hugging Face accepts the saved key: HTTP 200", "video engines running: 2 of 4 (one per card)"):
        assert _hide(text) == text
