"""
doctor.sh finds problems on a server, repairs the safe ones and prints one report that the
user pastes into a chat. So it must

  * never delete models, data or settings, and never pull a model,
  * only change things when it is NOT in --check mode,
  * never let a password, API key or token reach the screen (also through the colour codes of
    access.sh, which restart.sh runs),
  * judge the code it ships with as "new" (otherwise it would "repair" good code), and
  * survive being overwritten by the zip it unpacks while it runs.

These are text checks of the script, so they run on any machine.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "doctor.sh").read_text(encoding="utf-8")


def _code_lines():
    for line in SCRIPT.splitlines():
        if not line.lstrip().startswith("#"):
            yield line


def _commands():
    """Code lines with the sentences it shows the user taken out (those may say 'ollama rm x' as
    advice); quoted words without a space, such as "$P/video.sh", stay."""
    for line in _code_lines():
        yield re.sub(r'"[^"]* [^"]*"', '""', line)


def _function(name: str) -> str:
    start = SCRIPT.index(f"\n{name}() ")
    end = SCRIPT.index("\n}\n", start)
    return SCRIPT[start:end]


def test_script_basics():
    assert SCRIPT.startswith("#!/usr/bin/env bash\n")
    assert "\r" not in SCRIPT, "bash cannot run a script with Windows line ends"
    assert "doctor.sh" in SCRIPT.splitlines()[1]


def test_survives_being_overwritten_while_it_runs():
    """The zip that doctor.sh unpacks contains doctor.sh itself. Bash reads a script as it goes,
    so everything must be inside functions and the last line the only command that runs them."""
    lines = [ln for ln in SCRIPT.splitlines() if ln.strip()]
    assert lines[-1] == "run; exit $?"
    assert "\nrun() {" in SCRIPT


def test_every_check_runs_in_the_report():
    names = re.findall(r"^(chk_[a-z_]+)\(\) \{", SCRIPT, re.M)
    assert len(names) >= 12
    body = _function("report")
    missing = [n for n in names if n not in body]
    assert not missing, f"defined but never run: {missing}"


def test_flags_in_usage_match_the_ones_it_accepts():
    accepted = set(re.findall(r"^\s+(--[a-z-]+)\)", SCRIPT.split("ZIP_URL=", 1)[0], re.M))
    usage = SCRIPT.split("usage() {", 1)[1].split("\nEOF", 1)[0]
    shown = set(re.findall(r"doctor\.sh\s+(--[a-z-]+)", usage))
    assert accepted == {"--check", "--clean", "--no-restart", "--no-download", "--quick"}
    assert shown == accepted


def test_never_deletes_models_or_data_and_never_pulls_a_model():
    forbidden = re.compile(
        r"ollama (rm|pull|run|create|cp)\b|pip uninstall|git (reset|checkout|clean|pull|clone|push)"
        r"|(?<![\w-])(mkfs|dd|shred|truncate|pkill|killall|reboot|shutdown|systemctl|apt|apt-get)\s"
        r"|install\.sh|vast_setup\.sh|uninstall\.sh|--purge")
    bad = [ln.strip() for ln in _commands() if forbidden.search(ln)]
    assert not bad, "doctor.sh must not do this:\n" + "\n".join(bad)


def test_a_full_disk_report_lists_the_biggest_files_without_touching_them():
    body = _function("chk_disk")
    listing = body[body.index("the biggest single files"):body.index("how to read it")]
    assert "find " in listing and "-size +500M" in listing and "-printf" in listing
    assert "-delete" not in SCRIPT and "-exec" not in SCRIPT and "xargs" not in SCRIPT
    # it explains what each folder is, and that Ollama models are removed with ollama, not by hand
    for hint in ("ollama rm <name>", "comfyui/models", "data/ollama-models", "studio/"):
        assert hint in body


def test_every_delete_is_of_a_temporary_file_or_a_listed_leftover():
    allowed = {'"$tmp"', '"$t"', '"$d"'}
    deletes = 0
    for ln in _commands():
        for target in re.findall(r"(?:^|[;&|{]\s*|then\s+)rm (?:-[a-z]+ )*(\S+)", ln.strip()):
            deletes += 1
            assert target.rstrip(";") in allowed, f"unexpected delete: {ln.strip()}"
    assert deletes >= 4
    # the one real delete is limited to the two kinds of leftover, and only with --clean
    body = _function("chk_disk")
    assert body.count('rm -rf "$d"') == 1
    guarded = body.split('if [ "$CLEAN" -eq 1 ]', 1)[1].split("else", 1)[0]
    assert 'rm -rf "$d"' in guarded
    assert "*/BossAi-main|*/.cache/pip) rm -rf" in guarded
    assert "app/main.py" in body, "a BossAi-main folder is only removed when it is a copy of the project"


def test_kill_only_touches_the_ollama_server_it_found():
    kills = [ln.strip() for ln in _code_lines() if re.search(r"(?<![\w-])kill\s", ln)]
    assert kills, "expected the Ollama restart to use kill"
    assert all("$pids" in ln or "$alive" in ln for ln in kills), kills


def test_env_is_saved_before_it_is_changed():
    assert "env_backup" in _function("env_set") and "env_backup" in _function("env_off")
    assert "backups/doctor-env-" in _function("env_backup")
    writes = [ln.strip() for ln in _code_lines() if re.search(r"sed -i", ln)]
    # the env_off edit, the line ends of the scripts, and the line ends of .env (after env_backup)
    assert len(writes) == 3, writes
    assert any("env_backup;" in ln and '"$ENV"' in ln for ln in writes)
    # .env is only rewritten when the new copy kept (almost) all its lines
    body = _function("env_set")
    guard = body.index("before=")
    assert guard < body.index("return 1", guard) < body.index('cat "$tmp" > "$ENV"')


def test_check_mode_stops_every_fix():
    """Each fixing branch is behind `[ "$CHECK" -eq 1 ]` / `-eq 0`, so --check changes nothing."""
    for name in ("chk_code", "chk_scripts", "chk_env", "chk_cards", "chk_ollama", "chk_server",
                 "chk_models", "chk_video", "chk_tunnel"):
        assert 'CHECK" -eq' in _function(name), f"{name} ignores --check"
    # the helpers that change things are only called from those guarded places
    for helper in ("download_zip", "run_zip_fix", "restart_server", "start_ollama", "stop_ollama"):
        callers = [n for n in re.findall(r"^([a-z_]+)\(\) \{", SCRIPT, re.M)
                   if re.search(rf"\b{helper}\b", _function(n)) and n != helper]
        assert callers, f"{helper} is never used"
        assert all(c.startswith("chk_") or c in {"start_ollama", "server_why"} for c in callers), (helper, callers)


def test_checks_start_with_the_ones_the_others_depend_on():
    """Code first (a restart is then needed), Ollama before the server, the server before its API."""
    order = re.findall(r"sec \"\d+\. [^\"]+\";\s+(chk_[a-z_]+)", _function("report"))
    for before, after in (("chk_code", "chk_server"), ("chk_ollama", "chk_server"),
                          ("chk_cards", "chk_server"), ("chk_server", "chk_models"),
                          ("chk_gpu", "chk_ollama"), ("chk_gpu", "chk_cards")):
        assert order.index(before) < order.index(after), (before, after, order)


# ---------------------------------------------------------------- secrets


def _rules(function_name: str, regex: str):
    body = _function(function_name)
    rules = []
    for expr in re.findall(regex, body):
        delim = expr[1]
        pattern, replacement, flags = expr[2:].split(delim)
        pattern = pattern.replace("[:space:]", r"\s").replace(r"\x1b", "\x1b")
        rules.append((re.compile(pattern, re.I if "I" in flags else 0), replacement))
    return rules


def _screen(text: str) -> str:
    """What the user sees: colour codes removed, then secrets hidden (same order as run())."""
    text = _rules("strip_ansi", r"'(s.*)'")[0][0].sub("", text)
    for pattern, replacement in _rules("redact", r"-e '(s.*)'"):
        text = pattern.sub(replacement, text)
    return text


def test_run_pipes_everything_through_strip_ansi_then_redact():
    body = _function("run")
    assert "report 2>&1 | strip_ansi | redact | tee" in body


def test_secrets_never_reach_the_report():
    secrets = {
        "HF_TOKEN=hf_" + "a" * 34: "a" * 20,
        "BOSS_ADMIN_PASSWORD=S3cretPass!word": "S3cretPass",
        "BOSS_API_KEYS=key-one-abcdefgh,key-two-ijklmnop": "key-two-ijklmnop",
        "curl -H Authorization: Bearer hf_" + "B" * 34 + " https://huggingface.co": "B" * 20,
        "token ghp_" + "c" * 30: "c" * 20,
        "open https://example-fake-words-here.trycloudflare.com/dashboard": "example-fake",
        # access.sh, which restart.sh runs, prints these with colour codes around the label
        "  \x1b[1mAPI key:\x1b[0m   boss-" + "e" * 30 + "   (for scripts)": "e" * 20,
        "  \x1b[1mPassword:\x1b[0m  Zk4mNq8RtVw2XyBc7HdJ": "Zk4mNq8RtVw2XyBc7HdJ",
        "API key: boss_" + "f" * 30: "f" * 20,
    }
    for text, secret in secrets.items():
        shown = _screen(text)
        assert secret not in shown, f"leaked: {text!r} -> {shown!r}"
        assert "\x1b" not in shown


def test_the_report_keeps_what_it_is_for():
    for text in ("  ok      all 10 known fixes are in this code", "  PROBLEM only 1 of 4 video engines are running",
                 "  FIXED   Ollama now reads /workspace/x: 6 model(s) listed", "free: 4 GB on /",
                 "     qwen3:14b  9.3 GB", "  roles: general=qwen3:14b, coder=qwen2.5-coder:14b",
                 "  Hugging Face key check gave HTTP 200", "  7 key problems"):
        assert _screen(text) == text


def test_restart_output_is_filtered_before_it_is_shown():
    body = _function("quiet_run")
    pattern = re.search(r"grep -viE '([^']+)'", body).group(1)
    shown = re.compile(pattern, re.I)
    for hidden in ("  Username:  admin", "  Password:  abc", "  API key:   boss-x", "  Dashboard (from anywhere):  https://a.trycloudflare.com/dashboard",
                   "  On this server:  http://127.0.0.1:8713/dashboard", "HF_TOKEN set"):
        assert shown.search(hidden), f"would be shown: {hidden}"
    # restart.sh and the others can leave a program running in the background: never read their output through a pipe
    assert re.search(r'"\$@" >"\$t" 2>&1 </dev/null', body)


def test_the_hugging_face_key_is_only_ever_sent_to_curl():
    uses = [ln.strip() for ln in _code_lines() if re.search(r"\$\{?hf\}?(?![A-Za-z_])", ln)]
    assert uses
    bad = [ln for ln in uses if "curl" not in ln and '-z "$hf"' not in ln]
    assert not bad, "the key must never be printed:\n" + "\n".join(bad)
    # and the API key goes to curl on its standard input, not on the command line
    api = _function("api_call")
    assert "-K -" in api and "X-API-Key" in api and '-H "X-API-Key' not in api


# ---------------------------------------------------------------- it must trust the code it ships


def _marks():
    block = SCRIPT.split("MARKS=(", 1)[1].split("\n)\n", 1)[0]
    return [tuple(m.split("|")) for m in re.findall(r'"([^"]+\|[^"]+\|[^"]+)"', block)]


def test_the_shipped_code_passes_its_own_old_code_check():
    marks = _marks()
    assert len(marks) >= 8
    for file, text, label in marks:
        path = ROOT / file
        assert path.exists(), f"{file} is missing ({label})"
        assert text in path.read_text(encoding="utf-8"), f"{file} lacks {text!r}: doctor would call the new code old ({label})"


def test_doctor_agrees_with_fix_sh_about_what_new_code_is():
    fix = (ROOT / "fix.sh").read_text(encoding="utf-8")
    mine = {text for _, text, _ in _marks()}
    for needed in ("git_clone()", "_STOP_GRACE_S", "spread over", "resident_probe", "_committed_per_card"):
        assert needed in fix and needed in mine


def test_it_finds_the_project_and_the_zip_the_same_way_as_fix_sh():
    fix = (ROOT / "fix.sh").read_text(encoding="utf-8")
    for place in ("/workspace/BossAiV2.zip", '"$P/../BossAiV2.zip"', '"${HOME:-/root}/BossAiV2.zip"'):
        assert place in fix and place in SCRIPT
    assert 'BOSS_DIR="$P" bash "$fx" --no-token --no-restart --zip "$z"' in SCRIPT


def test_the_downloaded_zip_is_checked_before_it_is_used():
    body = _function("download_zip")
    assert "testzip()" in body and "app/main.py" in body and "fix.sh" in body
    assert "github.com/BossAi4U/BossAi/archive/refs/heads/main.zip" in SCRIPT
    assert "--max-time" in body and "--connect-timeout" in body


def test_the_ollama_model_folder_logic_matches_ollama_sh():
    """doctor.sh must predict the folder ollama.sh will use, in the same order."""
    ollama_sh = (ROOT / "ollama.sh").read_text(encoding="utf-8")
    body = _function("expected_store")
    order = ['OLLAMA_MODELS', 'data/ollama-models', '.ollama/models/blobs', '/usr/share/ollama/.ollama/models/blobs']
    positions = [body.index(x) for x in order]
    assert positions == sorted(positions)
    positions = [ollama_sh.index(x) for x in order[1:]]
    assert positions == sorted(positions)


def test_the_new_fix_is_listed_in_the_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "bash doctor.sh" in readme
