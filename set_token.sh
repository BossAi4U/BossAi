#!/usr/bin/env bash
#  BOSS AI MODEL V2 — set_token.sh        Build By @Ali
#
#  Saves your Hugging Face token in .env the safe way (LTX-2.5 and other gated
#  models need it). The token is typed hidden, never printed, and never put on a
#  command line, so neither `ps` nor the shell history can show it. .env is
#  rewritten as a whole: an old HF_TOKEN line, a token pasted without its name
#  and a placeholder are all replaced, so the file never ends up with two.
#
#  Usage:
#    bash set_token.sh            ask for the token, check it with Hugging Face, save it
#    bash set_token.sh --check    is a token saved, and does Hugging Face accept it?
#    bash set_token.sh --remove   delete the saved token
#
#  Works on its own. Never put the token in the code or in GitHub: the repository
#  is public, and Hugging Face revokes tokens it finds there.

usage() {
  cat <<'EOF'
Usage:
  bash set_token.sh            ask for the token (hidden), check it, save it in .env
  bash set_token.sh --check    is a token saved, and does Hugging Face accept it?
  bash set_token.sh --remove   delete the saved token
EOF
}

MODE=set
case "${1:-}" in
  "") ;;
  --check) MODE=check ;;
  --remove) MODE=remove ;;
  -h|--help) usage; exit 0 ;;
  *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
esac

say() { printf '  %s\n' "$*"; }
die() { printf '  ERROR: %s\n' "$*" >&2; exit 1; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
P=""
for c in "${BOSS_DIR:-}" "$HERE" /workspace/BossAiModel; do
  if [ -n "$c" ] && [ -f "$c/app/main.py" ]; then P="$c"; break; fi
done
[ -n "$P" ] || die "cannot find the BOSS AI folder (looked for app/main.py). Try:  BOSS_DIR=/path/to/BossAiModel bash set_token.sh"
ENV="$P/.env"

PY=python3
[ -x "$P/venv/bin/python" ] && PY="$P/venv/bin/python"
command -v "$PY" >/dev/null 2>&1 || die "python3 was not found"

Q1="'"
Q2='"'

# Rewrites .env in one piece. mode: repair | set | remove.
# Prints  dropped=<lines removed>  and  odd=<numbers of lines that are not NAME=value>.
# The new token comes in the environment variable HF_NEW_TOKEN, never as an argument.
envedit() {
  "$PY" - "$1" "$ENV" <<'PYEOF'
import os, re, sys, tempfile

mode, path = sys.argv[1], sys.argv[2]
token = os.environ.get("HF_NEW_TOKEN", "")
if mode == "set" and not token:
    sys.exit("no token given")
if mode != "set" and not os.path.exists(path):
    print("dropped=0")
    print("odd=")
    sys.exit(0)
try:
    with open(path, "rb") as fh:
        raw = fh.read().decode("utf-8", "replace")
except FileNotFoundError:
    raw = ""
lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
if lines and lines[-1] == "":
    lines.pop()
loose = re.compile(r"^\s*(hf|ghp|gho|ghs|github_pat|sk)[_-][A-Za-z0-9_-]{16,}\s*$")
real = re.compile(r"^hf_[A-Za-z0-9]{20,}$")
named = re.compile(r"^\s*HF_TOKEN=(.*)$")
out, dropped = [], 0
for ln in lines:
    if loose.match(ln):                      # a token pasted without its NAME=
        dropped += 1
        continue
    m = named.match(ln)
    if m:
        value = m.group(1).strip().strip("\"'")
        if mode in ("set", "remove") or not real.match(value):
            dropped += 1                     # old, doubled or placeholder line
            continue
    out.append(ln)
if mode == "set":
    out.append("HF_TOKEN=" + token)
folder = os.path.dirname(os.path.abspath(path))
fd, tmp = tempfile.mkstemp(prefix=".env.", dir=folder)
try:
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + ("\n" if out else ""))
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
except BaseException:
    if os.path.exists(tmp):
        os.unlink(tmp)
    raise
odd = [str(i + 1) for i, ln in enumerate(out)
       if ln.strip() and not ln.lstrip().startswith("#")
       and not re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*=", ln)]
print("dropped=%d" % dropped)
print("odd=" + ",".join(odd))
PYEOF
}

# the saved token, without quotes or spaces ("" when there is none)
saved_token() {
  local v
  [ -f "$ENV" ] || return 0
  v="$(grep -E '^HF_TOKEN=' "$ENV" 2>/dev/null | tail -1 | cut -d= -f2-)"
  v="${v//[[:space:]]/}"
  v="${v//$Q1/}"
  v="${v//$Q2/}"
  printf '%s' "$v"
}

# a Hugging Face token: hf_ and letters, digits or _ only, at least 24 characters long
looks_like_token() {
  case "$1" in
    hf_*) ;;
    *) return 1 ;;
  esac
  case "$1" in
    *[!A-Za-z0-9_]*) return 1 ;;
  esac
  [ "${#1}" -ge 24 ]
}

# prints the HTTP code of a request made with the token. The token travels on curl's
# standard input (-K -), so it is not in the process list.
hf_http() {
  printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" \
    | curl -s -o /dev/null -m 25 -K - $2 -w '%{http_code}' "$1" 2>/dev/null
}

# 0 = accepted, 1 = rejected by Hugging Face, 2 = could not ask
verify() {
  local c
  c="$(hf_http https://huggingface.co/api/whoami-v2)"
  case "$c" in
    200) say "Hugging Face accepts this token." ;;
    401) say "Hugging Face does NOT accept this token (it is wrong, expired or revoked)."; return 1 ;;
    *)   say "Could not check the token with Hugging Face (HTTP ${c:-none}); is the internet up?"; return 2 ;;
  esac
  c="$(hf_http https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-audio-vae-bf16.safetensors "-I -L")"
  case "$c" in
    200) say "LTX-2.5: access is OK (the licence is accepted)." ;;
    401|403) say "LTX-2.5: no access yet. Open https://huggingface.co/Lightricks/LTX-2.5 while logged in to the account this token belongs to, press 'Agree and access', then run:  bash set_token.sh --check" ;;
    *) say "LTX-2.5: could not check (HTTP ${c:-none})." ;;
  esac
  return 0
}

report_env() {
  local out odd
  out="$1"
  odd="$(printf '%s\n' "$out" | sed -n 's/^odd=//p')"
  if [ -n "$odd" ]; then
    say "Note: .env line(s) $odd are not NAME=value. Open it with  nano $ENV  and fix or delete them."
  fi
}

echo
say "BOSS AI MODEL V2 - Hugging Face token      Build By @Ali"
say "folder: $P"
echo

case "$MODE" in
  check)
    TOKEN="$(saved_token)"
    [ -n "$TOKEN" ] || { say "No Hugging Face token is saved in .env.  Save one with:  bash set_token.sh"; exit 1; }
    looks_like_token "$TOKEN" || { say "The saved HF_TOKEN does not look like a real token (a placeholder?).  Save a real one with:  bash set_token.sh"; exit 1; }
    say "A token is saved (${#TOKEN} characters)."
    verify
    [ "$?" -eq 1 ] && exit 1
    exit 0
    ;;
  remove)
    out="$(envedit remove)" || die "could not rewrite .env"
    say "The saved Hugging Face token was removed from .env."
    report_env "$out"
    exit 0
    ;;
esac

# --- save a new token ---------------------------------------------------------------
TOKEN=""
if [ -t 0 ]; then
  say "Paste your Hugging Face token. You will not see it while typing; press Enter when done."
  say "(Make one at https://huggingface.co/settings/tokens - type: Read.)"
  read -rsp "  token: " TOKEN
  echo
else
  read -r TOKEN
fi
TOKEN="${TOKEN//[[:space:]]/}"
TOKEN="${TOKEN//$Q1/}"
TOKEN="${TOKEN//$Q2/}"
TOKEN="${TOKEN#HF_TOKEN=}"
[ -n "$TOKEN" ] || die "nothing was entered. Nothing was changed."
looks_like_token "$TOKEN" || die "that does not look like a Hugging Face token (it starts with hf_ and is about 37 characters long). Nothing was changed."

verify
rc=$?
if [ "$rc" -eq 1 ]; then
  TOKEN=""
  die "not saved. Make a new Read token at https://huggingface.co/settings/tokens and run this again."
fi
[ "$rc" -eq 2 ] && say "Saving it anyway; check it later with:  bash set_token.sh --check"

export HF_NEW_TOKEN="$TOKEN"
out="$(envedit set)"
status=$?
unset HF_NEW_TOKEN
TOKEN=""
[ "$status" -eq 0 ] || die "could not write .env"

n="$(grep -c '^HF_TOKEN=' "$ENV" 2>/dev/null)"
say "Saved in $ENV  ($n HF_TOKEN line)."
report_env "$out"
echo
say "LTX-2.5 setup reads this file every time it starts, so you can press Install now."
say "For Model Hub downloads of gated models, restart once:  bash restart.sh"
echo
