#!/usr/bin/env bash
#  BOSS AI MODEL V2 — fix.sh        Build By @Ali
#
#  One command that gets a server out of "old code / broken .env / stuck install":
#    1. makes a private backup of config and .env  (backups/)
#    2. repairs .env  (a token pasted without HF_TOKEN=, a placeholder line, Windows line ends)
#    3. brings in the new code: from BossAiV2.zip if you uploaded one, otherwise from
#       GitHub - but only when GitHub really has the new files, so it never goes back
#       to older code. Your config/models.yaml, routing.yaml and settings.yaml stay as they are.
#    4. stops install programs that the old code left running
#    5. offers to save your Hugging Face token (hidden), if none is saved
#    6. restarts BOSS AI and waits until it answers
#  It never touches models, data, comfyui or the venv, and never runs vast_setup.sh.
#
#  Usage:
#    bash fix.sh                       (finds /workspace/BossAiV2.zip by itself)
#    bash fix.sh --zip /path/BossAiV2.zip
#    bash fix.sh --no-token            do not ask about the Hugging Face token
#    bash fix.sh --no-restart          do everything except the restart
#
#  Works on its own, so you can upload just this file and run it.

usage() {
  cat <<'EOF'
Usage:
  bash fix.sh                       repair, update, restart (uses /workspace/BossAiV2.zip if it is there)
  bash fix.sh --zip /path/BossAiV2.zip
  bash fix.sh --no-token            do not ask about the Hugging Face token
  bash fix.sh --no-restart          do everything except the restart
EOF
}

ZIP=""
ASK_TOKEN=1
RESTART=1
while [ $# -gt 0 ]; do
  case "$1" in
    --zip) shift; ZIP="${1:-}" ;;
    --no-token) ASK_TOKEN=0 ;;
    --no-restart) RESTART=0 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

say()  { printf '  %s\n' "$*"; }
step() { printf '\n[%s] %s\n' "$1" "$2"; }
die()  { printf '\n  ERROR: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
P=""
for c in "${BOSS_DIR:-}" "$HERE" /workspace/BossAiModel; do
  if [ -n "$c" ] && [ -f "$c/app/main.py" ]; then P="$c"; break; fi
done
[ -n "$P" ] || die "cannot find the BOSS AI folder (looked for app/main.py). Try:  BOSS_DIR=/path/to/BossAiModel bash fix.sh"
ENV="$P/.env"

PY=python3
[ -x "$P/venv/bin/python" ] && PY="$P/venv/bin/python"

# Rewrites .env in one piece (same code as set_token.sh). mode: repair | set | remove.
# Prints  dropped=<lines removed>  and  odd=<numbers of lines that are not NAME=value>.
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

# the new code is here when these markers of the latest fixes are all present
code_is_new() {
  [ -f "$P/set_token.sh" ] && [ -f "$P/diagnose.sh" ] && [ -f "$P/fix.sh" ] \
    && grep -q 'git_clone()' "$P/_common.sh" 2>/dev/null \
    && grep -q '_STOP_GRACE_S' "$P/app/video_setup.py" 2>/dev/null \
    && grep -q 'spread over' "$P/app/resource_manager.py" 2>/dev/null \
    && grep -q 'reclaim_gap_s' "$P/app/resource_manager.py" 2>/dev/null \
    && grep -q 'resident_probe' "$P/app/resource_manager.py" 2>/dev/null \
    && grep -q '_committed_per_card' "$P/app/resource_manager.py" 2>/dev/null \
    && grep -q 'ThinkStripper' "$P"/app/*_client.py 2>/dev/null \
    && grep -q '_fill_missing_inputs' "$P/app/multimodal/comfyui_client.py" 2>/dev/null \
    && [ -f "$P/app/deliverables.py" ]
}

find_zip() {
  local z
  for z in /workspace/BossAiV2.zip "$P/../BossAiV2.zip" "${HOME:-/root}/BossAiV2.zip"; do
    if [ -f "$z" ]; then printf '%s' "$z"; return 0; fi
  done
  return 1
}

# copy the new files over the project (no .env, data, comfyui, models or venv are in the zip)
apply_zip() {
  local z="$1" tmp m src
  tmp="$(mktemp -d)" || return 1
  if have unzip; then
    unzip -q -o "$z" -d "$tmp" || { rm -rf "$tmp"; return 1; }
  else
    "$PY" -m zipfile -e "$z" "$tmp" || { rm -rf "$tmp"; return 1; }
  fi
  m="$(find "$tmp" -maxdepth 3 -path '*/app/main.py' | head -1)"
  if [ -z "$m" ]; then rm -rf "$tmp"; return 1; fi
  src="$(dirname "$(dirname "$m")")"
  cp -a "$src"/. "$P"/ || { rm -rf "$tmp"; return 1; }
  rm -rf "$tmp"
}

# 0 = updated, 2 = no git here, 3 = GitHub does not have the new files yet, 1 = failed
apply_git() {
  have git && [ -d "$P/.git" ] || return 2
  timeout 120 git -C "$P" -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 fetch -q origin main || return 1
  git -C "$P" cat-file -e origin/main:set_token.sh 2>/dev/null || return 3
  git -C "$P" config core.fileMode false
  git -C "$P" reset -q --hard origin/main
}

update_code() {
  local z="" r KEEP f
  if [ -n "$ZIP" ]; then
    [ -f "$ZIP" ] || { say "the zip was not found: $ZIP"; return 1; }
    z="$ZIP"
  elif code_is_new; then
    say "this folder already has the new code - nothing to update"
    return 0
  else
    z="$(find_zip)" || z=""
  fi

  KEEP="$(mktemp -d)"
  for f in models.yaml routing.yaml settings.yaml; do
    [ -f "$P/config/$f" ] && cp -p "$P/config/$f" "$KEEP/$f"
  done

  r=1
  if [ -n "$z" ]; then
    say "using $z ($(date -r "$z" '+%Y-%m-%d %H:%M' 2>/dev/null))"
    apply_zip "$z" && r=0
    [ "$r" -eq 0 ] && say "new files copied from the zip" || say "could not read the zip"
  else
    say "no BossAiV2.zip found; trying GitHub"
    apply_git; r=$?
    case "$r" in
      0) say "updated from GitHub" ;;
      2) say "this folder is not a git checkout and there is no zip" ;;
      3) say "GitHub does not have the new files yet (they have not been uploaded), so the code was left as it is"; r=1 ;;
      *) say "could not reach GitHub" ;;
    esac
  fi

  for f in models.yaml routing.yaml settings.yaml; do     # your settings win over the packaged ones
    [ -f "$KEEP/$f" ] && cp -p "$KEEP/$f" "$P/config/$f"
  done
  rm -rf "$KEEP"
  return "$r"
}

# programs of an install the old code left running: the "bash ...<name>.sh setup" itself, and
# pip / git / curl / wget it started (but never ComfyUI's own main.py or the BOSS AI server)
stuck_pids() {
  ps -eo pid=,args= 2>/dev/null | awk -v p="$P" '
    $2 ~ /(^|\/)bash$/ && $0 ~ /(video|ltx|s2v|animate|studio|studio_best)\.sh setup/ && index($0, p) > 0 { print $1; next }
    (index($0, p "/comfyui") > 0 || $0 ~ /ComfyUI\.tmp/) && $0 !~ /main\.py/ \
      && $0 ~ /( -m pip |pip install|git[ ](clone|fetch)|git-remote|curl |wget )/ { print $1 }'
}

# everything that hangs below the given pids, from one snapshot of the process list
descendants() {
  ps -eo pid=,ppid= 2>/dev/null | awk -v roots="$*" '
    BEGIN { n = split(roots, r, " "); for (i = 1; i <= n; i++) want[r[i]] = 1 }
    { pp[NR] = $2; id[NR] = $1 }
    END {
      changed = 1
      while (changed) {
        changed = 0
        for (i in id) if (!(id[i] in want) && (pp[i] in want)) { want[id[i]] = 1; print id[i]; changed = 1 }
      }
    }'
}

stop_stuck() {
  local roots all alive pid i
  roots="$(stuck_pids | tr '\n' ' ')"
  if [ -z "${roots// /}" ]; then say "no stuck install programs"; return 0; fi
  all="$roots $(descendants $roots | tr '\n' ' ')"
  say "stopping: $all"
  kill -TERM $all 2>/dev/null
  alive=""
  for i in 1 2 3 4 5 6 7 8; do
    alive=""
    for pid in $all; do kill -0 "$pid" 2>/dev/null && alive="$alive $pid"; done
    [ -z "$alive" ] && break
    sleep 1
  done
  if [ -n "$alive" ]; then
    kill -KILL $alive 2>/dev/null
    say "forced to stop:$alive"
  fi
}

port_of() {
  local v
  v="$(grep -E '^BOSS_SERVER_PORT=' "$ENV" 2>/dev/null | tail -1 | cut -d= -f2- | tr -d "\"' \r")"
  printf '%s' "${v:-8713}"
}

main() {
  local TS out dropped odd r tok up port NEW_OK

  printf '\nBOSS AI MODEL V2 - fix.sh      Build By @Ali\n'
  say "folder: $P"

  step "1/6" "backup"
  TS="$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$P/backups"
  if tar -czf "$P/backups/fix-before-$TS.tgz" -C "$P" config .env 2>/dev/null \
     || tar -czf "$P/backups/fix-before-$TS.tgz" -C "$P" config 2>/dev/null; then
    chmod 600 "$P/backups/fix-before-$TS.tgz"
    say "saved backups/fix-before-$TS.tgz (config and .env; only you can read it)"
  else
    say "could not make a backup; going on carefully"
  fi

  step "2/6" "repair .env"
  if [ -f "$ENV" ]; then
    out="$(envedit repair)" || die ".env could not be rewritten (is python3 installed?)"
    dropped="$(printf '%s\n' "$out" | sed -n 's/^dropped=//p')"
    odd="$(printf '%s\n' "$out" | sed -n 's/^odd=//p')"
    say "removed $dropped broken line(s) (a loose token, or a placeholder)"
    if [ -n "$odd" ]; then
      say "line(s) $odd are not NAME=value - open .env with nano and fix them"
    else
      say ".env is clean: every line is a comment or NAME=value"
    fi
  else
    say "no .env yet - nothing to repair"
  fi

  step "3/6" "new code"
  update_code
  r=$?
  for f in "$P"/*.sh; do
    if grep -q $'\r' "$f" 2>/dev/null; then sed -i 's/\r$//' "$f"; fi
  done
  chmod +x "$P"/*.sh 2>/dev/null
  if code_is_new; then NEW_OK=yes; else NEW_OK=no; fi

  step "4/6" "stuck installs"
  stop_stuck

  step "5/6" "Hugging Face token"
  tok="$(grep -E '^HF_TOKEN=' "$ENV" 2>/dev/null | tail -1 | cut -d= -f2- | tr -d "\"' \r")"
  case "$tok" in
    hf_?*) say "a token is saved already (check it with:  bash set_token.sh --check)" ;;
    *)
      if [ "$ASK_TOKEN" -eq 1 ] && [ -t 0 ] && [ -f "$P/set_token.sh" ]; then
        printf '  Save your Hugging Face token now? You only need it for LTX-2.5. [y/N] '
        read -r ans
        case "$ans" in
          y|Y|yes|YES) bash "$P/set_token.sh" ;;
          *) say "skipped; later:  bash set_token.sh" ;;
        esac
      else
        say "no token saved (only LTX-2.5 needs one); later:  bash set_token.sh"
      fi
      ;;
  esac

  step "6/6" "restart"
  up="no"
  port="$(port_of)"
  if [ "$RESTART" -eq 1 ]; then
    bash "$P/restart.sh"
    say "waiting for the server on port $port ..."
    for i in $(seq 1 45); do
      if curl -fsS -m 3 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then up="yes"; break; fi
      sleep 2
    done
  else
    say "restart skipped (--no-restart)"
  fi

  printf '\n== Result ==\n'
  say "new code here:   $NEW_OK"
  say "server answers:  $up"
  echo
  if [ "$NEW_OK" = no ]; then
    say "The new code is NOT in this folder. Upload BossAiV2.zip to /workspace (Jupyter) and run  bash fix.sh  again,"
    say "or upload the files to GitHub first. This script never goes back to older code."
  elif [ "$up" = yes ]; then
    say "Next: press Ctrl+F5 in the dashboard, then press Setup video again."
    say "If something is still stuck:  bash diagnose.sh   and paste what it prints."
  elif [ "$RESTART" -eq 1 ]; then
    say "The server did not answer. Look at the errors with:  bash logs.sh --errors   or run:  bash diagnose.sh"
  fi
  [ "$NEW_OK" = yes ] && { [ "$up" = yes ] || [ "$RESTART" -eq 0 ]; }
}

# the whole script is read before it runs, so unpacking a zip over this file cannot break it
main "$@"; exit $?
