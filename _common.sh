#!/usr/bin/env bash
#
#  BOSS AI MODEL V2 — shared helpers for the lifecycle scripts
#  Build By @Ali
#
#  Sourced, not executed.

set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"
VENV="${HERE}/venv"
VPY="${VENV}/bin/python"
PID_FILE="${HERE}/data/boss-ai.pid"
LOG_DIR="${HERE}/logs"
APP_LOG="${LOG_DIR}/boss-ai.log"
RUN_LOG="${LOG_DIR}/server.log"

C_B=$'\033[1m'; C_D=$'\033[2m'; C_G=$'\033[32m'; C_Y=$'\033[33m'
C_R=$'\033[31m'; C_C=$'\033[36m'; C_0=$'\033[0m'

mkdir -p "$LOG_DIR" "${HERE}/data"

ok()   { printf '  %s✔%s %s\n' "${C_G}" "${C_0}" "$*"; }
info() { printf '  %s·%s %s\n' "${C_D}" "${C_0}" "$*"; }
warn() { printf '  %s!%s %s\n' "${C_Y}" "${C_0}" "$*"; }
bad()  { printf '  %s✘%s %s\n' "${C_R}" "${C_0}" "$*"; }
head1(){ printf '\n%s%s%s\n' "${C_B}" "$*" "${C_0}"; }

brand() {
  printf '%s' "${C_C}${C_B}"
  printf '  BOSS AI MODEL V2  ·  Build By @Ali\n'
  printf '%s\n' "${C_0}"
}

die() { bad "$*"; exit 1; }

need_venv() {
  [ -x "$VPY" ] || die "no virtual environment found. Run: bash install.sh"
}

load_env() {
  if [ -f "${HERE}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "${HERE}/.env"
    set +a
  fi
  export BOSS_HOME="${BOSS_HOME:-$HERE}"
}

JQ="${HERE}/tools/jq.py"

api_base() {
  load_env
  local host="${BOSS_SERVER_HOST:-}" port="${BOSS_SERVER_PORT:-}"
  if [ -z "$host" ] || [ -z "$port" ]; then
    # read the real values out of the config rather than guessing them
    local vals=""
    if [ -f "$JQ" ] && [ -x "$VPY" ]; then
      vals="$(cd "$HERE" && "$VPY" "$JQ" --config-hostport 2>/dev/null || true)"
    fi
    if [ -n "$vals" ]; then
      host="${host:-$(printf '%s' "$vals" | awk '{print $1}')}"
      port="${port:-$(printf '%s' "$vals" | awk '{print $2}')}"
    fi
  fi
  host="${host:-127.0.0.1}"; port="${port:-8713}"
  # a client cannot connect TO 0.0.0.0; it means "all interfaces" on the listener
  [ "$host" = "0.0.0.0" ] && host="127.0.0.1"
  printf 'http://%s:%s' "$host" "$port"
}

api_key() {
  load_env
  local k="${BOSS_API_KEYS:-}"
  printf '%s' "${k%%,*}"
}

# curl the API with auth. $1 = path, rest = extra curl args
api() {
  local path="$1"; shift
  curl -fsS --max-time "${API_TIMEOUT:-15}" \
    -H "X-API-Key: $(api_key)" \
    "$@" "$(api_base)${path}"
}

# pid_alive <pidfile> <cmdline-pattern>
# A pid file survives a Vast.ai container restart, but the pids do not: after a
# restart the old number often belongs to a DIFFERENT process (ollama, a shell).
# So a live pid only counts if its command line is the program we started.
pid_alive() {
  local file="$1" pat="$2" pid
  [ -f "$file" ] || return 1
  pid="$(cat "$file" 2>/dev/null || true)"
  [ -n "$pid" ] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  if [ -r "/proc/${pid}/cmdline" ]; then
    tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null | grep -q -- "$pat" || return 1
  fi
  printf '%s' "$pid"
}

running_pid() {
  pid_alive "$PID_FILE" "app.main"
}

# fetch_resume <url> <part-file> [exact-size]
# Downloads into <part-file>, continuing what is already there. A connection
# that stalls (under 50 KB/s for 2 minutes) is dropped and opened again where it
# stopped — up to 20 times — so a model download never hangs for ever. Every
# new try resumes from the bytes on disk (curl's own --retry would throw away
# what this try fetched). A refused URL (401/403/404: a token or licence is
# missing) or 416 (the file is already complete) returns at once.
fetch_resume() {
  local url="$1" part="$2" size="${3:-0}" try code rc=1 have
  for try in $(seq 1 20); do
    rc=0
    code="$(curl -fL -C - -s --connect-timeout 30 --speed-limit 51200 --speed-time 120 \
      -w '%{http_code}' ${HF_TOKEN:+-H "Authorization: Bearer ${HF_TOKEN}"} \
      -o "$part" "$url")" || rc=$?
    [ "$rc" -eq 0 ] && return 0
    have="$(stat -c %s "$part" 2>/dev/null || echo 0)"
    [ "$size" -gt 0 ] && [ "$have" -eq "$size" ] && return 0
    case "$code" in 401|403|404|416) return "$rc" ;; esac
    [ "$try" -lt 20 ] && sleep 5
  done
  return "$rc"
}

# git_net <git args…>
# git that cannot hang: a transfer slower than 1 KB/s for 60 s is dropped with an
# error instead of being waited for for ever. The setup then says what failed, and
# pressing it again carries on from what is already there.
git_net() {
  git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 "$@"
}

# git_clone <url> <dest>
# A shallow clone, tried up to 4 times when it stalls or fails.
git_clone() {
  local url="$1" dest="$2" try
  for try in 1 2 3 4; do
    rm -rf "$dest"
    git_net clone --depth 1 "$url" "$dest" && return 0
    [ "$try" -lt 4 ] && sleep 5
  done
  return 1
}

# with_heartbeat <pct> <text> <command…>
# Runs a long, quiet command (pip prints nothing for the minutes it takes to
# fetch PyTorch) and keeps the dashboard's progress line moving meanwhile —
# "installing PyTorch … — 4 min so far" — so a slow step does not look stuck.
# Returns the command's exit code.
with_heartbeat() {
  local pct="$1" text="$2" pid n=0 start=$SECONDS
  shift 2
  "$@" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    [ $((n % 5)) -eq 0 ] && printf '@@ %s %s — %s min so far\n' "$pct" "$text" "$(( (SECONDS - start) / 60 ))"
    n=$((n + 1))
    sleep 2
  done
  wait "$pid"
}

json_get() {
  # json_get <json> <python-expression using d>   — no jq dependency.
  # Prints nothing on any error: a status script must not crash over one field.
  [ -f "$JQ" ] || return 0
  "$VPY" "$JQ" "$1" "$2" 2>/dev/null || true
}
