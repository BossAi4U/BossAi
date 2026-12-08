#!/usr/bin/env bash
#
#  BOSS AI MODEL V8 — shared helpers for the lifecycle scripts
#  Build By Ali Raja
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
  printf '  BOSS AI MODEL V8  ·  Build By Ali Raja\n'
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

json_get() {
  # json_get <json> <python-expression using d>   — no jq dependency.
  # Prints nothing on any error: a status script must not crash over one field.
  [ -f "$JQ" ] || return 0
  "$VPY" "$JQ" "$1" "$2" 2>/dev/null || true
}
