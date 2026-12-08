#!/usr/bin/env bash
#  BOSS AI MODEL V8 — stop.sh         Build By Ali Raja
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

brand
# A deliberate stop: the watchdog must not start it again behind your back.
# start.sh (and restart.sh / boot.sh, which call it) clears this.
touch "${HERE}/data/engine.stopped"
if ! pid="$(running_pid)"; then
  info "not running"
  rm -f "$PID_FILE"
  exit 0
fi

info "stopping pid ${pid} (SIGTERM, letting in-flight requests finish)…"
kill -TERM "$pid" 2>/dev/null || true
for i in $(seq 1 30); do
  kill -0 "$pid" 2>/dev/null || { ok "stopped cleanly"; rm -f "$PID_FILE"; exit 0; }
  sleep 0.5
done

warn "still alive after 15s; sending SIGKILL"
kill -KILL "$pid" 2>/dev/null || true
sleep 1
kill -0 "$pid" 2>/dev/null && die "could not stop pid ${pid}"
ok "stopped (forced)"
rm -f "$PID_FILE"
