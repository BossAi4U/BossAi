#!/usr/bin/env bash
#  BOSS AI MODEL V8 — start.sh        Build By Ali Raja
#  Usage: bash start.sh [--foreground]
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

FG=0
[ "${1:-}" = "--foreground" ] && FG=1

brand
need_venv
load_env
rm -f "${HERE}/data/engine.stopped"   # you asked for it to run: the watchdog may keep it up

if pid="$(running_pid)"; then
  warn "already running (pid ${pid})"
  info "use: bash restart.sh   or   bash status.sh"
  exit 0
fi

BASE="$(api_base)"
PORT="${BASE##*:}"

# Is the port free? `ss` is absent on plenty of containers, and a check that
# silently does nothing is worse than no check: the start below would fail to
# bind, exit, and then a STRANGER already on the port would answer /health and
# be reported as "started". So bind-test it with Python, which is always here.
PORT_HOLDER="$("$VPY" - "$PORT" <<'PY' 2>/dev/null || true
import socket, sys
p = int(sys.argv[1])
for host in ("127.0.0.1", "0.0.0.0"):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind((host, p))
    except OSError:
        print("in-use")
        sys.exit(0)
    finally:
        s.close()
PY
)"
if [ "$PORT_HOLDER" = "in-use" ]; then
  bad "port ${PORT} is already in use, and it is not an engine this script is tracking"
  WHO="$(curl -fsS --max-time 3 "${BASE}/health" 2>/dev/null || true)"
  if [ -n "$WHO" ]; then
    OTHER_PID="$(json_get "$WHO" 'd.get("pid")')"
    OTHER_VER="$(json_get "$WHO" 'd.get("version")')"
    if [ -n "$OTHER_PID" ] && [ "$OTHER_PID" != "None" ]; then
      info "another BOSS AI engine (pid ${OTHER_PID}, version ${OTHER_VER:-?}) is answering there"
      info "it was not started from this directory, so its API key is probably different"
      info "stop it with: kill ${OTHER_PID}      then: bash start.sh"
    else
      info "something is answering on ${BASE}, but it is not this engine"
    fi
  else
    info "something holds the port but does not answer /health — another service of yours?"
  fi
  printf '\n  %sNothing was started, and nothing of yours was touched.%s\n' "${C_D}" "${C_0}"
  printf '  %sTo run alongside it, set BOSS_SERVER_PORT in .env to a free port.%s\n\n' "${C_D}" "${C_0}"
  exit 1
fi

if [ "$FG" -eq 1 ]; then
  info "starting in the foreground (Ctrl-C to stop)"
  # Run through app.main's own __main__ block: it calls uvicorn.run with
  # log_config=None so our JSON logging and redaction filter stay in place.
  # The uvicorn CLI has no equivalent flag.
  cd "$HERE" && exec "$VPY" -m app.main
fi

info "starting…"
cd "$HERE"
nohup "$VPY" -m app.main >> "$RUN_LOG" 2>&1 &
echo $! > "$PID_FILE"
NEW_PID="$(cat "$PID_FILE")"

# wait for it to actually answer, rather than claiming success on a pid
for i in $(seq 1 40); do
  # Liveness FIRST. If our child died, a 200 from the port belongs to somebody
  # else, and crediting it would be a lie.
  if ! kill -0 "$NEW_PID" 2>/dev/null; then
    bad "the process exited during startup"
    printf '\n%sLast 25 lines of %s:%s\n' "${C_B}" "$RUN_LOG" "${C_0}"
    tail -25 "$RUN_LOG" | sed 's/^/    /'
    rm -f "$PID_FILE"
    exit 1
  fi
  if H="$(curl -fsS --max-time 2 "${BASE}/health" 2>/dev/null)"; then
    # and confirm the engine answering is the one we just started
    GOT_PID="$(json_get "$H" 'd.get("pid")')"
    if [ -n "$GOT_PID" ] && [ "$GOT_PID" != "None" ] && [ "$GOT_PID" != "$NEW_PID" ]; then
      bad "${BASE} is answered by pid ${GOT_PID}, not the ${NEW_PID} we started"
      info "another engine is on that port; this one did not get it"
      kill "$NEW_PID" 2>/dev/null || true
      rm -f "$PID_FILE"
      exit 1
    fi
    ok "started (pid ${NEW_PID}) and answering at ${BASE}"
    ST="$(json_get "$H" 'd.get("status")')"
    [ "$ST" = "ok" ] && ok "health: ok" || warn "health: ${ST:-unknown} — run: bash healthcheck.sh"
    info "logs: bash logs.sh -f"
    exit 0
  fi
  sleep 0.5
done

bad "started (pid ${NEW_PID}) but it is not answering on ${BASE} after 20s"
tail -20 "$RUN_LOG" | sed 's/^/    /'
exit 1
