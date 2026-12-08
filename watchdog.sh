#!/usr/bin/env bash
#  BOSS AI MODEL V2 — watchdog.sh     Build By @Ali
#
#  Keeps Ollama, the engine and the Cloudflare tunnel running. Every 60 s it
#  checks all three and starts whatever has died; an engine that is alive but
#  stops answering /health three checks in a row is restarted.
#
#  A part you stopped on purpose (bash stop.sh / bash tunnel.sh stop) is left
#  alone until you start it again.
#
#  Usage: bash watchdog.sh [start|stop|status|run]
#    start   run it in the background (boot.sh and vast_setup.sh do this)
#    stop    stop the watchdog itself (Ollama/engine/tunnel keep running)
#    status  is it running, plus its last log lines
#    run     run in the foreground (what `start` launches)
#  Log: logs/watchdog.log    Interval: BOSS_WATCHDOG_INTERVAL_S in .env (default 60)
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

WD_PID="${HERE}/data/watchdog.pid"
WD_LOG="${LOG_DIR}/watchdog.log"

wlog() { printf '%s %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >> "$WD_LOG"; }

rotate_log() {
  local sz
  sz="$(stat -c %s "$WD_LOG" 2>/dev/null || echo 0)"
  if [ "${sz:-0}" -gt 5242880 ]; then mv -f "$WD_LOG" "${WD_LOG}.1"; fi
}

ollama_url() {
  local u="${OLLAMA_HOST:-127.0.0.1:11434}"
  case "$u" in http*) printf '%s' "$u" ;; *) printf 'http://%s' "$u" ;; esac
}

check_once() {
  load_env

  # 1. Ollama — only if it is installed here (you may run your own elsewhere)
  if command -v ollama >/dev/null 2>&1 \
     && ! curl -fsS --max-time 5 "$(ollama_url)/api/version" >/dev/null 2>&1; then
    wlog "ollama is not answering — starting it"
    bash "${HERE}/ollama.sh" --start-only --no-install >> "$WD_LOG" 2>&1 \
      && wlog "ollama started" || wlog "ollama could not be started (see logs/ollama.log)"
  fi

  # 2. Engine
  if [ -f "${HERE}/data/engine.stopped" ]; then
    :   # stopped on purpose
  elif ! running_pid >/dev/null; then
    wlog "engine is not running — starting it"
    if bash "${HERE}/start.sh" >> "$WD_LOG" 2>&1; then wlog "engine started"; HEALTH_FAILS=0
    else wlog "engine failed to start (see logs/server.log)"; fi
  elif ! curl -fsS --max-time 15 "$(api_base)/health" >/dev/null 2>&1; then
    HEALTH_FAILS=$((HEALTH_FAILS + 1))
    wlog "engine is alive but /health did not answer (${HEALTH_FAILS}/3)"
    if [ "$HEALTH_FAILS" -ge 3 ]; then
      wlog "engine looks hung — restarting it"
      bash "${HERE}/restart.sh" >> "$WD_LOG" 2>&1 && wlog "engine restarted" || wlog "restart failed"
      HEALTH_FAILS=0
    fi
  else
    HEALTH_FAILS=0
  fi

  # 3. Video engine (hidden ComfyUI) — only once it was set up, and not if you
  #    switched it off in the dashboard
  #    A start can take up to 3 minutes; after a failed one, wait 10 minutes
  #    before trying again so a broken engine cannot stall the other checks.
  #    With several GPUs there is one engine per card; "video.sh alive" checks
  #    them all and "ensure" starts only the ones that are down.
  local vfail="${HERE}/data/comfyui.lastfail"
  if [ -f "${HERE}/data/video.ready" ] && [ ! -f "${HERE}/data/comfyui.stopped" ] \
     && ! bash "${HERE}/video.sh" alive >/dev/null 2>&1 \
     && { [ ! -f "$vfail" ] || [ $(( $(date +%s) - $(stat -c %Y "$vfail" 2>/dev/null || echo 0) )) -gt 600 ]; }; then
    wlog "video engine is not running — starting it"
    if bash "${HERE}/video.sh" ensure >> "$WD_LOG" 2>&1; then
      rm -f "$vfail"; wlog "video engine started"
    else
      touch "$vfail"; wlog "video engine failed to start (see logs/comfyui.log) — next try in 10 min"
    fi
  fi

  # 4. Cloudflare tunnel
  if [ ! -f "${HERE}/data/tunnel.stopped" ] \
     && ! pid_alive "${HERE}/data/cloudflared.pid" "cloudflared" >/dev/null; then
    wlog "tunnel is not running — starting it"
    if bash "${HERE}/tunnel.sh" start >> "$WD_LOG" 2>&1; then
      [ -f "${HERE}/data/tunnel.url" ] && wlog "dashboard address: $(cat "${HERE}/data/tunnel.url")/dashboard"
    else
      wlog "tunnel failed to start (see logs/cloudflared.log)"
    fi
  fi
}

run_loop() {
  # one watchdog only
  if other="$(pid_alive "$WD_PID" "watchdog.sh run")" && [ "$other" != "$$" ]; then
    echo "watchdog already running (pid ${other})"; exit 0
  fi
  echo $$ > "$WD_PID"
  set +e          # one failed check must never kill the watchdog
  trap 'wlog "watchdog stopped"; rm -f "$WD_PID"; exit 0' TERM INT
  local interval="${BOSS_WATCHDOG_INTERVAL_S:-60}"
  HEALTH_FAILS=0
  wlog "watchdog started (pid $$, checking every ${interval}s)"
  while :; do
    rotate_log
    check_once
    sleep "$interval" &
    wait $!         # lets TERM interrupt the sleep at once
  done
}

case "${1:-start}" in
  run)
    run_loop ;;
  start)
    brand
    if pid="$(pid_alive "$WD_PID" "watchdog.sh run")"; then ok "watchdog already running (pid ${pid})"; exit 0; fi
    nohup bash "${HERE}/watchdog.sh" run >/dev/null 2>&1 &
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      pid_alive "$WD_PID" "watchdog.sh run" >/dev/null && break
      sleep 0.5
    done
    if pid="$(pid_alive "$WD_PID" "watchdog.sh run")"; then
      ok "watchdog running (pid ${pid}) — it restarts Ollama, the engine and the tunnel if they die"
      info "log: logs/watchdog.log"
    else
      die "the watchdog did not start — try: bash watchdog.sh run"
    fi ;;
  stop)
    brand
    if pid="$(pid_alive "$WD_PID" "watchdog.sh run")"; then kill "$pid" 2>/dev/null; ok "watchdog stopped"
    else info "watchdog not running"; fi
    rm -f "$WD_PID" ;;
  status)
    brand
    if pid="$(pid_alive "$WD_PID" "watchdog.sh run")"; then ok "watchdog running (pid ${pid})"
    else warn "watchdog not running — start it with: bash watchdog.sh start"; fi
    [ -f "$WD_LOG" ] && { printf '\n  last events:\n'; tail -10 "$WD_LOG" | sed 's/^/    /'; } || true ;;
  *) die "usage: bash watchdog.sh [start|stop|status|run]" ;;
esac
