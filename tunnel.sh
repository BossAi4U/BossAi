#!/usr/bin/env bash
#  BOSS AI MODEL V8 — tunnel.sh       Build By Ali Raja
#
#  Opens a public https:// address (Cloudflare) in front of the dashboard so you
#  can manage the server from anywhere. The dashboard itself is protected by the
#  username + password from .env — see: bash access.sh
#
#  Usage:  bash tunnel.sh [start|stop|restart|status|url]
#
#  Default is a free "quick tunnel" (no Cloudflare account). Its address is
#  random and CHANGES every time the tunnel restarts; `bash access.sh` always
#  shows the current one. For a permanent address, create a tunnel in Cloudflare
#  Zero Trust (service: http://localhost:8713) and put its token in .env as
#  CF_TUNNEL_TOKEN=... — then this script runs that instead.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_env

BIN="${HERE}/tools/cloudflared"
CF_LOG="${LOG_DIR}/cloudflared.log"
CF_PID="${HERE}/data/cloudflared.pid"
CF_URL="${HERE}/data/tunnel.url"
BASE="$(api_base)"

cf_running() { pid_alive "$CF_PID" "cloudflared" >/dev/null; }

install_bin() {
  [ -x "$BIN" ] && return 0
  local arch; case "$(uname -m)" in x86_64|amd64) arch=amd64 ;; aarch64|arm64) arch=arm64 ;; *) die "unsupported CPU: $(uname -m)" ;; esac
  info "downloading cloudflared (${arch})…"
  curl -fsSL -o "${BIN}.part" "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${arch}" \
    || die "could not download cloudflared from github.com"
  mv "${BIN}.part" "$BIN"; chmod +x "$BIN"
  ok "cloudflared installed: $("$BIN" --version 2>&1 | head -1)"
}

log_url() { grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$CF_LOG" 2>/dev/null | grep -v '^https://api\.' | head -1 || true; }

start() {
  if cf_running; then
    if [ -f "$CF_URL" ] || [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
      ok "tunnel already running"; [ -f "$CF_URL" ] && info "$(cat "$CF_URL")/dashboard"; return 0
    fi
    # a quick tunnel that got its address late (after an earlier 45 s timeout)
    local late; late="$(log_url)"
    if [ -n "$late" ]; then echo "$late" > "$CF_URL"; ok "tunnel open: ${late}/dashboard"; return 0; fi
    warn "a tunnel process is running but has no address — restarting it"
    kill "$(cat "$CF_PID")" 2>/dev/null || true; sleep 2; rm -f "$CF_PID"
  fi
  curl -fsS --max-time 3 "${BASE}/health" >/dev/null 2>&1 \
    || warn "the engine is not answering at ${BASE} — start it with: bash start.sh (the tunnel will open anyway)"
  mkdir -p "${HERE}/tools"; install_bin
  : > "$CF_LOG"; rm -f "$CF_URL" "${HERE}/data/tunnel.stopped"
  if [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
    nohup "$BIN" tunnel --no-autoupdate --protocol http2 run --token "$CF_TUNNEL_TOKEN" >>"$CF_LOG" 2>&1 &
    echo $! > "$CF_PID"
    sleep 4
    cf_running || { tail -10 "$CF_LOG" | sed 's/^/    /'; die "the named tunnel exited — check CF_TUNNEL_TOKEN"; }
    if [ -n "${CF_TUNNEL_HOSTNAME:-}" ]; then
      echo "https://${CF_TUNNEL_HOSTNAME}" > "$CF_URL"
      ok "fixed Cloudflare address: https://${CF_TUNNEL_HOSTNAME}/dashboard"
    else
      ok "named Cloudflare tunnel running — use the hostname you configured in Cloudflare"
    fi
    return 0
  fi
  # Try http2 first (UDP/QUIC is often blocked inside containers), then QUIC.
  # Cloudflare rate-limits free quick tunnels (HTTP 429) after many restarts in
  # a short time — then wait and try again instead of giving up at once.
  local u="" try proto
  for try in 1 2 3 4; do
    case "$try" in 1|3) proto=http2 ;; *) proto=quic ;; esac
    info "opening a Cloudflare quick tunnel (try ${try}/4, ${proto})…"
    printf '\n--- try %s (%s) %s ---\n' "$try" "$proto" "$(date '+%H:%M:%S')" >> "$CF_LOG"
    nohup "$BIN" tunnel --no-autoupdate --protocol "$proto" --url "$BASE" >>"$CF_LOG" 2>&1 &
    echo $! > "$CF_PID"
    for _ in $(seq 1 60); do
      cf_running || break
      u="$(log_url)"
      [ -n "$u" ] && break
      sleep 1
    done
    [ -n "$u" ] && break
    kill "$(cat "$CF_PID" 2>/dev/null)" 2>/dev/null || true; rm -f "$CF_PID"; sleep 1
    if grep -qiE '429|too many requests|1015' "$CF_LOG"; then
      warn "Cloudflare says: too many new tunnels from this server — waiting 60 s"; sleep 60
    else
      sleep 5
    fi
  done
  if [ -z "$u" ]; then
    tail -15 "$CF_LOG" | sed 's/^/    /'
    die "no public address after 4 tries — see ${CF_LOG}"
  fi
  echo "$u" > "$CF_URL"
  ok "tunnel open: ${u}/dashboard"
}

stop() {
  if cf_running; then kill "$(cat "$CF_PID")" 2>/dev/null || true; ok "tunnel stopped"; else info "tunnel not running"; fi
  rm -f "$CF_PID" "$CF_URL"
}

# bash tunnel.sh set-token <token or the whole "cloudflared service install ..." line> <hostname>
# Switches from the random trycloudflare.com address to your own fixed one.
set_token() {
  local raw="${1:-}" host="${2:-}" tok envf="${HERE}/.env" tmp
  # Cloudflare shows the token inside a command; accept that whole line too
  tok="$(printf '%s' "$raw" | grep -oE 'eyJ[A-Za-z0-9+/=_-]{40,}' | head -1 || true)"
  [ -n "$tok" ] || tok="$raw"
  printf '%s' "$tok" | grep -qE '^[A-Za-z0-9+/=_-]{40,}$' \
    || die "that does not look like a Cloudflare tunnel token. Usage: bash tunnel.sh set-token <TOKEN> <your.hostname.com>"
  host="${host#http://}"; host="${host#https://}"; host="${host%%/*}"
  [ -n "$host" ] || warn "no hostname given — the tunnel will run, but access.sh cannot print your address"
  [ -f "$envf" ] || die ".env not found — run the installer first"
  tmp="$(mktemp)"
  grep -v -E '^(CF_TUNNEL_TOKEN|CF_TUNNEL_HOSTNAME)=' "$envf" > "$tmp" || true
  printf 'CF_TUNNEL_TOKEN=%s\n' "$tok" >> "$tmp"
  [ -n "$host" ] && printf 'CF_TUNNEL_HOSTNAME=%s\n' "$host" >> "$tmp"
  cat "$tmp" > "$envf"; rm -f "$tmp"; chmod 600 "$envf"
  ok "saved the tunnel token${host:+ and hostname ${host}} in .env (chmod 600)"
  export CF_TUNNEL_TOKEN="$tok" CF_TUNNEL_HOSTNAME="$host"
  stop; sleep 1; start
}

# Forget the token and go back to the free random address.
clear_token() {
  local envf="${HERE}/.env" tmp
  [ -f "$envf" ] || die ".env not found"
  tmp="$(mktemp)"
  grep -v -E '^(CF_TUNNEL_TOKEN|CF_TUNNEL_HOSTNAME)=' "$envf" > "$tmp" || true
  cat "$tmp" > "$envf"; rm -f "$tmp"; chmod 600 "$envf"
  unset CF_TUNNEL_TOKEN CF_TUNNEL_HOSTNAME
  ok "token removed — back to the free random address"
  stop; sleep 1; start
}

case "${1:-start}" in
  start)   start ;;
  stop)    stop; touch "${HERE}/data/tunnel.stopped" ;;   # the watchdog leaves it stopped
  restart) stop; sleep 1; start ;;
  status)  if cf_running; then ok "running"; [ -f "$CF_URL" ] && cat "$CF_URL"; else info "not running"; fi ;;
  url)     [ -f "$CF_URL" ] && cat "$CF_URL" ;;
  set-token)   shift; set_token "${1:-}" "${2:-}" ;;
  clear-token) clear_token ;;
  *) die "usage: bash tunnel.sh [start|stop|restart|status|url|set-token TOKEN HOSTNAME|clear-token]" ;;
esac
