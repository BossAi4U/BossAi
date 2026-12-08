#!/usr/bin/env bash
#  BOSS AI MODEL V8 — restart.sh      Build By Ali Raja
#  Restarts the engine, makes sure the Cloudflare tunnel is up, and prints the
#  dashboard address — so you never have to hunt for the URL after an update.
#  Usage: bash restart.sh [--new-url]   (--new-url also restarts the tunnel)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW_URL=0
[ "${1:-}" = "--new-url" ] && { NEW_URL=1; shift; }
bash "${HERE}/stop.sh"
sleep 1
bash "${HERE}/start.sh" "$@" || exit $?

# The engine restart does not touch the tunnel: a running tunnel keeps the SAME
# address. Start it if it is down (e.g. after the machine rebooted), unless you
# stopped it on purpose with: bash tunnel.sh stop
if [ "$NEW_URL" -eq 1 ]; then
  rm -f "${HERE}/data/tunnel.stopped"
  bash "${HERE}/tunnel.sh" restart || true
elif [ ! -f "${HERE}/data/tunnel.stopped" ]; then
  bash "${HERE}/tunnel.sh" start || true
fi
bash "${HERE}/access.sh"
