#!/usr/bin/env bash
#  BOSS AI MODEL V2 — boot.sh         Build By @Ali
#
#  Brings EVERYTHING up, in order, and skips whatever is already running:
#    Ollama  ->  the engine  ->  the Cloudflare tunnel  ->  prints how to log in
#
#  Run it after any restart of the server:      bash boot.sh
#  On Vast.ai, put this in the instance's "On-start script" so it happens by itself:
#      bash /workspace/BossAiModel/boot.sh >> /workspace/boss-boot.log 2>&1
#
#  Never installed here yet (no venv)? Then it runs the full first-time setup
#  (vast_setup.sh) instead, so a fresh box needs nothing but this one command.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
set +e
if [ ! -x "$VPY" ]; then
  brand
  warn "BOSS AI is not installed on this server yet — running the first-time setup (10–20 min)"
  exec bash "${HERE}/vast_setup.sh"
fi
brand

head1 "1/4  Ollama"
bash "${HERE}/ollama.sh" --start-only --no-install 2>&1 | sed -u '1,2d' || true
command -v ollama >/dev/null 2>&1 || warn "Ollama is not installed — run: bash ollama.sh"

head1 "2/4  Engine"
# a newer zip extracted over an old install may need a package it did not have
if ! "$VPY" -c "import pypdf" >/dev/null 2>&1; then
  info "installing new Python packages from requirements.txt…"
  "$VPY" -m pip install -q -r "${HERE}/requirements.txt" >/dev/null 2>&1 \
    || warn "could not install requirements — PDF reading in chat will be off"
fi
bash "${HERE}/start.sh" 2>&1 | sed -u '1,2d'

if [ -f "${HERE}/data/video.ready" ] && [ ! -f "${HERE}/data/comfyui.stopped" ]; then
  head1 "     Video engine"
  bash "${HERE}/video.sh" start 2>&1 | sed -u '1,2d' || true
fi

head1 "3/4  Cloudflare tunnel"
bash "${HERE}/tunnel.sh" start 2>&1

head1 "4/4  Watchdog (restarts anything that dies)"
bash "${HERE}/watchdog.sh" start 2>&1 | sed -u '1,2d'

echo
bash "${HERE}/access.sh" 2>&1 | sed -u '1,2d'
