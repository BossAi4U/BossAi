#!/usr/bin/env bash
#  BOSS AI MODEL V2 — fresh install on a Vast.ai GPU (e.g. RTX 5090)
#
#  Put this folder at /workspace/BossAiModel (persistent), then:
#      cd /workspace/BossAiModel && bash vast_setup.sh
#
#  It installs the OS packages bare CUDA images lack, runs the full installer
#  (Ollama + models + venv + .env with login + engine + Cloudflare tunnel), and
#  prints the Cloudflare URL with the username and password.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# Windows zips can carry CRLF line endings, which break every bash script.
if grep -lq $'\r' ./*.sh 2>/dev/null; then
  echo "· fixing Windows (CRLF) line endings in *.sh"
  sed -i 's/\r$//' ./*.sh
fi

case "$HERE" in
  /workspace/*) ;;
  *) [ -d /workspace ] && echo "! Installing at $HERE — on Vast.ai only /workspace survives a restart. Move it to /workspace/BossAiModel." ;;
esac

if [ "$(id -u)" -eq 0 ] && command -v apt-get >/dev/null 2>&1; then
  need=""
  command -v python3 >/dev/null 2>&1 || need="$need python3"
  python3 -c 'import venv, ensurepip' >/dev/null 2>&1 || need="$need python3-venv python3-pip"
  for t in curl unzip zstd lspci; do command -v "$t" >/dev/null 2>&1 || need="$need $t"; done
  if [ -n "$need" ]; then
    echo "· installing OS packages:$need"
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      python3 python3-venv python3-pip curl unzip zstd pciutils ca-certificates
  fi
  # text to speech for Chat (a basic voice that also speaks Urdu); optional
  if ! command -v espeak-ng >/dev/null 2>&1; then
    echo "· installing espeak-ng (text to speech)"
    { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq espeak-ng; } \
      || echo "! espeak-ng could not be installed — text to speech stays off (the rest is fine)"
  fi
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)"
  echo "· GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
  if [ -n "$DRV" ] && [ "$DRV" -lt 570 ] 2>/dev/null; then
    echo "! Driver $DRV is too old for an RTX 50xx (Blackwell needs 570+). Pick another Vast host."
  fi
fi

chmod +x ./*.sh 2>/dev/null || true
# a watchdog left running would try to start a half-installed engine
bash watchdog.sh stop >/dev/null 2>&1 || true
bash install.sh --yes --no-service "$@"

# speech to text (the mic button). Optional and large (CUDA libraries), so a
# failure here never stops the install; the engine is restarted to pick it up.
if [ -x ./venv/bin/python ] && ! ./venv/bin/python -c 'import faster_whisper' >/dev/null 2>&1; then
  echo "· installing faster-whisper (speech to text) — a few minutes…"
  if ./venv/bin/python -m pip install --quiet faster-whisper; then
    bash restart.sh || true
  else
    echo "! faster-whisper could not be installed — speech to text stays off (the rest is fine)"
  fi
fi

# keep Ollama, the engine and the tunnel alive from now on
bash watchdog.sh start || true

cat <<'EOF'

  ── Vast.ai: start everything automatically after a restart ──
  Instance → Edit → "On-start script", add this one line:
      bash /workspace/BossAiModel/boot.sh >> /workspace/boss-boot.log 2>&1
  (boot.sh also starts the watchdog, which restarts anything that dies.)

  ── A fixed dashboard address instead of the random trycloudflare.com one ──
      bash /workspace/BossAiModel/tunnel.sh set-token <TOKEN> <your.hostname.com>
  See "Fixed Cloudflare address" in README.md. Until then, the current address:
      bash /workspace/BossAiModel/access.sh
EOF
