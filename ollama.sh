#!/usr/bin/env bash
#  BOSS AI MODEL V2 — ollama.sh       Build By @Ali
#
#  Installs Ollama if it is missing, starts it if it is not running, and pulls
#  the models this engine needs. Safe to run repeatedly: every step checks first.
#
#  Usage:
#    bash ollama.sh                    install + start + pull the default models
#    bash ollama.sh --start-only       install if missing + start; pull nothing
#    bash ollama.sh --no-install       never install Ollama, only start/pull
#    bash ollama.sh --models "a,b,c"   pull exactly these instead of the defaults
#    bash ollama.sh --no-models        skip pulling
#    bash ollama.sh --list             show which models would be pulled, do nothing
#
#  Default models are chosen from your GPU's VRAM. Override with the BOSS_MODELS
#  variable in .env (comma-separated) or --models.
#
#  Models are stored in data/ollama-models inside this directory (the persistent
#  /workspace volume on Vast.ai) unless OLLAMA_MODELS says otherwise or you
#  already have models in ~/.ollama.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

DO_INSTALL=1; DO_PULL=1; LIST_ONLY=0; MODELS_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --start-only) DO_PULL=0 ;;
    --no-install) DO_INSTALL=0 ;;
    --no-models)  DO_PULL=0 ;;
    --models)     shift; MODELS_ARG="${1:-}" ;;
    --list)       LIST_ONLY=1 ;;
    -h|--help)    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^#  \{0,1\}//'; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
  shift
done

load_env
OLLAMA_ADDR="${OLLAMA_HOST:-127.0.0.1:11434}"
case "$OLLAMA_ADDR" in http*) OLLAMA_URL="$OLLAMA_ADDR" ;; *) OLLAMA_URL="http://${OLLAMA_ADDR}" ;; esac
OLLAMA_PID_FILE="${HERE}/data/ollama.pid"
OLLAMA_LOG="${LOG_DIR}/ollama.log"

ollama_up() { curl -fsS --max-time 3 "${OLLAMA_URL}/api/version" >/dev/null 2>&1; }

# ── which models ─────────────────────────────────────────────────────────────
vram_mb() {
  command -v nvidia-smi >/dev/null 2>&1 || { echo 0; return; }
  nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' | grep -E '^[0-9]+$' || echo 0
}

default_models() {
  # Roles the router uses: classifier (<=5B), general (6-16B), synthesizer (8-35B),
  # coding + a code reviewer of a DIFFERENT family, reasoning, vision, embeddings.
  local v; v="$(vram_mb)"
  # A 32B model (~20 GB) only leaves room for its context on a 32 GB card (5090);
  # a 24 GB card (4090, RTX PRO 4000) gets the 14B set.
  if   [ "$v" -ge 30000 ]; then
    echo "qwen3:32b qwen3:8b qwen3:4b qwen2.5-coder:14b deepseek-r1:14b qwen2.5vl:7b nomic-embed-text"
  elif [ "$v" -ge 20000 ]; then
    echo "qwen3:14b qwen3:4b qwen2.5-coder:14b deepseek-r1:14b nomic-embed-text"
  elif [ "$v" -ge 12000 ]; then
    echo "qwen3:14b qwen3:4b qwen2.5-coder:7b deepseek-r1:8b nomic-embed-text"
  elif [ "$v" -ge 6000 ]; then
    echo "qwen3:8b qwen3:4b qwen2.5-coder:7b nomic-embed-text"
  else
    echo "qwen3:4b nomic-embed-text"
  fi
}

MODEL_LIST="${MODELS_ARG:-${BOSS_MODELS:-}}"
MODEL_LIST="$(printf '%s' "$MODEL_LIST" | tr ',' ' ')"
[ -n "${MODEL_LIST// /}" ] || MODEL_LIST="$(default_models)"

if [ "$LIST_ONLY" -eq 1 ]; then
  info "GPU VRAM: $(vram_mb) MiB"
  for m in $MODEL_LIST; do printf '    %s\n' "$m"; done
  exit 0
fi

brand

# ── install ──────────────────────────────────────────────────────────────────
if ! command -v ollama >/dev/null 2>&1; then
  if [ "$DO_INSTALL" -eq 0 ]; then
    warn "ollama is not installed and --no-install was given"; exit 1
  fi
  info "Ollama is not installed — installing it from ollama.com (a few minutes)…"
  if [ "$(id -u)" -ne 0 ] && ! command -v sudo >/dev/null 2>&1; then
    die "installing Ollama needs root. Install it yourself (https://ollama.com/download), then re-run."
  fi
  # The official installer. It also tries to create a systemd unit, which is
  # impossible inside a container; that warning is harmless.
  # Bare CUDA images (common on Vast.ai) lack the tools the official installer
  # uses to unpack and detect the GPU. Add them when we can (root + apt).
  if [ "$(id -u)" -eq 0 ] && command -v apt-get >/dev/null 2>&1; then
    missing=""
    for t in zstd tar curl lspci; do command -v "$t" >/dev/null 2>&1 || missing="$missing $t"; done
    if [ -n "$missing" ]; then
      info "installing installer prerequisites:${missing}"
      apt-get update -qq >>"${LOG_DIR}/ollama-install.log" 2>&1 || true
      DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd tar curl pciutils ca-certificates \
        >>"${LOG_DIR}/ollama-install.log" 2>&1 || warn "could not apt-get install:${missing}"
    fi
  fi
  curl -fsSL --connect-timeout 30 --max-time 180 --retry 3 --retry-delay 3 \
    https://ollama.com/install.sh -o "${HERE}/data/ollama-install.sh" \
    || die "could not download the Ollama installer (is the internet reachable?)"
  if ! sh "${HERE}/data/ollama-install.sh" >>"${LOG_DIR}/ollama-install.log" 2>&1; then
    tail -15 "${LOG_DIR}/ollama-install.log" | sed 's/^/    /'
    die "the Ollama installer failed — see ${LOG_DIR}/ollama-install.log"
  fi
  command -v ollama >/dev/null 2>&1 || die "Ollama installed but is not on PATH"
  ok "Ollama installed: $(ollama --version 2>&1 | tail -1)"
else
  ok "Ollama present: $(ollama --version 2>&1 | tail -1)"
fi

# ── where models live ────────────────────────────────────────────────────────
if [ -z "${OLLAMA_MODELS:-}" ]; then
  if [ -d "${HERE}/data/ollama-models" ]; then
    export OLLAMA_MODELS="${HERE}/data/ollama-models"   # chosen on an earlier run
  elif [ -d "${HOME}/.ollama/models/blobs" ] && [ -n "$(ls -A "${HOME}/.ollama/models/blobs" 2>/dev/null)" ]; then
    :  # the user already has models in the default place; leave it alone
  elif [ -d /usr/share/ollama/.ollama/models/blobs ] && [ -n "$(ls -A /usr/share/ollama/.ollama/models/blobs 2>/dev/null)" ]; then
    :
  else
    export OLLAMA_MODELS="${HERE}/data/ollama-models"
    mkdir -p "$OLLAMA_MODELS"
    # remember it, so a later boot uses the same folder
    if [ -f "${HERE}/.env" ] && ! grep -q '^OLLAMA_MODELS=' "${HERE}/.env"; then
      printf '\n# where Ollama keeps its models (persistent volume)\nOLLAMA_MODELS=%s\n' "$OLLAMA_MODELS" >> "${HERE}/.env"
    fi
  fi
fi

# ── start ────────────────────────────────────────────────────────────────────
if ollama_up; then
  ok "Ollama is already running at ${OLLAMA_URL}"
else
  info "starting Ollama…"
  : "${OLLAMA_KEEP_ALIVE:=30m}"; export OLLAMA_KEEP_ALIVE
  # Ollama's default context is 4k tokens: a file attached in chat would be cut
  # off silently. 16k fits a ~40k-character file plus the question.
  : "${OLLAMA_CONTEXT_LENGTH:=16384}"; export OLLAMA_CONTEXT_LENGTH
  nohup ollama serve >>"$OLLAMA_LOG" 2>&1 &
  echo $! > "$OLLAMA_PID_FILE"
  for _ in $(seq 1 60); do
    ollama_up && break
    kill -0 "$(cat "$OLLAMA_PID_FILE")" 2>/dev/null || { tail -20 "$OLLAMA_LOG" | sed 's/^/    /'; die "ollama serve exited — see ${OLLAMA_LOG}"; }
    sleep 1
  done
  ollama_up || die "Ollama did not answer within 60s — see ${OLLAMA_LOG}"
  ok "Ollama started (pid $(cat "$OLLAMA_PID_FILE")) at ${OLLAMA_URL}"
fi
export OLLAMA_HOST="${OLLAMA_URL#http://}"

# ── pull ─────────────────────────────────────────────────────────────────────
[ "$DO_PULL" -eq 1 ] || exit 0

AVAIL_GB="$(df -P "$HERE" 2>/dev/null | awk 'NR==2{printf "%d", $4/1048576}')"
info "GPU VRAM $(vram_mb) MiB · ${AVAIL_GB:-?} GB free · models: ${MODEL_LIST}"

# Download size of a model from the Ollama registry, in whole GB (rounded up);
# prints nothing when it cannot be read (then the pull is simply attempted).
model_size_gb() {
  local name="${1%%:*}" tag="${1#*:}"
  [ "$tag" = "$1" ] && tag="latest"
  case "$name" in */*) ;; *) name="library/${name}" ;; esac
  curl -fsS --max-time 10 -H 'Accept: application/vnd.docker.distribution.manifest.v2+json' \
    "https://registry.ollama.ai/v2/${name}/manifests/${tag}" 2>/dev/null \
  | python3 -c 'import sys,json,math
d=json.load(sys.stdin); print(math.ceil(sum(l.get("size",0) for l in d.get("layers",[]))/1e9))' 2>/dev/null || true
}
DISK_RESERVE_GB="${BOSS_DISK_RESERVE_GB:-8}"   # kept free for the Python venv, logs and outputs

FAILED=()
SKIPPED=()
for m in $MODEL_LIST; do
  if ollama show "$m" >/dev/null 2>&1; then
    ok "${m} — already installed"; continue
  fi
  free_gb="$(df -P "${OLLAMA_MODELS:-$HERE}" 2>/dev/null | awk 'NR==2{printf "%d", $4/1048576}')"
  need_gb="$(model_size_gb "$m")"
  if [ -n "$need_gb" ] && [ -n "$free_gb" ] && [ $((need_gb + DISK_RESERVE_GB)) -gt "$free_gb" ]; then
    warn "${m} needs ~${need_gb} GB but only ${free_gb} GB is free (keeping ${DISK_RESERVE_GB} GB spare) — skipped"
    SKIPPED+=("$m"); continue
  fi
  info "pulling ${m}${need_gb:+ (~${need_gb} GB)} …"
  done_ok=0
  for attempt in 1 2 3; do
    if ollama pull "$m"; then done_ok=1; break; fi
    warn "pull of ${m} failed (attempt ${attempt}/3); retrying in 5s"; sleep 5
  done
  if [ "$done_ok" -eq 1 ]; then ok "${m} — ready"; else bad "${m} — could not be pulled"; FAILED+=("$m"); fi
done

if [ ${#SKIPPED[@]} -gt 0 ]; then
  warn "not enough disk for: ${SKIPPED[*]} — rent a Vast instance with a bigger disk, or pull smaller ones from the dashboard"
fi
if [ ${#FAILED[@]} -gt 0 ]; then
  warn "these models were not pulled: ${FAILED[*]}"
  info "the engine still works with the models it has; retry with: bash ollama.sh"
  exit 2
fi
ok "all models ready"
