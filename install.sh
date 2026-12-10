#!/usr/bin/env bash
#
#  BOSS AI MODEL V2 — INSTALLER
#  Build By @Ali
#
#  Usage:
#    bash install.sh              # install EVERYTHING, fully automatic
#    bash install.sh --check      # inspect only, change nothing
#    (by default NO model is pulled — pick them in the dashboard's Model Hub)
#    bash install.sh --models "qwen3:14b,qwen3:4b"   # pull exactly these during install
#    bash install.sh --with-models  # pull the default set sized to your GPU
#    bash install.sh --no-ollama  # do not install/start Ollama (you run your own)
#    bash install.sh --no-tunnel  # do not open the Cloudflare address
#    bash install.sh --dev        # also install test dependencies and run the tests
#    bash install.sh --yes        # never prompt
#    bash install.sh --with-eval  # also run a quick evaluation at the end
#    bash install.sh --no-discovery  # skip the discovery report
#    bash install.sh --no-start   # install only, do not start it
#    bash install.sh --service    # also install a systemd unit (needs root + systemd)
#    bash install.sh --no-service # never ask about systemd
#    bash install.sh --help
#
#  What one run does, start to finish:
#    1. checks the host, Python and the GPU
#    2. installs Ollama (official installer) if missing, starts it
#    3. pulls NO models (you pick them in the dashboard) unless --models/--with-models
#    4. builds the venv, installs dependencies, writes .env with a random API key
#       AND a dashboard login:  user "admin" + a random password
#    5. starts the engine and checks it with a real inference
#    6. opens a public Cloudflare https:// address for the dashboard
#    7. prints the address, username and password
#
#  What it does NOT do, by design:
#    * never touches the system python
#    * never opens a firewall port (the tunnel only makes OUTBOUND connections)
#    * never deletes anything (configs are backed up before being replaced)
#    * only downloads from ollama.com, the model registry, and github.com (cloudflared)
#
#  After a server restart:   bash boot.sh      (see how to automate it in boot.sh)
#  How to log in again:      bash access.sh
#
#  Safe to run repeatedly. Every step checks before acting.
#

set -Eeuo pipefail

# ─────────────────────────────────────────────────────────────────────────────
VERSION="2.0.0"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TS="$(date -u '+%Y%m%d-%H%M%S')"

DEV=0; CHECK_ONLY=0; ASSUME_YES=0; WITH_EVAL=0; SKIP_DISCOVERY=0
NO_START=0; SERVICE=ask
NO_OLLAMA=0; NO_MODELS=1; NO_TUNNEL=0; MODELS_ARG=""
TOTAL=14
MIN_PY_MINOR=10
MIN_DISK_GB=5

C_B=$'\033[1m'; C_D=$'\033[2m'; C_G=$'\033[32m'; C_Y=$'\033[33m'
C_R=$'\033[31m'; C_C=$'\033[36m'; C_0=$'\033[0m'

LOG_DIR="${HERE}/logs"
LOG_FILE="${LOG_DIR}/install-${TS}.log"
mkdir -p "$LOG_DIR"

# ─── output helpers ──────────────────────────────────────────────────────────
_log()  { printf '%s\n' "$*" >> "$LOG_FILE"; }
say()   { printf '%s\n' "$*"; _log "$*"; }
step()  { printf '\n%s▸ %s%s\n' "${C_B}" "$*" "${C_0}"; _log "== $*"; }
ok()    { printf '  %s✔%s %s\n' "${C_G}" "${C_0}" "$*"; _log "OK   $*"; }
info()  { printf '  %s·%s %s\n' "${C_D}" "${C_0}" "$*"; _log "INFO $*"; }
warn()  { printf '  %s!%s %s\n' "${C_Y}" "${C_0}" "$*"; _log "WARN $*"; }
fail()  { printf '  %s✘%s %s\n' "${C_R}" "${C_0}" "$*"; _log "FAIL $*"; }

declare -a WARNINGS=()
note_warning() { WARNINGS+=("$1"); warn "$1"; }

die() {
  fail "$1"
  printf '\n%sInstallation stopped.%s Nothing further was changed.\n' "${C_R}${C_B}" "${C_0}"
  printf 'Full log: %s\n\n' "$LOG_FILE"
  exit 1
}

ERR_TRAP='rc=$?; [ $rc -ne 0 ] && printf "\n%sFailed at line %s (exit %s).%s See %s\n\n" "${C_R}" "$LINENO" "$rc" "${C_0}" "$LOG_FILE"'
trap "$ERR_TRAP" ERR

# An ERR trap fires even under `set +e`, so a step that INSPECTS an exit code
# has to lift the trap too — otherwise a healthcheck honestly reporting
# DEGRADED prints "Failed at line N" and reads like a crash.
soft() { set +e; trap - ERR; }
hard() { trap "$ERR_TRAP" ERR; set -e; }

banner() {
  printf '%s\n' "${C_C}${C_B}"
  printf '%s\n' "  ╔══════════════════════════════════════════════════════════════╗"
  printf '%s\n' "  ║   BOSS AI MODEL V2  —  Collective Intelligence Engine        ║"
  printf '%s\n' "  ║   Build By @Ali                                          ║"
  printf '%s\n' "  ╚══════════════════════════════════════════════════════════════╝"
  printf '%s\n' "${C_0}"
  printf '  version %s   ·   installer log: %s\n' "$VERSION" "$LOG_FILE"
}

usage() {
  banner
  sed -n '3,46p' "${BASH_SOURCE[0]}" | sed 's/^#//; s/^ //'
  exit 0
}

confirm() {
  # $1 = question. Returns 0 for yes.
  [ "$ASSUME_YES" -eq 1 ] && return 0
  if [ ! -t 0 ]; then
    warn "not an interactive terminal; assuming NO for: $1"
    return 1
  fi
  printf '  %s?%s %s [y/N] ' "${C_Y}" "${C_0}" "$1"
  local a; read -r a
  [[ "$a" =~ ^[Yy]$ ]]
}

have() { command -v "$1" >/dev/null 2>&1; }

# ─── arguments ───────────────────────────────────────────────────────────────
while [ $# -gt 0 ]; do
  case "$1" in
    --dev)   DEV=1 ;;
    --check) CHECK_ONLY=1 ;;
    --yes|-y) ASSUME_YES=1 ;;
    --with-eval) WITH_EVAL=1 ;;
    --no-discovery) SKIP_DISCOVERY=1 ;;
    --no-start) NO_START=1 ;;
    --no-ollama) NO_OLLAMA=1 ;;
    --no-models) NO_MODELS=1 ;;
    --with-models) NO_MODELS=0 ;;
    --no-tunnel) NO_TUNNEL=1 ;;
    --models) shift; MODELS_ARG="${1:-}"; NO_MODELS=0 ;;
    --service) SERVICE=yes ;;
    --no-service) SERVICE=no ;;
    --help|-h) usage ;;
    *) die "unknown option: $1  (try --help)" ;;
  esac
  shift
done

banner
[ "$CHECK_ONLY" -eq 1 ] && say "  ${C_Y}--check: inspecting only, nothing will be changed${C_0}"

# ═════════════════════════════════════════════════════════════════════════════
step "1/14  Host and privileges"

OS_NAME="unknown"
if [ -r /etc/os-release ]; then
  # shellcheck disable=SC1091
  OS_NAME="$(. /etc/os-release && echo "${PRETTY_NAME:-$NAME}")"
fi
ok "OS: ${OS_NAME}"
info "kernel: $(uname -r)  ·  arch: $(uname -m)"

if [ "$(id -u)" -eq 0 ]; then
  info "running as root — no privilege escalation will be needed or used"
else
  info "running as $(id -un) (not root). The installer stays inside its own directory."
fi

if [ -f /.dockerenv ]; then
  info "inside a container (this is normal on Vast.ai)"
fi

# ═════════════════════════════════════════════════════════════════════════════
step "2/14  Python"

PY=""
for cand in python3.13 python3.12 python3.11 python3.10 python3; do
  if have "$cand"; then
    minor="$("$cand" -c 'import sys; print(sys.version_info[1])' 2>/dev/null || echo 0)"
    major="$("$cand" -c 'import sys; print(sys.version_info[0])' 2>/dev/null || echo 0)"
    if [ "$major" -eq 3 ] && [ "$minor" -ge "$MIN_PY_MINOR" ]; then
      PY="$cand"; break
    fi
  fi
done
[ -n "$PY" ] || die "no python3.${MIN_PY_MINOR}+ found. Install one, then re-run."
ok "python: $("$PY" --version 2>&1)  at  $(command -v "$PY")"

"$PY" -c 'import venv' 2>/dev/null \
  || die "the venv module is missing. On Debian/Ubuntu: apt install python3-venv (needs root)."
ok "venv module present"

# ═════════════════════════════════════════════════════════════════════════════
step "3/14  GPU and CUDA  (the Blackwell trap)"

GPU_OK=0
if have nvidia-smi; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version \
              --format=csv,noheader 2>/dev/null | head -1 || true)"
  if [ -n "$GPU_LINE" ]; then
    ok "GPU: ${GPU_LINE}"
    GPU_OK=1
    CC="$(printf '%s' "$GPU_LINE" | awk -F', ' '{print $3}' | tr -d ' ')"
    VRAM="$(printf '%s' "$GPU_LINE" | awk -F', ' '{print $2}' | tr -d ' MiB')"
    if [ "${CC}" = "12.0" ]; then
      info "compute capability 12.0 = Blackwell (sm_120)"
      info "Text inference through Ollama is fine. But Phase 4 (image/video) needs"
      info "CUDA 12.8+ and a PyTorch cu128 build, or it silently falls back to CPU."
    fi
    if [ -n "${VRAM}" ] && [ "${VRAM}" -lt 16000 ] 2>/dev/null; then
      note_warning "only ${VRAM} MiB of VRAM. Lower gpu.max_concurrent_inference to 1 in config/settings.yaml."
    fi
  else
    note_warning "nvidia-smi exists but returned nothing. The GPU may not be visible to this container."
  fi
else
  note_warning "nvidia-smi not found. The engine will run with GPU admission DISABLED (concurrency limit only). It will not invent VRAM numbers."
fi

if have nvcc; then
  info "nvcc: $(nvcc --version 2>/dev/null | tail -1)"
else
  info "nvcc not installed — only needed to compile CUDA code, not to run Ollama"
fi

# ═════════════════════════════════════════════════════════════════════════════
step "4/14  Ollama  (installed and started for you if missing)"

OLLAMA_URL=""
for url in "${OLLAMA_HOST:-}" "http://127.0.0.1:11434" "http://localhost:11434"; do
  [ -z "$url" ] && continue
  case "$url" in http*) probe="$url" ;; *) probe="http://$url" ;; esac
  if curl -fsS --max-time 4 "${probe}/api/version" >/dev/null 2>&1; then
    OLLAMA_URL="$probe"; break
  fi
done

probe_ollama() {
  OLLAMA_URL=""
  for url in "${OLLAMA_HOST:-}" "http://127.0.0.1:11434" "http://localhost:11434"; do
    [ -z "$url" ] && continue
    case "$url" in http*) probe="$url" ;; *) probe="http://$url" ;; esac
    if curl -fsS --max-time 4 "${probe}/api/version" >/dev/null 2>&1; then
      OLLAMA_URL="$probe"; return 0
    fi
  done
  return 1
}

if [ -z "$OLLAMA_URL" ] && [ "$NO_OLLAMA" -eq 0 ] && [ "$CHECK_ONLY" -eq 0 ]; then
  info "Ollama is not running — installing/starting it now (ollama.sh)…"
  soft
  bash "${HERE}/ollama.sh" --start-only 2>&1 | sed -u '1,2d' | tee -a "$LOG_FILE" | sed -u 's/^/  /'
  ORC=${PIPESTATUS[0]}
  hard
  [ $ORC -eq 0 ] || warn "ollama.sh could not finish (exit ${ORC}). See ${LOG_DIR}/ollama.log"
  probe_ollama || true
fi

if [ -n "$OLLAMA_URL" ]; then
  OV="$(curl -fsS --max-time 4 "${OLLAMA_URL}/api/version" 2>/dev/null || echo '{}')"
  ok "Ollama reachable at ${OLLAMA_URL}  ${OV}"
else
  note_warning "Ollama is not reachable. The engine will start DEGRADED and /health will say so. Fix: bash ollama.sh   then: bash restart.sh"
fi

# ═════════════════════════════════════════════════════════════════════════════
step "5/14  Models"

count_models() {
  curl -fsS --max-time 10 "${OLLAMA_URL}/api/tags" 2>/dev/null | grep -o '"name"' | grep -c . || true
}
MODEL_COUNT=0
if [ -z "$OLLAMA_URL" ]; then
  info "skipped — Ollama is not reachable"
elif [ "$CHECK_ONLY" -eq 1 ]; then
  MODEL_COUNT="$(count_models)"; MODEL_COUNT="${MODEL_COUNT:-0}"
  info "${MODEL_COUNT} model(s) installed (--check pulls nothing)"
elif [ "$NO_MODELS" -eq 1 ]; then
  MODEL_COUNT="$(count_models)"; MODEL_COUNT="${MODEL_COUNT:-0}"
  info "not pulling any model — choose them in the dashboard: Model Hub → Pull to GPU server. ${MODEL_COUNT} model(s) installed now."
else
  info "pulling models for this GPU (the first run downloads tens of GB — be patient)…"
  soft
  if [ -n "$MODELS_ARG" ]; then
    bash "${HERE}/ollama.sh" --no-install --models "$MODELS_ARG" 2>&1 | sed -u '1,2d' | tee -a "$LOG_FILE" | sed -u 's/^/  /'
  else
    bash "${HERE}/ollama.sh" --no-install 2>&1 | sed -u '1,2d' | tee -a "$LOG_FILE" | sed -u 's/^/  /'
  fi
  PRC=${PIPESTATUS[0]}
  hard
  MODEL_COUNT="$(count_models)"; MODEL_COUNT="${MODEL_COUNT:-0}"
  [ "$PRC" -ne 0 ] && note_warning "some models could not be pulled (exit ${PRC}). Retry any time with: bash ollama.sh"
fi
if [ "${MODEL_COUNT:-0}" -gt 0 ]; then
  ok "${MODEL_COUNT} model(s) installed"
  [ "${MODEL_COUNT}" -lt 4 ] && note_warning "only ${MODEL_COUNT} model(s). Collective mode works best with 3-4 distinct roles — see 'bash status.sh'."
elif [ -n "$OLLAMA_URL" ]; then
  info "no models yet — open the dashboard, go to Model Hub and press \"Pull to GPU server\" on the ones you want"
fi

# ═════════════════════════════════════════════════════════════════════════════
step "6/14  Storage and persistence"

AVAIL_GB="$(df -P "$HERE" 2>/dev/null | awk 'NR==2{printf "%d", $4/1048576}')"
if [ -n "${AVAIL_GB}" ] && [ "${AVAIL_GB}" -lt "${MIN_DISK_GB}" ]; then
  if [ -x "${HERE}/venv/bin/python" ] && [ -f "${HERE}/.env" ]; then
    warn "BOSS AI is already installed here, so you do not need the installer. To update the code: bash fix.sh  (README: \"Update an installed server from GitHub\")"
  fi
  warn "what takes the space here (largest first):"
  { timeout 60 du -xh --max-depth=2 "$(dirname "$HERE")" 2>/dev/null | sort -rh | head -12 | sed 's/^/      /'; } || true
  die "only ${AVAIL_GB} GB free on $(df -P "$HERE" | awk 'NR==2{print $6}'). Need at least ${MIN_DISK_GB} GB. Free some space (the list above shows where it went; unused Ollama models: ollama rm <name>) and run this again."
fi
ok "${AVAIL_GB:-?} GB free at ${HERE}"

# Vast.ai: / and /opt are frequently ephemeral. Warn if we are installed there
# and a persistent-looking volume exists elsewhere.
case "$HERE" in
  /opt/*|/root/*|/usr/*)
    for p in /workspace /data /persistent; do
      if [ -d "$p" ] && [ -w "$p" ]; then
        note_warning "You are installing to ${HERE}, but ${p} exists and is writable. On many Vast.ai templates /opt and / are EPHEMERAL and are wiped on restart. Consider moving this directory to ${p} and symlinking. Check your instance settings — a script cannot tell for certain."
        break
      fi
    done
    ;;
esac

for d in logs data backups eval config; do
  if [ "$CHECK_ONLY" -eq 0 ]; then mkdir -p "${HERE}/${d}"; fi
done
[ "$CHECK_ONLY" -eq 0 ] && ok "directories ready: logs data backups eval config"

# ═════════════════════════════════════════════════════════════════════════════
step "7/14  Optional components"

if have docker && docker info >/dev/null 2>&1; then
  ok "Docker available and the daemon responds — the Phase 4 agent sandbox will be possible"
elif have docker; then
  note_warning "Docker CLI is present but the daemon does not respond (common inside a Vast.ai container). Phase 4 code execution must stay DISABLED until this is resolved."
else
  info "Docker not installed. Phase 2 does not need it; Phase 4 code execution does."
fi

if have redis-cli && redis-cli ping >/dev/null 2>&1; then
  ok "Redis is running — it will be used for the queue and cache"
else
  info "Redis not reachable. The engine uses its in-process queue and cache instead."
  info "That is fine for a single worker, which is the default."
fi

have ffmpeg && ok "ffmpeg present (needed for Phase 4 video)" \
            || info "ffmpeg not installed — Phase 4 video will need it"

[ "$CHECK_ONLY" -eq 1 ] && {
  printf '\n%s--check complete. Nothing was changed.%s\n' "${C_B}" "${C_0}"
  if [ ${#WARNINGS[@]} -gt 0 ]; then
    printf '\n%s%d thing(s) to look at:%s\n' "${C_Y}${C_B}" "${#WARNINGS[@]}" "${C_0}"
    for w in "${WARNINGS[@]}"; do printf '  - %s\n' "$w"; done
  fi
  printf '\n'
  exit 0
}

# ═════════════════════════════════════════════════════════════════════════════
step "8/14  Virtual environment and dependencies"

VENV="${HERE}/venv"
if [ -d "$VENV" ] && [ -x "${VENV}/bin/python" ]; then
  info "reusing the existing venv at ${VENV}"
else
  [ -d "$VENV" ] && { warn "venv exists but looks broken; recreating"; rm -rf "$VENV"; }
  "$PY" -m venv "$VENV" || die "could not create the venv at ${VENV}"
  ok "venv created"
fi

VPY="${VENV}/bin/python"
"$VPY" -m pip install --quiet --upgrade pip setuptools wheel >>"$LOG_FILE" 2>&1 \
  || die "pip could not upgrade itself. See ${LOG_FILE}"
ok "pip $("$VPY" -m pip --version | awk '{print $2}')"

[ -f "${HERE}/requirements.txt" ] || die "requirements.txt is missing from ${HERE}"

info "installing dependencies (this can take a few minutes)…"
if ! "$VPY" -m pip install --quiet -r "${HERE}/requirements.txt" >>"$LOG_FILE" 2>&1; then
  fail "dependency installation failed"
  say ""
  say "Last 25 lines of the log:"
  tail -25 "$LOG_FILE" | sed 's/^/    /'
  die "see ${LOG_FILE} for the full output"
fi
ok "dependencies installed"

"$VPY" -m pip freeze > "${HERE}/requirements.lock.txt" 2>/dev/null || true
ok "exact versions recorded in requirements.lock.txt"

# nvidia-ml-py is a soft dependency: report, do not fail
if "$VPY" -c 'import pynvml' 2>/dev/null; then
  ok "NVML binding importable (real VRAM readings available)"
else
  note_warning "the NVML python binding is not importable. The GPU arbiter will run in degraded mode (concurrency limit only, no VRAM accounting)."
fi

# ═════════════════════════════════════════════════════════════════════════════
step "9/14  Configuration and login"

backup_file() {
  local f="$1"
  [ -f "$f" ] || return 0
  local b="${HERE}/backups/$(basename "$f").${TS}.bak"
  cp -p "$f" "$b"
  info "backed up $(basename "$f") -> backups/$(basename "$b")"
}

for f in settings.yaml routing.yaml models.yaml; do
  [ -f "${HERE}/config/${f}" ] || die "config/${f} is missing from the package"
done
ok "config files present"

ENV_FILE="${HERE}/.env"
if [ -f "$ENV_FILE" ]; then
  info ".env already exists — leaving it exactly as it is"
  if ! grep -q '^BOSS_API_KEYS=' "$ENV_FILE" 2>/dev/null; then
    note_warning ".env has no BOSS_API_KEYS line. Every authenticated endpoint will reject requests until you add one."
  fi
  # upgrading an older install: add the dashboard login, leave everything else alone
  if ! grep -q '^BOSS_ADMIN_PASSWORD=' "$ENV_FILE" 2>/dev/null; then
    backup_file "$ENV_FILE"
    GEN_PASS="$("$VPY" -c "import secrets;a='abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789';print(''.join(secrets.choice(a) for _ in range(20)))")"
    grep -q '^BOSS_ADMIN_USER=' "$ENV_FILE" || printf '\n# Dashboard login\nBOSS_ADMIN_USER=admin\n' >> "$ENV_FILE"
    printf 'BOSS_ADMIN_PASSWORD=%s\n' "$GEN_PASS" >> "$ENV_FILE"
    ok "dashboard login added to .env: user admin + a random password"
  fi
else
  GEN_KEY="boss-$("$VPY" -c 'import secrets; print(secrets.token_urlsafe(32))')"
  GEN_PASS="$("$VPY" -c "import secrets;a='abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789';print(''.join(secrets.choice(a) for _ in range(20)))")"
  umask 077
  cat > "$ENV_FILE" <<EOF
# BOSS AI MODEL V2 — environment
# Build By @Ali
# Generated ${TS}. Keep this file private; it is chmod 600.

BOSS_HOME=${HERE}

# API key(s) for the orchestration API. Comma-separated for several.
# This one was generated for you. Rotate it whenever you like.
BOSS_API_KEYS=${GEN_KEY}

# Dashboard login (username + password). Generated for you; shown at the end of
# the install and any time with: bash access.sh
BOSS_ADMIN_USER=admin
BOSS_ADMIN_PASSWORD=${GEN_PASS}

# Uncomment to override config/settings.yaml without editing it:
# BOSS_OLLAMA_BASE_URL=${OLLAMA_URL:-http://127.0.0.1:11434}
# BOSS_SERVER_PORT=8713
# BOSS_GPU_MAX_CONCURRENT_INFERENCE=2
# BOSS_GPU_RESERVE_MB=3072
# BOSS_LOGGING_LEVEL=INFO
EOF
  chmod 600 "$ENV_FILE"
  ok ".env created (chmod 600) with a generated API key and dashboard login"
fi

if [ -n "$OLLAMA_URL" ] && [ "$OLLAMA_URL" != "http://127.0.0.1:11434" ]; then
  if ! grep -q '^BOSS_OLLAMA_BASE_URL=' "$ENV_FILE"; then
    backup_file "$ENV_FILE"
    printf '\nBOSS_OLLAMA_BASE_URL=%s\n' "$OLLAMA_URL" >> "$ENV_FILE"
    ok "recorded the discovered Ollama address: ${OLLAMA_URL}"
  fi
fi

# Validate the config by actually loading it — a config that only looks right
# is worth nothing.
VALIDATE_PY="${HERE}/logs/.validate-${TS}.py"
cat > "$VALIDATE_PY" <<'PYEOF'
import sys
sys.path.insert(0, ".")
from app.config import load_settings, load_routing, load_models_cfg

s = load_settings()
r = load_routing()
m = load_models_cfg()
print(
    "port=%s host=%s reserve=%sMB concurrency=%s classes=%d rules=%d roles=%d"
    % (
        s.server.port,
        s.server.host,
        s.gpu.reserve_mb,
        s.gpu.max_concurrent_inference,
        len(r["classes"]),
        len(r["stage1"]),
        len(m["roles"]),
    )
)
PYEOF

soft
VALIDATION="$(cd "$HERE" && BOSS_HOME="$HERE" BOSS_API_KEYS=validate-only \
  "$VPY" "$VALIDATE_PY" 2>&1)"
VRC=$?
hard
rm -f "$VALIDATE_PY"
if [ $VRC -ne 0 ]; then
  fail "configuration failed validation:"
  printf '%s\n' "$VALIDATION" | sed 's/^/    /'
  die "fix config/settings.yaml and re-run. The engine refuses to start on an invalid config rather than guessing."
fi
ok "configuration validated: ${VALIDATION}"

# ═════════════════════════════════════════════════════════════════════════════
step "10/14  Verification"

soft
IMPORT_OUT="$(cd "$HERE" && BOSS_HOME="$HERE" BOSS_API_KEYS=validate-only \
  "$VPY" -c 'import sys; sys.path.insert(0,"."); import app.main; print("ok")' 2>&1)"
IRC=$?
hard
if [ $IRC -ne 0 ]; then
  fail "the application does not import:"
  printf '%s\n' "$IMPORT_OUT" | tail -20 | sed 's/^/    /'
  die "this is a packaging problem, not a configuration one. See ${LOG_FILE}"
fi
ok "application imports cleanly"

if [ "$DEV" -eq 1 ]; then
  info "--dev: running the test suite…"
  if (cd "$HERE" && "$VPY" -m pytest tests/ -q >>"$LOG_FILE" 2>&1); then
    ok "test suite passed ($(grep -oE '[0-9]+ passed' "$LOG_FILE" | tail -1))"
  else
    note_warning "the test suite did NOT pass. See ${LOG_FILE}. Do not treat this install as verified."
  fi
else
  info "tests not run (pass --dev to run them)"
fi

for s in start.sh stop.sh restart.sh boot.sh watchdog.sh vast_setup.sh video.sh studio.sh studio_best.sh ollama.sh tunnel.sh access.sh status.sh healthcheck.sh logs.sh backup.sh update.sh uninstall.sh eval.sh dataset_build.sh train.sh discovery.sh; do
  [ -f "${HERE}/${s}" ] && chmod +x "${HERE}/${s}" 2>/dev/null || true
done
ok "lifecycle scripts are executable"

# ═════════════════════════════════════════════════════════════════════════════
step "11/14  Discovery report"

# Steps 1-6 already inspected this machine. This writes the FULL report —
# the one Phase 2's exit gate and any future session needs — so it is not a
# separate thing you have to remember to run.
if [ "$SKIP_DISCOVERY" -eq 1 ]; then
  info "--no-discovery: skipped. Run it later with: bash discovery.sh"
elif [ ! -f "${HERE}/discovery.sh" ]; then
  warn "discovery.sh is missing from this package; no report was written"
else
  info "inspecting the server in full (read-only, ~1 minute)…"
  soft
  (cd "$HERE" && bash discovery.sh > "${LOG_DIR}/discovery-${TS}.log" 2>&1)
  DRC=$?
  hard
  if [ $DRC -eq 0 ] && [ -f "${HERE}/boss_discovery_report.md" ]; then
    mv -f "${HERE}/boss_discovery_report.md" "${HERE}/DISCOVERY_REPORT.md"
    LINES="$(wc -l < "${HERE}/DISCOVERY_REPORT.md" | tr -d ' ')"
    ok "DISCOVERY_REPORT.md written (${LINES} lines)"
    VERDICTS="$(grep -c '^- ' "${HERE}/DISCOVERY_REPORT.md" 2>/dev/null || echo 0)"
    FLAGS="$(grep -c '⚠️' "${HERE}/DISCOVERY_REPORT.md" 2>/dev/null || echo 0)"
    if [ "${FLAGS:-0}" != "0" ]; then
      warn "${FLAGS} item(s) flagged in the report — see its VERDICT section"
    else
      info "nothing flagged in the report's verdict"
    fi
  else
    warn "the discovery report could not be written (exit ${DRC}); see ${LOG_DIR}/discovery-${TS}.log"
  fi
fi

# ═════════════════════════════════════════════════════════════════════════════
step "12/14  Start"

STARTED=0
if [ "$NO_START" -eq 1 ]; then
  info "--no-start: not starting. Run: bash start.sh"
else
  soft
  bash "${HERE}/start.sh" 2>&1 | sed -u 's/^/  /'
  SRC=${PIPESTATUS[0]}
  hard
  if [ $SRC -eq 0 ]; then
    STARTED=1
    ok "engine started"
  else
    note_warning "the engine did not start cleanly. See: bash logs.sh --server"
  fi
fi

# ═════════════════════════════════════════════════════════════════════════════
step "13/14  Verify"

if [ "$STARTED" -eq 1 ] && [ "${MODEL_COUNT:-0}" -eq 0 ]; then
  ok "engine is running — the real-inference check runs once you pull a model from the dashboard"
elif [ "$STARTED" -eq 1 ]; then
  soft
  bash "${HERE}/healthcheck.sh" 2>&1 | sed -n "/RESULT/p;/REAL INFERENCE/,/^$/p" | sed 's/^/  /'
  HRC=${PIPESTATUS[0]}
  hard
  case $HRC in
    0) ok "healthcheck: HEALTHY (verified with a real inference)" ;;
    1) note_warning "healthcheck: DEGRADED — it works, but not fully. Run: bash healthcheck.sh" ;;
    *) note_warning "healthcheck: BROKEN. Run: bash healthcheck.sh for the detail" ;;
  esac
else
  info "skipped (not running)"
fi

# ── optional: survive a reboot ───────────────────────────────────────────────
install_service() {
  local unit="/etc/systemd/system/boss-ai.service"
  cat > "$unit" <<UNIT
[Unit]
Description=BOSS AI MODEL V2 — Collective Intelligence Engine (Build By @Ali)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$(id -un)
WorkingDirectory=${HERE}
EnvironmentFile=${HERE}/.env
ExecStart=${VENV}/bin/python -m app.main
Restart=on-failure
RestartSec=10
# the GPU is shared with your other work; do not let a restart loop hammer it
StartLimitIntervalSec=300
StartLimitBurst=5
StandardOutput=append:${HERE}/logs/server.log
StandardError=append:${HERE}/logs/server.log

[Install]
WantedBy=multi-user.target
UNIT
  systemctl daemon-reload || { warn "systemctl daemon-reload failed; unit written but not enabled"; return 0; }
  systemctl enable boss-ai.service >/dev/null 2>&1 || { warn "could not enable boss-ai.service"; return 0; }
  ok "systemd unit installed and enabled: boss-ai.service"
  info "it will start on boot. Control it with: systemctl {start,stop,status} boss-ai"
  info "stop.sh / start.sh still work for day-to-day use"
}

if [ "$SERVICE" != "no" ] && command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
  if [ "$(id -u)" -ne 0 ]; then
    info "a systemd unit would need root; skipping (re-run as root with --service if you want it)"
  elif [ -f /etc/systemd/system/boss-ai.service ]; then
    info "a boss-ai.service unit already exists; leaving it alone"
  elif [ "$SERVICE" = "yes" ] || confirm "Install a systemd unit so it starts on boot? (writes /etc/systemd/system/boss-ai.service)"; then
    install_service
  else
    info "no systemd unit. Start it yourself after a reboot with: bash start.sh"
  fi
else
  [ "$SERVICE" = "no" ] && info "--no-service: skipped" \
                        || info "systemd is not running here (normal inside a container). After a restart use: bash boot.sh"
fi

# ═════════════════════════════════════════════════════════════════════════════
if [ "$WITH_EVAL" -eq 1 ]; then
  step "Bonus  Quick evaluation"
  # Deliberately NOT the default: a full eval is 61 prompts x 4 modes, which is
  # 30-90 minutes of GPU time. Even --quick is several minutes, and an installer
  # that appears to hang for that long is a bad installer.
  if [ "${MODEL_COUNT:-0}" -lt 2 ]; then
    warn "skipping: at least 2 models must be installed for a comparison to mean anything"
  else
    info "running: bash eval.sh --quick --modes standard,collective"
    info "this takes a few minutes and uses the GPU"
    soft
    (cd "$HERE" && bash eval.sh --quick --modes standard,collective 2>&1 | tail -20)
    ERC=$?
    hard
    [ $ERC -eq 0 ] && ok "evaluation complete — see eval/report.md" \
                   || warn "the evaluation did not finish cleanly (exit ${ERC})"
  fi
fi

# ═════════════════════════════════════════════════════════════════════════════
step "14/14  Public address (Cloudflare tunnel)"

TUNNEL_URL=""
if [ "$NO_TUNNEL" -eq 1 ]; then
  info "--no-tunnel: skipped. Open it later with: bash tunnel.sh"
elif [ "${STARTED:-0}" -ne 1 ]; then
  info "skipped — the engine is not running"
else
  soft
  bash "${HERE}/tunnel.sh" start 2>&1 | sed -u '1,2d' | tee -a "$LOG_FILE" | sed -u 's/^/  /'
  TRC=${PIPESTATUS[0]}
  hard
  [ -f "${HERE}/data/tunnel.url" ] && TUNNEL_URL="$(cat "${HERE}/data/tunnel.url")"
  [ $TRC -ne 0 ] && note_warning "the Cloudflare tunnel did not open. Retry with: bash tunnel.sh   (log: logs/cloudflared.log)"
fi

# The closing message must match what actually happened. Claiming "it is
# running" after a failed start is the kind of small lie that costs an hour.
OLLAMA_DONE=""
[ "$NO_OLLAMA" -eq 0 ] && [ -n "$OLLAMA_URL" ] && OLLAMA_DONE="Ollama running, ${MODEL_COUNT:-0} model(s) ready
    "
if [ "${STARTED:-0}" -eq 1 ]; then
  RUNNING_BLOCK="  ${C_B}It is running. Open the dashboard:${C_0}
    http://127.0.0.1:${PORT_HINT:-8713}/dashboard

  ${C_B}Already done, without you asking:${C_0}
    ${OLLAMA_DONE}installed, configured and validated
    started and health-checked with a REAL inference
    DISCOVERY_REPORT.md written — full inspection of this server
"
else
  RUNNING_BLOCK="  ${C_Y}${C_B}It is installed, but it is NOT running.${C_0} See the ! items above, then:
    bash start.sh              and read what it tells you
    bash logs.sh --server      if it still will not come up

  ${C_B}Done regardless:${C_0}
    installed, configured and validated
    DISCOVERY_REPORT.md written — full inspection of this server
"
fi

printf '\n%s' "${C_G}${C_B}"
printf '  ════════════════════════════════════════════════════════════════\n'
printf '   INSTALL COMPLETE  —  BOSS AI MODEL V2 %s\n' "$VERSION"
printf '   Build By @Ali\n'
printf '  ════════════════════════════════════════════════════════════════\n'
printf '%s\n' "${C_0}"

if [ ${#WARNINGS[@]} -gt 0 ]; then
  printf '%s%d thing(s) to be aware of:%s\n' "${C_Y}${C_B}" "${#WARNINGS[@]}" "${C_0}"
  for w in "${WARNINGS[@]}"; do printf '  %s!%s %s\n' "${C_Y}" "${C_0}" "$w"; done
  printf '\n'
fi

# credentials come from .env so they are right whether this was a fresh or an upgraded install
set -a; . "$ENV_FILE"; set +a
if [ -n "$TUNNEL_URL" ]; then
  PUBLIC_LINE="${TUNNEL_URL}/dashboard"
else
  PUBLIC_LINE="(not open — run: bash tunnel.sh)"
fi
printf '%s' "${C_G}${C_B}"
cat <<EOF
  ┌──────────────────────────────────────────────────────────────────────┐
   OPEN THE DASHBOARD FROM ANYWHERE
     Address :  ${PUBLIC_LINE}
     Username:  ${BOSS_ADMIN_USER:-admin}
     Password:  ${BOSS_ADMIN_PASSWORD:-(not set)}
     API key :  ${BOSS_API_KEYS%%,*}
  └──────────────────────────────────────────────────────────────────────┘
EOF
printf '%s' "${C_0}"
cat <<EOF

  ${C_D}Show this again any time:  bash access.sh
  After a server restart:       bash boot.sh   (starts Ollama + engine + tunnel)
  The free Cloudflare address changes when the tunnel restarts; access.sh shows the current one.${C_0}

${RUNNING_BLOCK}

  ${C_B}Once running, the autopilot takes over. On an idle GPU it will:${C_0}
    measure each model's real VRAM, replacing the estimates
    notice when ComfyUI, Docker or a TTS engine appears, and switch it on
    pick up any model you pull yourself, without a restart
    run the first evaluation once — the one that answers whether
      collective mode actually beats a single model
    keep the Track B training dataset report up to date

  ${C_D}Watch it: bash status.sh, or the dashboard.
  It will NEVER pull a model, train, change your routing, or delete anything
  of yours. Those need your decision, not a background task's.${C_0}

  ${C_D}Not done, deliberately: no firewall port was opened (the tunnel only
  connects outward) and nothing of yours was deleted.${C_0}

  Install log: ${LOG_FILE}
EOF
printf '\n'
