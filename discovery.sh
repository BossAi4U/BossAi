#!/usr/bin/env bash
#
#  BOSS AI MODEL V8 — PHASE 1 DISCOVERY
#  Build By Ali Raja
#
#  READ-ONLY. This script installs nothing, downloads nothing, starts nothing,
#  stops nothing and changes no configuration. It only inspects and reports.
#
#  Usage:   bash discovery.sh
#  Output:  ./boss_discovery_report.md   (and printed to screen)
#
#  Note: we deliberately do NOT use `set -e` here. Most checks below are for
#  optional software, so a non-zero exit is expected information, not a failure.
#

set -uo pipefail

REPORT="${PWD}/boss_discovery_report.md"
: > "$REPORT"

C_B=$'\033[1m'; C_G=$'\033[32m'; C_Y=$'\033[33m'; C_R=$'\033[31m'; C_0=$'\033[0m'

# ── output helpers ────────────────────────────────────────────────────────────
out()      { printf '%s\n' "$*" >> "$REPORT"; printf '%s\n' "$*"; }
section()  { out ""; out "## $*"; out ""; }
sub()      { out ""; out "### $*"; out ""; }
note()     { out "> $*"; }

have()     { command -v "$1" >/dev/null 2>&1; }

# Every probe runs with stdin closed and under a hard timeout, so a single
# unresponsive command can never hang the whole discovery run.
STEP_TIMEOUT="${STEP_TIMEOUT:-180}"

_emit() {   # _emit <output> <rc>
  local o="$1" rc="$2"
  out '```'
  if [[ "$rc" -eq 124 ]]; then
    [[ -n "${o//[[:space:]]/}" ]] && { printf '%s\n' "$o" >> "$REPORT"; printf '%s\n' "$o"; }
    out "[TIMED OUT after ${STEP_TIMEOUT}s — skipped]"
  elif [[ -z "${o//[[:space:]]/}" ]]; then
    out "(no output)"
  else
    printf '%s\n' "$o" >> "$REPORT"; printf '%s\n' "$o"
  fi
  out '```'
  out ""
}

# run <label> <command> [args...]   → for a single command, no shell parsing
run() {
  local label="$1"; shift
  out "**${label}**"
  local o rc
  o="$( timeout "$STEP_TIMEOUT" "$@" </dev/null 2>&1 )"; rc=$?
  _emit "$o" "$rc"
}

# runsh <label> "<shell string>"    → when pipes/loops are needed. ONE string argument.
runsh() {
  local label="$1" cmd="$2"
  out "**${label}**"
  local o rc
  o="$( timeout "$STEP_TIMEOUT" bash -c "$cmd" </dev/null 2>&1 )"; rc=$?
  _emit "$o" "$rc"
}

# findings collected for the verdict block at the end
declare -a VERDICT=()
verdict() { VERDICT+=("$1"); }

# scratch dir for helper scripts (cleaned up on exit)
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# Robust Ollama probe. Written as a real file so there is no nested-quoting
# fragility, and it parses JSON properly instead of grepping it.
cat > "$WORK/ollama_probe.py" <<'PYEOF'
import json, sys, urllib.request, urllib.error

BASE = "http://127.0.0.1:11434"

def api(path, payload=None, timeout=20):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

mode = sys.argv[1] if len(sys.argv) > 1 else "detail"

try:
    tags = api("/api/tags", timeout=10)
except Exception as e:
    if mode == "count":
        print(0)
    else:
        print("COULD NOT REACH OLLAMA API at %s  (%s: %s)" % (BASE, type(e).__name__, e))
    sys.exit(0)

models = tags.get("models") or []

if mode == "count":
    print(len(models))
    sys.exit(0)

if not models:
    print("Ollama is reachable but NO MODELS are installed.")
    sys.exit(0)

total = 0.0
print("%d model(s) installed\n" % len(models))
for m in sorted(models, key=lambda x: -(x.get("size") or 0)):
    name = m.get("name") or m.get("model") or "?"
    gb = (m.get("size") or 0) / 2**30
    total += gb
    print("=== %s" % name)
    print("    size on disk : %.2f GB" % gb)
    print("    modified     : %s" % (m.get("modified_at") or "?"))
    try:
        d = api("/api/show", {"name": name})
    except Exception as e:
        print("    /api/show failed: %s: %s" % (type(e).__name__, e))
        print()
        continue
    dt = d.get("details") or {}
    mi = d.get("model_info") or {}
    ctx = [v for k, v in mi.items() if "context_length" in str(k)]
    print("    family       : %s" % dt.get("family"))
    print("    parameters   : %s" % dt.get("parameter_size"))
    print("    quantization : %s" % dt.get("quantization_level"))
    print("    context_len  : %s" % (ctx[0] if ctx else "unknown"))
    caps = d.get("capabilities")
    print("    capabilities : %s" % (", ".join(caps) if isinstance(caps, list) else caps))
    print("    rough VRAM   : ~%.1f GB weights, plus KV cache for the context used" % gb)
    print()

print("TOTAL on disk: %.2f GB across %d models" % (total, len(models)))
print()
print("NOTE: 'rough VRAM' is weights only. Real footprint = weights + KV cache +")
print("      runtime overhead, and must be MEASURED per model in Phase 2.")

# loaded-right-now
try:
    ps = api("/api/ps", timeout=5).get("models") or []
    if ps:
        print("\nCurrently LOADED in VRAM:")
        for m in ps:
            print("  - %s  (%.2f GB resident, expires %s)" % (
                m.get("name") or m.get("model"),
                (m.get("size_vram") or m.get("size") or 0) / 2**30,
                m.get("expires_at") or "?"))
    else:
        print("\nNothing currently loaded in VRAM.")
except Exception:
    pass
PYEOF

banner() {
  printf '%s\n' "${C_B}"
  printf '%s\n' "  ╔══════════════════════════════════════════════════════╗"
  printf '%s\n' "  ║   BOSS AI MODEL V8  —  PHASE 1 DISCOVERY             ║"
  printf '%s\n' "  ║   Build By Ali Raja                                  ║"
  printf '%s\n' "  ╚══════════════════════════════════════════════════════╝"
  printf '%s\n' "${C_0}"
  printf '%s\n' "  Read-only inspection. Nothing will be installed or changed."
  printf '%s\n' "  Report: ${REPORT}"
  printf '%s\n' ""
}

banner

out "# BOSS AI MODEL V8 — Discovery Report"
out ""
out "- Generated: \`$(date -u '+%Y-%m-%d %H:%M:%S UTC')\`"
out "- Host: \`$(hostname 2>/dev/null || echo unknown)\`"
out "- User: \`$(id -un 2>/dev/null || echo unknown)\` (uid $(id -u 2>/dev/null || echo '?'))"
out "- CWD: \`${PWD}\`"
out ""
note "Read-only report. No secret values are printed — environment and \`.env\` files are listed by **key name only**."

# ══════════════════════════════════════════════════════════════════════════════
section "1. GPU & DRIVER"

if have nvidia-smi; then
  run "nvidia-smi" nvidia-smi
  runsh "GPU summary" "nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,compute_cap,driver_version --format=csv"
  runsh "Processes currently holding VRAM" "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv"

  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  VRAM_TOTAL="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)"
  VRAM_FREE="$(nvidia-smi --query-gpu=memory.free  --format=csv,noheader,nounits 2>/dev/null | head -1)"
  CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)"
  GPU_PROCS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)"

  verdict "GPU: ${GPU_NAME:-unknown} | VRAM total ${VRAM_TOTAL:-?} MiB | free now ${VRAM_FREE:-?} MiB | compute cap ${CC:-?}"
  verdict "Processes holding VRAM right now: ${GPU_PROCS:-0}"
  [[ "${CC:-}" == "12.0" ]] && verdict "Blackwell (sm_120) confirmed — CUDA 12.8+ and a cu128 PyTorch build are REQUIRED"
else
  out "\`nvidia-smi\` not found."
  verdict "!! nvidia-smi NOT FOUND — cannot see the GPU from this shell. Nothing GPU-related can be trusted."
fi

runsh "CUDA toolkit (nvcc)" "nvcc --version 2>/dev/null || echo 'nvcc not installed (this is OK — only needed to compile)'"
runsh "CUDA runtime libs present" "ls -d /usr/local/cuda* 2>/dev/null || echo 'no /usr/local/cuda*'"

# ══════════════════════════════════════════════════════════════════════════════
section "2. PYTORCH / sm_120 COMPATIBILITY  (critical for image & video)"

note "RTX 50-series needs CUDA 12.8+ and a PyTorch cu128 build. If \`sm_120\` is missing from the arch list, diffusers/ComfyUI will either crash with *no kernel image is available* or silently fall back to CPU."

if have python3; then
  runsh "torch check" "python3 - <<'PY' 2>&1
try:
    import torch
    print('torch          :', torch.__version__)
    print('torch cuda ver :', torch.version.cuda)
    print('cuda available :', torch.cuda.is_available())
    archs = torch.cuda.get_arch_list()
    print('arch list      :', archs)
    print('sm_120 present :', 'sm_120' in archs)
    if torch.cuda.is_available():
        print('device 0       :', torch.cuda.get_device_name(0))
        print('capability     :', torch.cuda.get_device_capability(0))
except ImportError:
    print('torch NOT INSTALLED in this python3 environment')
except Exception as e:
    print('torch present but failed:', type(e).__name__, e)
PY"
  TORCH_SM="$(python3 -c "import torch;print('sm_120' in torch.cuda.get_arch_list())" 2>/dev/null || echo "NA")"
  case "$TORCH_SM" in
    True)  verdict "PyTorch supports sm_120 — image/video work can proceed" ;;
    False) verdict "!! PyTorch is installed but does NOT support sm_120 — image/video generation will fail or run on CPU. Needs a cu128 build." ;;
    *)     verdict "PyTorch not installed in system python3 (fine for now; Phase 4 will need it in a venv)" ;;
  esac
else
  out "python3 not found."
  verdict "!! python3 NOT FOUND — required for the whole backend"
fi

# ══════════════════════════════════════════════════════════════════════════════
section "3. OS, CPU, RAM, DISK"

run  "OS release"   cat /etc/os-release
runsh "Kernel"      "uname -a"
runsh "Uptime"      "uptime"
runsh "CPU"         "lscpu | sed -n '1,22p'"
runsh "Memory"      "free -h"
runsh "Disk usage"  "df -hT | grep -vE '^(tmpfs|devtmpfs|overlay .*/snap)' | head -30"
runsh "Inodes free" "df -i | head -15"

MEM_GB="$(awk '/MemTotal/{printf "%.0f", $2/1048576}' /proc/meminfo 2>/dev/null)"
SWAP_GB="$(awk '/SwapTotal/{printf "%.0f", $2/1048576}' /proc/meminfo 2>/dev/null)"
verdict "System RAM: ${MEM_GB:-?} GB | Swap: ${SWAP_GB:-?} GB (RAM matters — CPU offload for video needs it)"

# ══════════════════════════════════════════════════════════════════════════════
section "4. STORAGE PERSISTENCE  (Vast.ai — what survives a restart?)"

note "On many Vast.ai templates \`/\` and \`/opt\` are **ephemeral**. Models, logs and the database must live on the persistent volume. Confirm this against your Vast.ai instance settings — a script cannot always tell."

runsh "Mount points & filesystem types" "findmnt -t ext4,ext3,xfs,btrfs,zfs,nfs,overlay -o TARGET,SOURCE,FSTYPE,SIZE,USED,AVAIL 2>/dev/null || mount | head -30"
runsh "Common persistent-volume candidates" "for d in /workspace /data /persistent /mnt /media /root /home; do [ -d \"\$d\" ] && printf '%-14s exists  %s\n' \"\$d\" \"\$(df -h \"\$d\" 2>/dev/null | awk 'NR==2{print \$2\" total, \"\$4\" free, on \"\$1}')\"; done"
runsh "Largest directories under / (depth 2)" "timeout 60 du -xh --max-depth=2 / 2>/dev/null | sort -rh | head -20"

for d in /workspace /data /persistent; do
  [[ -d "$d" ]] && verdict "Persistent-volume candidate found: ${d} ($(df -h "$d" 2>/dev/null | awk 'NR==2{print $4}') free) — CONFIRM this in your Vast.ai settings"
done

# ══════════════════════════════════════════════════════════════════════════════
section "5. RUNTIMES & PACKAGE MANAGERS"

runsh "python3"  "python3 --version; which python3"
runsh "pip"      "pip3 --version 2>/dev/null || echo 'pip3 not found'"
runsh "venv available" "python3 -c 'import venv; print(\"venv OK\")' 2>&1"
runsh "node / npm" "node --version 2>/dev/null; npm --version 2>/dev/null; echo '---'; [ -z \"\$(command -v node)\" ] && echo 'node not installed'"
runsh "build tools" "for c in git make gcc g++ curl wget jq ffmpeg; do printf '%-8s %s\n' \"\$c\" \"\$(command -v \$c || echo MISSING)\"; done"

have ffmpeg && verdict "ffmpeg present — needed for video stitching in Phase 4" || verdict "!! ffmpeg MISSING — Phase 4 video pipeline needs it"
have git || verdict "!! git MISSING"

# ══════════════════════════════════════════════════════════════════════════════
section "6. DOCKER  (decides whether the agent sandbox is possible — Section 25.5)"

note "The agent layer runs model-written code. That **must** happen inside a container. If Docker is unavailable, code execution stays disabled — generated code will not be run on this host."

if have docker; then
  runsh "docker version" "docker --version"
  runsh "docker daemon reachable?" "docker info --format '{{.ServerVersion}} | storage={{.Driver}} | containers={{.Containers}} | images={{.Images}}' 2>&1"
  runsh "running containers" "docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}' 2>&1 | head -20"
  if docker info >/dev/null 2>&1; then
    verdict "Docker available AND daemon reachable — agent sandbox is possible"
  else
    verdict "!! Docker CLI present but daemon NOT reachable (common inside a Vast.ai container) — agent code execution must stay DISABLED until resolved"
  fi
else
  out "docker not found."
  verdict "!! Docker NOT INSTALLED — agent code-execution tools must stay DISABLED. Ask before any alternative."
fi
runsh "are we inside a container?" "([ -f /.dockerenv ] && echo 'YES — /.dockerenv exists') ; cat /proc/1/cgroup 2>/dev/null | head -3"

# ══════════════════════════════════════════════════════════════════════════════
section "7. OLLAMA"

if have ollama; then
  runsh "ollama version"      "ollama --version 2>&1"
else
  out "\`ollama\` binary not on PATH (it may still be running as a service)."
fi

runsh "API version"           "curl -s --max-time 5 http://127.0.0.1:11434/api/version || echo 'NO RESPONSE on 127.0.0.1:11434'"
runsh "Installed models (raw)" "curl -s --max-time 10 http://127.0.0.1:11434/api/tags | (python3 -m json.tool 2>/dev/null || cat) || echo 'could not reach API'"
runsh "Installed models (table)" "ollama list 2>&1 | head -40"
runsh "Currently LOADED in VRAM" "curl -s --max-time 5 http://127.0.0.1:11434/api/ps | (python3 -m json.tool 2>/dev/null || cat) || echo 'could not reach API'"
runsh "Ollama service unit"   "systemctl cat ollama 2>/dev/null | head -40 || echo 'no systemd unit (may be started manually or in-container)'"
runsh "Ollama process"        "ps -eo pid,etime,pcpu,pmem,rss,args --sort=-rss 2>/dev/null | grep -i '[o]llama' | grep -v -e discovery.sh -e 'grep -i' | cut -c1-160 | head -8"
runsh "Ollama env vars (names+values are non-secret)" "env | grep -i '^OLLAMA' | sort || echo 'no OLLAMA_* env vars set in this shell'"
runsh "Model storage path & size" "P=\"\${OLLAMA_MODELS:-\$HOME/.ollama/models}\"; echo \"path: \$P\"; [ -d \"\$P\" ] && du -sh \"\$P\" 2>/dev/null && ls -la \"\$P\" | head -10 || echo 'path not found — check the service user'"

sub "Per-model detail — the basis of the model registry (Section 4)"
note "Parsed properly from the API, not grepped. This is what role assignment and VRAM estimates are built from."
run "model registry probe" python3 -I "$WORK/ollama_probe.py" detail

MODEL_COUNT="$(python3 -I "$WORK/ollama_probe.py" count 2>/dev/null || echo 0)"
if [[ "${MODEL_COUNT:-0}" -gt 0 ]]; then
  verdict "Ollama reachable with ${MODEL_COUNT} model(s) installed"
  [[ "${MODEL_COUNT}" -lt 4 ]] && verdict "Only ${MODEL_COUNT} model(s) — collective mode needs at least 3-4 distinct roles filled (see Section 26)"
else
  verdict "!! Ollama not reachable on 127.0.0.1:11434, or zero models installed — Phase 2 cannot start without this"
fi

# ══════════════════════════════════════════════════════════════════════════════
section "8. NETWORK: PORTS & SERVICES"

runsh "Listening sockets" "ss -tulpn 2>/dev/null | grep LISTEN | sort -k5 || netstat -tulpn 2>/dev/null | grep LISTEN"
runsh "Running services"  "systemctl list-units --type=service --state=running --no-pager 2>/dev/null | head -40 || echo 'systemd not available (container?)'"
runsh "Process managers"  "for c in pm2 supervisorctl systemctl docker; do printf '%-16s %s\n' \"\$c\" \"\$(command -v \$c || echo absent)\"; done; echo '---'; pm2 list 2>/dev/null | head -20"
runsh "Reverse proxies"   "for c in nginx caddy apache2 traefik; do printf '%-10s %s\n' \"\$c\" \"\$(command -v \$c || echo absent)\"; done; ls /etc/nginx/sites-enabled/ 2>/dev/null"
runsh "Firewall state (read-only)" "ufw status 2>/dev/null || iptables -S 2>/dev/null | head -20 || echo 'cannot read firewall without privileges — that is fine'"

# ══════════════════════════════════════════════════════════════════════════════
section "9. SUPPORTING SERVICES  (Redis / DB / vector store)"

runsh "Redis"      "command -v redis-server redis-cli 2>/dev/null; redis-cli --no-raw ping 2>&1 | head -2"
runsh "PostgreSQL" "command -v psql postgres 2>/dev/null; pg_isready 2>&1 | head -2"
runsh "pgvector"   "psql -At -c \"select extname from pg_extension where extname='vector'\" 2>/dev/null || echo 'cannot check (no psql access)'"
runsh "Qdrant"     "curl -s --max-time 3 http://127.0.0.1:6333/healthz 2>&1 | head -3 || echo 'not on :6333'"
runsh "SQLite"     "command -v sqlite3 || echo 'sqlite3 CLI absent (python sqlite3 may still work)'"

# ══════════════════════════════════════════════════════════════════════════════
section "10. EXISTING BOSS AI PROJECT"

note "Found by search, not assumed. If the path below is wrong or missing, tell me where BOSS AI lives."

runsh "Searching for the project directory" "
timeout 90 find / -maxdepth 6 \
  \( -path /proc -o -path /sys -o -path /dev -o -path /run -o -path /snap \
     -o -name node_modules -o -name .git -o -name site-packages -o -name __pycache__ -o -name .cache \) -prune \
  -o -type d \( -iname '*boss*ai*' -o -iname '*bossai*' \) -print 2>/dev/null | head -30
echo '--- also: recently modified app-looking dirs in common roots ---'
for r in /root /home /workspace /data /opt /srv /var/www; do
  [ -d \"\$r\" ] && find \"\$r\" -maxdepth 3 -type f \
    \( -name 'package.json' -o -name 'requirements.txt' -o -name 'pyproject.toml' -o -name 'manage.py' -o -name 'docker-compose*.yml' \) \
    2>/dev/null | head -12
done"

runsh "Any Ollama API calls in local code (shows the integration points)" "
for r in /root /home /workspace /data /opt /srv /var/www; do
  [ -d \"\$r\" ] && timeout 45 grep -rIl --exclude-dir={node_modules,.git,venv,.venv,__pycache__,site-packages} \
    -e '11434' -e 'api/generate' -e 'api/chat' -e 'ollama' \"\$r\" 2>/dev/null | head -15
done"

runsh ".env files — KEY NAMES ONLY, no values" "
for r in /root /home /workspace /data /opt /srv /var/www; do
  [ -d \"\$r\" ] && find \"\$r\" -maxdepth 4 -name '.env*' -type f 2>/dev/null | head -10 | while read -r f; do
    echo \"=== \$f\"
    grep -oE '^[[:space:]]*[A-Za-z_][A-Za-z0-9_]*' \"\$f\" 2>/dev/null | tr -d ' ' | sed 's/^/    /' | head -40
  done
done
echo '(values intentionally not printed)'"

# ══════════════════════════════════════════════════════════════════════════════
section "11. EXISTING VIDEO / IMAGE GENERATION SYSTEM"

note "This has **GPU priority over the whole new project**. We must know what it is and how it uses VRAM before designing the arbiter (Section 6) — and we will integrate with it, not replace it."

runsh "Searching for ComfyUI / WebUI / diffusers installs" "
timeout 90 find / -maxdepth 6 \
  \( -path /proc -o -path /sys -o -path /dev -o -path /run -o -path /snap \
     -o -name node_modules -o -name .git -o -name __pycache__ -o -name .cache \) -prune \
  -o -type d \( -iname '*comfy*' -o -iname '*stable-diffusion*' -o -iname '*automatic1111*' -o -iname '*sd-webui*' -o -iname '*forge*' -o -iname '*invokeai*' \) -print 2>/dev/null | head -20"

runsh "Video / image model weights on disk" "
for r in /root /home /workspace /data /opt /srv; do
  [ -d \"\$r\" ] && timeout 60 find \"\$r\" -maxdepth 7 -type f \
    \( -iname '*.safetensors' -o -iname '*.ckpt' -o -iname '*.gguf' \) -size +500M 2>/dev/null \
    | head -25 | while read -r f; do printf '%8s  %s\n' \"\$(du -h \"\$f\" 2>/dev/null | cut -f1)\" \"\$f\"; done
done"

runsh "Known generation ports" "for p in 8188 7860 7861 3000 5000 8000 8080 11434; do printf 'port %-6s ' \"\$p\"; curl -s -o /dev/null -w '%{http_code}\n' --max-time 2 \"http://127.0.0.1:\$p/\" 2>/dev/null || echo 'closed'; done"
runsh "ComfyUI API probe (:8188)" "curl -s --max-time 4 http://127.0.0.1:8188/system_stats | (python3 -m json.tool 2>/dev/null || cat) || echo 'ComfyUI not responding on :8188'"
runsh "Generation-related processes" "ps -eo pid,etime,pcpu,pmem,rss,args --sort=-rss 2>/dev/null | grep -iE '[c]omfy|[w]ebui|[d]iffus|[s]table-diffusion' | grep -v -e discovery.sh -e 'grep -' | cut -c1-160 | head -8"

if curl -s --max-time 4 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
  verdict "ComfyUI is RUNNING on :8188 — Phase 4 must integrate with this instance, not install a second one"
else
  verdict "No ComfyUI detected on :8188 — confirm how your existing video system runs before Phase 4"
fi

# ══════════════════════════════════════════════════════════════════════════════
section "12. INSTALL TARGET CHECK"

runsh "/opt/boss-ai-collective" "ls -la /opt/boss-ai-collective 2>/dev/null || echo 'does not exist yet (expected)'"
runsh "/opt writable by me?"    "[ -w /opt ] && echo 'yes' || echo 'no — root or sudo needed, or install on the persistent volume instead'"
runsh "sudo available?"         "sudo -n true 2>/dev/null && echo 'passwordless sudo available' || echo 'no passwordless sudo (or not needed — we may already be root)'"

# ══════════════════════════════════════════════════════════════════════════════
section "VERDICT — KEY FINDINGS"

out "These are the facts Phase 2 planning depends on:"
out ""
for v in "${VERDICT[@]}"; do
  if [[ "$v" == '!!'* ]]; then out "- ⚠️ **${v#!! }**"; else out "- ${v}"; fi
done
out ""

sub "Questions only you can answer"
out "1. Which mount point is **actually persistent** on your Vast.ai instance? (check the instance settings)"
out "2. Where exactly does BOSS AI live, and how is it started? (systemd / pm2 / docker / manual)"
out "3. What runs your existing **video generation** — ComfyUI, a custom script, or a hosted API?"
out "4. Is this server used by anyone else, or only you?"
out "5. Do you intend commercial use? (it changes which model licences are acceptable)"
out ""

note "Nothing was installed, changed, started or stopped by this script."

printf '\n%s\n' "${C_G}${C_B}  Done.${C_0}"
printf '%s\n'   "  Report written to: ${REPORT}"
printf '%s\n'   "  Next: paste the whole report back into the chat."
printf '%s\n\n' "  Check it first — if anything looks sensitive, remove that part before sharing."
