#!/usr/bin/env bash
#  BOSS AI MODEL V2 — doctor.sh        Build By @Ali
#
#  One command that looks for every problem it knows, fixes the ones that are safe to fix,
#  and prints ONE report (secrets hidden) that you can paste in the chat.
#
#  It checks:   the code (are all fixes in?), script line ends, .env, free disk, GPUs,
#               chat models (where are they? is Ollama looking in that folder?), the BOSS AI
#               server, the model list the dashboard shows, video engines (one per card),
#               the public address, internet, the Hugging Face key, the config files.
#  It fixes:    old code (from /workspace/BossAiV2.zip, or it downloads the zip from your
#               GitHub when there is none), Windows line ends, a broken .env, Ollama looking
#               in the wrong model folder, Ollama / the server / the video engines / the
#               tunnel not running, an empty model list in the dashboard, a
#               BOSS_VIDEO_CARDS line that hides GPUs.
#  It never:    deletes models, data or your settings, pulls models, changes passwords or
#               keys, or runs the installer. (--clean also removes the leftovers it lists, and
#               nothing else.) Your .env is saved in backups/ before it is touched.
#
#  Usage:
#    bash doctor.sh              find, fix what is safe, report          (about 1 minute)
#    bash doctor.sh --check      only find and report, change nothing
#    bash doctor.sh --clean      also remove leftovers: a stray BossAi-main folder, pip cache
#    bash doctor.sh --no-restart fix, but do not restart the BOSS AI server
#    bash doctor.sh --no-download  never download the zip from GitHub
#    bash doctor.sh --quick      skip the slower checks
#  The report is saved in logs/doctor-<time>.txt - paste it in the chat.
#
#  Works on its own, so you can upload just this file and run it.

usage() {
  cat <<'EOF'
Usage:
  bash doctor.sh                find, fix what is safe, report
  bash doctor.sh --check        only find and report, change nothing
  bash doctor.sh --clean        also remove leftovers (a stray BossAi-main folder, pip cache)
  bash doctor.sh --no-restart   fix, but do not restart the BOSS AI server
  bash doctor.sh --no-download  never download the zip from GitHub
  bash doctor.sh --quick        skip the slower checks
EOF
}

CHECK=0; CLEAN=0; RESTART=1; DOWNLOAD=1; QUICK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK=1 ;;
    --clean) CLEAN=1 ;;
    --no-restart) RESTART=0 ;;
    --no-download) DOWNLOAD=0 ;;
    --quick) QUICK=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

ZIP_URL="https://github.com/BossAi4U/BossAi/archive/refs/heads/main.zip"
MIN_DISK_GB=5

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
P=""
for c in "${BOSS_DIR:-}" "$HERE" /workspace/BossAiModel; do
  if [ -n "$c" ] && [ -f "$c/app/main.py" ]; then P="$c"; break; fi
done
if [ -z "$P" ]; then
  c="$(find /workspace /root /home /opt -maxdepth 3 -path '*/app/main.py' -not -path '*/BossAi-main/*' 2>/dev/null | head -1)"
  [ -n "$c" ] && P="$(dirname "$(dirname "$c")")"
fi

have() { command -v "$1" >/dev/null 2>&1; }
line() { printf '%s\n' "$*"; }
say()  { printf '  %s\n' "$*"; }
sec()  { printf '\n== %s ==\n' "$*"; }

PY=python3
[ -n "$P" ] && [ -x "$P/venv/bin/python" ] && PY="$P/venv/bin/python"
ENV="${P:-.}/.env"
TS="$(date +%Y%m%d-%H%M%S)"

# Everything printed goes through strip_ansi and redact: secrets never reach the screen or the file.
strip_ansi() { sed -u -E 's/\x1b\[[0-9;?]*[A-Za-z]//g'; }
redact() {
  sed -u -E \
    -e 's/(Authorization:[[:space:]]*Bearer[[:space:]]+)[^[:space:]]+/\1<hidden>/Ig' \
    -e 's/(API[ _-]?KEYS?[A-Za-z_]*[=:][[:space:]]*"?)[^[:space:]]+/\1<hidden>/Ig' \
    -e 's/((PASSWORD|PASSWD|SECRET|TOKEN|ACCESS_KEY)[A-Za-z_]*"?[[:space:]]*[=:][[:space:]]*"?)[^[:space:]",;]+/\1<hidden>/Ig' \
    -e 's/\b(hf|ghp|gho|ghs|github_pat|sk|boss)[-_][A-Za-z0-9_-]{16,}/<secret>/g' \
    -e 's/eyJ[A-Za-z0-9_.-]{20,}/<secret>/g' \
    -e 's#https?://[A-Za-z0-9-]+\.trycloudflare\.com#https://<tunnel>.trycloudflare.com#g'
}

# ---- what was found / fixed / left for you -----------------------------------------------
FOUND=0; FIXED=0
R_FIXED=(); R_OPEN=()
NEED_RESTART=0
NGPU=0
OLLAMA_COUNT=0
STORES=""
ENV_SAVED=0

ok()    { line "  ok      $*"; }
note()  { line "  note    $*"; }
found() { FOUND=$((FOUND + 1)); line "  PROBLEM $*"; }
fixed() { FIXED=$((FIXED + 1)); R_FIXED+=("$*"); line "  FIXED   $*"; }
needs_you() { R_OPEN+=("$*"); line "  OPEN    $*"; }

# jget <json> <python expression using d>   prints nothing on any error
jget() {
  printf '%s' "$1" | "$PY" -c 'import sys, json
try:
    d = json.load(sys.stdin)
    print(eval(sys.argv[1]))
except Exception:
    pass' "$2" 2>/dev/null
}

env_get() { grep -E "^$1=" "$ENV" 2>/dev/null | tail -1 | cut -d= -f2- | tr -d "\"' \r"; }

env_backup() {
  [ "$ENV_SAVED" -eq 1 ] && return 0
  [ -f "$ENV" ] || return 0
  mkdir -p "$P/backups"
  cp -p "$ENV" "$P/backups/doctor-env-$TS" 2>/dev/null && chmod 600 "$P/backups/doctor-env-$TS" 2>/dev/null
  ENV_SAVED=1
  say "(.env saved as backups/doctor-env-$TS before it is changed)"
}

# env_set NAME value  - replaces the line (or adds it); the file keeps its owner and mode
env_set() {
  local tmp before after
  env_backup
  tmp="$(mktemp)" || return 1
  grep -vE "^$1=" "$ENV" > "$tmp" 2>/dev/null
  # never write a .env that lost lines other than the old copy of this setting
  before="$(wc -l < "$ENV" 2>/dev/null | tr -d ' ')"
  after="$(wc -l < "$tmp" 2>/dev/null | tr -d ' ')"
  if [ "${after:-0}" -lt $(( ${before:-0} - 3 )) ]; then
    rm -f "$tmp"
    say ".env was left as it is (the new copy looked wrong)"
    return 1
  fi
  printf '%s=%s\n' "$1" "$2" >> "$tmp"
  cat "$tmp" > "$ENV"
  rm -f "$tmp"
  chmod 600 "$ENV" 2>/dev/null
}

# env_off NAME  - turns the line into a comment (the old value stays readable in it)
env_off() {
  env_backup
  sed -i -E "s/^($1=.*)$/# (doctor: off) \1/" "$ENV"
}

disk_free_gb() { df -P "$1" 2>/dev/null | awk 'NR==2{printf "%d", $4/1048576}'; }

# quiet_run <lines> <command...>: runs it with its output going to a file (a program that keeps
# running in the background cannot hold this script up), then shows the last lines, without
# anything that looks like a password, key or address
quiet_run() {
  local n="$1" t rc
  shift
  t="$(mktemp)" || return 1
  "$@" >"$t" 2>&1 </dev/null
  rc=$?
  grep -viE 'pass|secret|token|key|user|trycloudflare|dashboard|address' "$t" | tail -n "$n" | sed 's/^ */    /'
  rm -f "$t"
  return "$rc"
}
http_code() { timeout 25 curl -s -o /dev/null -L -m 15 -w '%{http_code}' "$1" 2>/dev/null; }

# ---- 1. the code ---------------------------------------------------------------------------
MARKS=(
  "_common.sh|git_clone()|git downloads cannot hang for ever"
  "app/video_setup.py|_STOP_GRACE_S|the Stop button ends the whole install"
  "app/resource_manager.py|spread over|a big chat model uses several cards"
  "app/resource_manager.py|resident_probe|a loaded chat model is not counted twice"
  "app/resource_manager.py|_committed_per_card|every GPU answers chat at the same time"
  "app/ollama_client.py|ThinkStripper|a thinking model cannot answer empty"
  "app/deliverables.py|FILES_NOTE|chat can hand over files and ZIPs"
  "app/multimodal/comfyui_client.py|_fill_missing_inputs|a ComfyUI node that gained inputs (RIFE) still works"
  "app/static/dashboard.js|swapInPlace|the dashboard does not blink on refresh"
  "config/model_catalog.json|ltx25-video|LTX-2.5 is listed on the Models page"
  "install.sh|what takes the space here|the installer says what fills a full disk"
)

missing_marks() {
  local m f t l
  for m in "${MARKS[@]}"; do
    f="${m%%|*}"; t="${m#*|}"; l="${t#*|}"; t="${t%%|*}"
    grep -qF -- "$t" "$P/$f" 2>/dev/null || printf '%s\n' "$l"
  done
}

find_zip() {
  local z
  for z in /workspace/BossAiV2.zip "$P/../BossAiV2.zip" "${HOME:-/root}/BossAiV2.zip"; do
    if [ -f "$z" ]; then printf '%s' "$z"; return 0; fi
  done
  return 1
}

DL_ZIP=""
download_zip() {
  local tmp dest
  DL_ZIP=""
  have curl || return 1
  tmp="$(mktemp)" || return 1
  if ! curl -fL --connect-timeout 20 --max-time 300 -o "$tmp" "$ZIP_URL" 2>/dev/null; then
    rm -f "$tmp"; return 1
  fi
  if ! "$PY" - "$tmp" <<'PYEOF'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
assert z.testzip() is None
assert any(n.endswith("app/main.py") for n in z.namelist())
assert any(n.endswith("/fix.sh") for n in z.namelist())
PYEOF
  then
    rm -f "$tmp"; return 1
  fi
  dest=/workspace/BossAiV2.zip
  [ -w /workspace ] || dest="$P/../BossAiV2.zip"
  mv -f "$tmp" "$dest" || { rm -f "$tmp"; return 1; }
  chmod 644 "$dest" 2>/dev/null
  DL_ZIP="$dest"
  return 0
}

# the fix.sh INSIDE the zip does the work: backup, keeps your settings, copies the new files
run_zip_fix() {
  local z="$1" tmp fx
  tmp="$(mktemp -d)" || return 1
  if have unzip; then unzip -q -o "$z" -d "$tmp" 2>/dev/null; else "$PY" -m zipfile -e "$z" "$tmp" 2>/dev/null; fi
  fx="$(find "$tmp" -maxdepth 3 -name fix.sh | head -1)"
  if [ -z "$fx" ]; then
    say "that zip has no fix.sh in it"
    rm -rf "$tmp"; return 1
  fi
  say "installing the code from $z ($(date -r "$z" '+%Y-%m-%d %H:%M' 2>/dev/null))"
  BOSS_DIR="$P" bash "$fx" --no-token --no-restart --zip "$z" 2>&1 | grep -E 'copied|could not|not found|ERROR|backup|saved' | sed 's/^ */    /'
  rm -rf "$tmp"
  return 0
}

chk_code() {
  local miss n z
  miss="$(missing_marks)"
  if [ -z "$miss" ]; then ok "all ${#MARKS[@]} known fixes are in this code"; return; fi
  n="$(printf '%s\n' "$miss" | grep -c .)"
  found "this server runs OLD code: ${n} of ${#MARKS[@]} fixes are missing"
  printf '%s\n' "$miss" | sed 's/^/            missing: /'
  if [ "$CHECK" -eq 1 ]; then needs_you "update the code: bash doctor.sh   (without --check)"; return; fi

  z="$(find_zip)" || z=""
  if [ -n "$z" ]; then run_zip_fix "$z"; fi
  miss="$(missing_marks)"
  if [ -n "$miss" ] && [ "$DOWNLOAD" -eq 1 ]; then
    say "downloading the latest code from GitHub (about 1 MB)..."
    if download_zip; then
      say "saved as $DL_ZIP"
      run_zip_fix "$DL_ZIP"
    else
      say "the download did not work (no internet, or GitHub is slow)"
    fi
  fi
  miss="$(missing_marks)"
  if [ -z "$miss" ]; then
    fixed "the code is up to date now (your config/*.yaml and .env were kept)"
    NEED_RESTART=1
  else
    needs_you "the code is still old (missing: $(printf '%s' "$miss" | tr '\n' ';')). GitHub may not have the new files yet: upload them, then run  bash doctor.sh  again"
  fi
}

# ---- 2. script line ends --------------------------------------------------------------------
chk_scripts() {
  local f bad="" n
  for f in "$P"/*.sh; do
    [ -f "$f" ] || continue
    if grep -q $'\r' "$f" 2>/dev/null; then bad="$bad $(basename "$f")"; fi
  done
  if [ -z "$bad" ]; then ok "script files have normal line ends"; return; fi
  found "Windows line ends (CRLF) in:${bad}  (bash cannot run those)"
  if [ "$CHECK" -eq 1 ]; then needs_you "bash doctor.sh will strip them"; return; fi
  for f in $bad; do sed -i 's/\r$//' "$P/$f"; done
  chmod +x "$P"/*.sh 2>/dev/null
  n=0; for f in "$P"/*.sh; do grep -q $'\r' "$f" 2>/dev/null && n=$((n + 1)); done
  if [ "$n" -eq 0 ]; then fixed "line ends repaired in:${bad}"; else needs_you "line ends could not be repaired"; fi
}

# ---- 3. .env ------------------------------------------------------------------------------------
chk_env() {
  local odd key v
  if [ ! -f "$ENV" ]; then
    found "there is no .env file"
    needs_you "the installer creates it: bash install.sh  (only if this server was never installed)"
    return
  fi
  ok ".env exists: $(grep -cE '^[A-Za-z_][A-Za-z0-9_]*=' "$ENV") settings"
  if grep -q $'\r' "$ENV" 2>/dev/null; then
    found ".env has Windows line ends"
    if [ "$CHECK" -eq 0 ]; then env_backup; sed -i 's/\r$//' "$ENV"; fixed ".env line ends repaired"; fi
  fi
  odd="$(grep -nvE '^[[:space:]]*(#|$|(export[[:space:]]+)?[A-Za-z_][A-Za-z0-9_]*=)' "$ENV" | cut -d: -f1 | tr '\n' ' ')"
  if [ -n "$odd" ]; then
    found ".env line(s) ${odd}are not NAME=value (a key pasted without its name?)"
    if [ "$CHECK" -eq 0 ] && [ -f "$P/fix.sh" ]; then
      bash "$P/fix.sh" --no-token --no-restart 2>&1 | grep -E 'removed|clean|not NAME' | sed 's/^ */    /'
      odd="$(grep -nvE '^[[:space:]]*(#|$|(export[[:space:]]+)?[A-Za-z_][A-Za-z0-9_]*=)' "$ENV" | cut -d: -f1 | tr '\n' ' ')"
      if [ -z "$odd" ]; then fixed ".env cleaned (backup in backups/)"; NEED_RESTART=1; else needs_you "open .env with nano and fix line(s) ${odd}"; fi
    else
      needs_you "open .env with nano and fix line(s) ${odd}"
    fi
  fi
  key="$(env_get BOSS_API_KEYS)"
  if [ -z "$key" ]; then
    note "BOSS_API_KEYS is empty in .env: the dashboard login works, scripts cannot call the API"
  fi
  v="$(env_get BOSS_GPU_ENABLED | tr 'A-Z' 'a-z')"
  case "$v" in
    false|0|no|off)
      found "BOSS_GPU_ENABLED=${v} in .env: VRAM tracking is off, so cards are not used smartly"
      if [ "$CHECK" -eq 0 ]; then env_off BOSS_GPU_ENABLED; NEED_RESTART=1; fixed "BOSS_GPU_ENABLED switched off in .env -> GPU tracking is on again"; fi
      ;;
  esac
}

# ---- 4. disk -----------------------------------------------------------------------------------
chk_disk() {
  local free mount d freed1 freed2 now
  free="$(disk_free_gb "$P")"
  mount="$(df -P "$P" 2>/dev/null | awk 'NR==2{print $6}')"
  line "  free: ${free:-?} GB on ${mount:-?}   (the project lives there; the installer wants at least ${MIN_DISK_GB} GB)"
  if [ -n "$free" ] && [ "$free" -lt "$MIN_DISK_GB" ]; then
    found "the disk is almost full: ${free} GB free on ${mount}"
    line "  what takes the space (largest first):"
    timeout 60 du -xh --max-depth=2 "$(dirname "$P")" 2>/dev/null | sort -rh | head -10 | sed 's/^/     /'
    line "  the biggest single files in the project (over 500 MB, largest first):"
    timeout 120 find "$P" -xdev -type f -size +500M -printf '%s\t%p\n' 2>/dev/null | sort -rn | head -25 \
      | awk -F'\t' -v p="$P/" '{ f = $2; if (index(f, p) == 1) f = substr(f, length(p) + 1); printf "     %6.1f GB  %s\n", $1 / 1073741824, f }'
    line "  how to read it:"
    line "     data/ollama-models/...   chat models. Remove one with:  ollama rm <name>   (never delete these files by hand)"
    line "     comfyui/models/...       video and image models. They can be downloaded again from the Models page"
    line "     models/...               models saved by the Model Hub (Hugging Face). Same: they can be downloaded again"
    line "     studio/, comfyui/output  videos you made. Download the ones you want to keep first"
  else
    ok "enough free disk"
  fi

  # leftovers that are safe to remove
  LEFT=()
  for d in "$P/BossAi-main" /workspace/BossAi-main; do
    [ -f "$d/app/main.py" ] && [ "$d" != "$P" ] && LEFT+=("$d")
  done
  # pip's download cache is only worth mentioning when it is big (100 MB or more)
  if [ "$(du -sm "${HOME:-/root}/.cache/pip" 2>/dev/null | cut -f1)" -ge 100 ] 2>/dev/null; then
    LEFT+=("${HOME:-/root}/.cache/pip")
  fi
  if [ "${#LEFT[@]}" -gt 0 ]; then
    for d in "${LEFT[@]}"; do line "     leftover: $d  ($(du -sh "$d" 2>/dev/null | cut -f1))"; done
    if [ "$CLEAN" -eq 1 ] && [ "$CHECK" -eq 0 ]; then
      freed1="$(disk_free_gb "$P")"
      for d in "${LEFT[@]}"; do
        case "$d" in
          */BossAi-main|*/.cache/pip) rm -rf "$d" ;;
        esac
      done
      freed2="$(disk_free_gb "$P")"
      fixed "leftovers removed; free disk went from ${freed1} GB to ${freed2} GB"
    else
      note "these can go: bash doctor.sh --clean   (removes only the folders listed above)"
    fi
  fi
  now="$(disk_free_gb "$P")"
  if [ -n "$now" ] && [ "$now" -lt "$MIN_DISK_GB" ]; then
    needs_you "only ${now} GB free: remove chat models you do not use (ollama rm <name>) or video models in comfyui/models/; the list above shows where the space went"
  fi
}

# ---- 5. GPUs -----------------------------------------------------------------------------------
chk_gpu() {
  if ! have nvidia-smi; then
    found "nvidia-smi is not installed: no GPU is visible"
    needs_you "this instance has no usable GPU driver; check the instance type on Vast.ai"
    return
  fi
  NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
  if [ "${NGPU:-0}" -lt 1 ]; then
    found "nvidia-smi sees no GPU"
    needs_you "the GPU is not visible to this container: restart the instance from Vast.ai"
    return
  fi
  ok "${NGPU} GPU(s) visible"
  timeout 20 nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/     /'
}

# ---- 6. Ollama and the chat models ----------------------------------------------------------
oll_url() {
  local a="${OLLAMA_HOST:-}"
  [ -n "$a" ] || a="$(env_get OLLAMA_HOST)"
  a="${a:-127.0.0.1:11434}"
  case "$a" in http*) printf '%s' "$a" ;; *) printf 'http://%s' "$a" ;; esac
}
oll_up() { curl -fsS -m 4 "$OURL/api/version" >/dev/null 2>&1; }
oll_count() {
  local n
  n="$(jget "$(curl -s -m 10 "$OURL/api/tags" 2>/dev/null)" 'len(d.get("models") or [])')"
  printf '%s' "${n:-0}"
}
ollama_pids() { ps -eo pid=,args= 2>/dev/null | awk '$2 ~ /(^|\/)ollama$/ && $3 == "serve" {print $1}'; }

# every folder that looks like an Ollama model store: "<number of models><TAB><folder>"
scan_stores() {
  local d base n
  STORES=""
  while IFS= read -r d; do
    base="$(dirname "$d")"
    [ -d "$base/blobs" ] || continue
    n="$(find "$d" -type f 2>/dev/null | wc -l | tr -d ' ')"
    [ "${n:-0}" -gt 0 ] || continue
    STORES="${STORES}${n}"$'\t'"$(readlink -f "$base" 2>/dev/null || printf '%s' "$base")"$'\n'
  done < <(timeout 90 find /workspace /root /home /usr/share /var/lib /opt /data /persistent /mnt "$P" -maxdepth 7 -type d -name manifests 2>/dev/null | sort -u)
  STORES="$(printf '%s' "$STORES" | sort -u)"
}

store_count() {
  local r
  r="$(readlink -f "$1" 2>/dev/null || printf '%s' "$1")"
  printf '%s\n' "$STORES" | awk -F'\t' -v p="$r" '$2 == p {print $1; f = 1} END {if (!f) print 0}'
}

# the folder ollama.sh would pick when it starts Ollama (same order as in ollama.sh)
expected_store() {
  local v
  v="$(env_get OLLAMA_MODELS)"
  if [ -n "$v" ]; then printf '%s' "$v"; return; fi
  if [ -n "${OLLAMA_MODELS:-}" ]; then printf '%s' "$OLLAMA_MODELS"; return; fi
  if [ -d "$P/data/ollama-models" ]; then printf '%s' "$P/data/ollama-models"; return; fi
  if [ -n "$(ls -A "${HOME:-/root}/.ollama/models/blobs" 2>/dev/null)" ]; then printf '%s' "${HOME:-/root}/.ollama/models"; return; fi
  if [ -n "$(ls -A /usr/share/ollama/.ollama/models/blobs 2>/dev/null)" ]; then printf '%s' /usr/share/ollama/.ollama/models; return; fi
  printf '%s' "$P/data/ollama-models"
}

# the folder the RUNNING Ollama reads models from (or the one it will use when it starts)
active_store() {
  local pid v owner home
  pid="$(ollama_pids | head -1)"
  if [ -z "$pid" ]; then expected_store; return; fi
  v="$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^OLLAMA_MODELS=//p' | head -1)"
  if [ -z "$v" ]; then
    owner="$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')"
    home="$(getent passwd "$owner" 2>/dev/null | cut -d: -f6)"
    [ "$owner" = ollama ] && home="/usr/share/ollama"
    v="${home:-${HOME:-/root}}/.ollama/models"
  fi
  printf '%s' "$v"
}

stop_ollama() {
  local pids i alive p
  pids="$(ollama_pids | tr '\n' ' ')"
  [ -n "${pids// /}" ] || return 0
  kill -TERM $pids 2>/dev/null
  for i in 1 2 3 4 5 6 7 8 9 10; do
    alive=""; for p in $pids; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
    [ -z "$alive" ] && return 0
    sleep 1
  done
  kill -KILL $alive 2>/dev/null
  sleep 1
}

start_ollama() {
  local i
  [ -f "$P/ollama.sh" ] || { say "ollama.sh is missing"; return 1; }
  quiet_run 6 bash "$P/ollama.sh" --start-only --no-install
  for i in $(seq 1 20); do oll_up && return 0; sleep 2; done
  return 1
}

chk_ollama() {
  local active act_n best best_n want old before after n d
  OURL="$(oll_url)"
  if ! have ollama; then
    found "Ollama (the chat engine) is not installed"
    needs_you "install it: bash ollama.sh --start-only   (about 2 GB; check the free disk first)"
    return
  fi
  scan_stores
  line "  model folders found on this server (number of models, folder, size):"
  if [ -z "$STORES" ]; then
    line "     none"
  else
    printf '%s\n' "$STORES" | while IFS=$'\t' read -r n d; do
      [ -n "$d" ] || continue
      line "     ${n}  ${d}  ($(timeout 30 du -sh "$d" 2>/dev/null | cut -f1))"
    done
  fi
  active="$(active_store)"
  act_n="$(store_count "$active")"
  best="$(printf '%s\n' "$STORES" | sort -t$'\t' -k1,1nr | head -1 | cut -f2)"
  best_n="$(printf '%s\n' "$STORES" | sort -t$'\t' -k1,1nr | head -1 | cut -f1)"
  best_n="${best_n:-0}"
  if oll_up; then
    before="$(oll_count)"
    line "  Ollama is running and uses ${active} (${act_n} model(s) there; it lists ${before})"
  else
    before=0
    line "  Ollama is NOT running; it would use ${active} (${act_n} model(s) there)"
  fi

  want=""
  if [ -n "$best" ] && [ "$best_n" -gt "$act_n" ] 2>/dev/null; then
    found "Ollama looks in ${active} (${act_n} model(s)), but ${best} holds ${best_n}"
    want="$best"
  fi
  if [ -n "$want" ]; then
    if [ "$CHECK" -eq 1 ]; then
      needs_you "bash doctor.sh would point Ollama at ${want} (OLLAMA_MODELS in .env)"
    else
      old="$(env_get OLLAMA_MODELS)"
      if ! env_set OLLAMA_MODELS "$want"; then
        needs_you "could not write OLLAMA_MODELS=${want} into .env: add that line by hand (nano .env), then bash ollama.sh --start-only"
        return
      fi
      say ".env now has OLLAMA_MODELS=${want}   (before: ${old:-not set}; to undo, put that back)"
      say "restarting Ollama on that folder (a running download would stop)"
      stop_ollama
      start_ollama
      after="$(active_store)"
      if [ "$(readlink -f "$after" 2>/dev/null)" = "$(readlink -f "$want" 2>/dev/null)" ] && oll_up; then
        n="$(oll_count)"
        fixed "Ollama now reads ${want}: ${n} model(s) listed (before: ${before}); nothing was deleted or moved"
      else
        needs_you "Ollama did not restart on ${want}. Something else may start it (a service). Look at: tail -n 30 ${P}/logs/ollama.log"
      fi
    fi
  elif ! oll_up; then
    found "Ollama is not running"
    if [ "$CHECK" -eq 1 ]; then
      needs_you "start it: bash ollama.sh --start-only --no-install"
    elif start_ollama; then
      fixed "Ollama started: $(oll_count) model(s) listed"
    else
      needs_you "Ollama does not start. See: tail -n 30 ${P}/logs/ollama.log"
    fi
  fi

  if oll_up; then
    OLLAMA_COUNT="$(oll_count)"
    if [ "$OLLAMA_COUNT" -gt 0 ]; then
      ok "Ollama lists ${OLLAMA_COUNT} model(s):"
      jget "$(curl -s -m 10 "$OURL/api/tags" 2>/dev/null)" '"\n".join("     %s  %.1f GB" % (m.get("name"), (m.get("size") or 0) / 1e9) for m in (d.get("models") or [])[:25])'
    else
      found "Ollama is running but lists NO models"
      if [ "$best_n" -gt 0 ]; then
        needs_you "models exist in ${best} but Ollama does not list them; run  bash doctor.sh  again, or ask for help with the report"
      else
        needs_you "no chat model exists anywhere on this server: open the dashboard -> Model Hub -> Pull to GPU server, or: bash ollama.sh --models qwen3:14b   (needs free disk)"
      fi
    fi
  fi
}

# ---- 7. GPU limit lines in .env ------------------------------------------------------------
chk_cards() {
  local cap
  cap="$(env_get BOSS_VIDEO_CARDS)"
  if [ -n "$cap" ] && [ "${NGPU:-0}" -gt 1 ] 2>/dev/null && [ "$cap" -lt "$NGPU" ] 2>/dev/null; then
    found "BOSS_VIDEO_CARDS=${cap} limits BOSS AI to ${cap} of the ${NGPU} GPUs"
    if [ "$CHECK" -eq 0 ]; then
      env_off BOSS_VIDEO_CARDS
      NEED_RESTART=1
      fixed "BOSS_VIDEO_CARDS line switched off in .env (it was ${cap}); all ${NGPU} GPUs will be used after the restart"
    else
      needs_you "bash doctor.sh would switch the BOSS_VIDEO_CARDS line off"
    fi
  elif [ "${NGPU:-0}" -gt 1 ] 2>/dev/null; then
    ok "no limit on the number of GPUs in .env"
  fi
}

# ---- 8. the BOSS AI server -------------------------------------------------------------------
BASE=""; PORT=""
set_base() { PORT="$(env_get BOSS_SERVER_PORT)"; PORT="${PORT:-8713}"; BASE="http://127.0.0.1:${PORT}"; }
health_json() { curl -s -m 8 "$BASE/health" 2>/dev/null; }
wait_health() {
  local i n=$(( $1 / 2 ))
  for i in $(seq 1 "$n"); do [ -n "$(health_json)" ] && return 0; sleep 2; done
  return 1
}

restart_server() {
  say "restarting BOSS AI (the dashboard is off for a few seconds)..."
  quiet_run 8 bash "$P/restart.sh"
  wait_health 90
}

# why the server will not start: try to import it, and say what is wrong
server_why() {
  local out mod free
  out="$(cd "$P" && timeout 180 "$PY" -c 'import app.main' 2>&1 | tail -n 8)"
  if [ -z "$out" ]; then say "the program imports without error"; return 1; fi
  line "  the program fails to load:"
  printf '%s\n' "$out" | cut -c1-200 | sed 's/^/     /'
  mod="$(printf '%s' "$out" | sed -n "s/.*No module named '\\([A-Za-z0-9_]*\\).*/\\1/p" | tail -1)"
  if [ -n "$mod" ] && [ -f "$P/requirements.txt" ]; then
    free="$(disk_free_gb "$P")"
    if [ "${free:-0}" -lt 2 ]; then needs_you "a Python package (${mod}) is missing and the disk is too full to install it"; return 1; fi
    say "installing the missing packages (pip install -r requirements.txt)..."
    timeout 900 "$PY" -m pip install -q -r "$P/requirements.txt" 2>&1 | tail -n 3 | sed 's/^/     /'
    return 0
  fi
  return 1
}

chk_server() {
  local h st probs errs
  set_base
  h="$(health_json)"
  if [ -n "$h" ] && [ "$NEED_RESTART" -eq 0 ]; then
    ok "BOSS AI answers on port ${PORT}"
  elif [ -n "$h" ]; then
    note "BOSS AI answers, but it must restart to use the changes made above"
    if [ "$CHECK" -eq 1 ] || [ "$RESTART" -eq 0 ]; then
      needs_you "restart it: bash restart.sh"
    else
      restart_server
      h="$(health_json)"
      if [ -n "$h" ]; then fixed "BOSS AI restarted with the new code and settings"; else found "BOSS AI did not come back after the restart"; fi
    fi
  else
    found "the BOSS AI server does not answer on port ${PORT}"
    if [ "$CHECK" -eq 1 ] || [ "$RESTART" -eq 0 ]; then
      needs_you "start it: bash restart.sh"
    else
      restart_server
      h="$(health_json)"
      if [ -z "$h" ]; then
        server_why && { restart_server; h="$(health_json)"; }
      fi
      if [ -n "$h" ]; then
        fixed "BOSS AI is running again"
      else
        needs_you "BOSS AI does not start. Send the report; the last log lines are above or in: tail -n 40 ${P}/logs/server.log"
        [ -f "$P/logs/server.log" ] && { line "  last lines of logs/server.log:"; tail -n 12 "$P/logs/server.log" | cut -c1-200 | sed 's/^/     /'; }
      fi
    fi
  fi
  [ -n "$h" ] || return 0
  st="$(jget "$h" 'd.get("status")')"
  probs="$(jget "$h" '"; ".join(map(str, d.get("checks", {}).get("problems") or []))')"
  errs="$(jget "$h" '"; ".join(map(str, d.get("checks", {}).get("startup_errors") or []))')"
  line "  version $(jget "$h" 'd.get("version")'), health: ${st:-?}"
  if [ "$st" != "ok" ] || [ -n "$probs" ]; then
    found "BOSS AI reports: ${st:-?} ${probs:+- $probs}"
    needs_you "BOSS AI health is not 'ok' (${probs:-no detail}); see the lines above, then send the report"
  fi
  if [ -n "$errs" ]; then
    found "BOSS AI had errors while starting: ${errs}"
    needs_you "startup errors: ${errs}"
  fi
}

# api_call GET|POST /path   (the key is given to curl on its standard input, never in the process list)
api_call() {
  local key extra=()
  key="$(env_get BOSS_API_KEYS | cut -d, -f1)"
  [ "$1" = POST ] && extra=(-d '')
  if [ -n "$key" ]; then
    printf 'header = "X-API-Key: %s"\n' "$key" | curl -s -m 40 -X "$1" "${extra[@]}" -K - -w '\n%{http_code}' "$BASE$2" 2>/dev/null
  else
    curl -s -m 40 -X "$1" "${extra[@]}" -w '\n%{http_code}' "$BASE$2" 2>/dev/null
  fi
}

# ---- 9. the model list the dashboard shows ----------------------------------------------------
read_models() {   # sets M_CODE M_BODY M_N M_ERR
  local out
  out="$(api_call GET /v1/models)"
  M_CODE="${out##*$'\n'}"
  M_BODY="${out%$'\n'*}"
  M_N="$(jget "$M_BODY" 'len(d.get("data") or [])')"
  M_ERR="$(jget "$M_BODY" 'd.get("discovery_error") or ""')"
}

chk_models() {
  local roles
  if [ -z "$(health_json)" ]; then note "skipped: the server does not answer"; return; fi
  read_models
  case "$M_CODE" in
    200) ;;
    401|403)
      found "the API key saved in .env is rejected by the server (HTTP ${M_CODE})"
      needs_you "BOSS_API_KEYS in .env does not match the running server: bash restart.sh, or bash access.sh to see the current key"
      return ;;
    *)
      found "the model list cannot be read (HTTP ${M_CODE:-none})"
      needs_you "GET /v1/models failed: send the report"
      return ;;
  esac
  line "  models the dashboard knows: ${M_N:-0}   (Ollama lists ${OLLAMA_COUNT})"
  roles="$(jget "$M_BODY" '", ".join("%s=%s" % (k, v) for k, v in (d.get("roles") or {}).items())')"
  [ -n "$roles" ] && line "  roles: ${roles}"
  [ -n "$M_ERR" ] && line "  discovery error: ${M_ERR}"
  if { [ "${M_N:-0}" -eq 0 ] && [ "$OLLAMA_COUNT" -gt 0 ]; } 2>/dev/null || [ -n "$M_ERR" ]; then
    found "the dashboard shows ${M_N:-0} model(s) but Ollama has ${OLLAMA_COUNT}${M_ERR:+ (error: $M_ERR)}"
    if [ "$CHECK" -eq 1 ]; then needs_you "bash doctor.sh would ask the server to look for the models again"; return; fi
    api_call POST /v1/models/rediscover >/dev/null
    read_models
    if [ "${M_N:-0}" -gt 0 ] 2>/dev/null && [ -z "$M_ERR" ]; then
      fixed "the server looked for models again: the dashboard knows ${M_N} now. Press Ctrl+F5 in the browser"
    else
      needs_you "after looking again the dashboard still knows ${M_N:-0} model(s)${M_ERR:+; error: $M_ERR}. Send the report"
    fi
  elif [ "${M_N:-0}" -lt "$OLLAMA_COUNT" ] 2>/dev/null; then
    # fewer than Ollama has can be normal (a model for embeddings only is not a chat model)
    [ "$CHECK" -eq 1 ] || api_call POST /v1/models/rediscover >/dev/null
    read_models
    note "the dashboard lists ${M_N:-0} of the ${OLLAMA_COUNT} Ollama models (the others may be embedding-only models)"
  else
    ok "the dashboard knows every model Ollama has"
  fi
}

# ---- 10. video ------------------------------------------------------------------------------------
chk_video() {
  local exp cap eng out
  if [ ! -f "$P/data/video.ready" ]; then
    note "video is not set up here (dashboard -> Video Studio -> Setup video); nothing to check"
    return
  fi
  exp="${NGPU:-0}"
  cap="$(env_get BOSS_VIDEO_CARDS)"
  if [ -n "$cap" ] && [ "$cap" -gt 0 ] 2>/dev/null && [ "$cap" -lt "$exp" ] 2>/dev/null; then exp="$cap"; fi
  eng="$(ps -eo args= 2>/dev/null | grep -c '[c]omfyui/ComfyUI/main.py')"
  if [ "${eng:-0}" -ge "$exp" ] 2>/dev/null && [ "$exp" -gt 0 ]; then ok "${eng} video engine(s) running (one per card, ${exp} expected)"; return; fi
  found "only ${eng:-0} of ${exp} video engines are running (one per card)"
  if [ "$CHECK" -eq 1 ]; then needs_you "start them: bash video.sh start"; return; fi
  say "starting the video engines (this can take a few minutes)..."
  quiet_run 8 timeout 600 bash "$P/video.sh" start
  eng="$(ps -eo args= 2>/dev/null | grep -c '[c]omfyui/ComfyUI/main.py')"
  if [ "${eng:-0}" -ge "$exp" ] 2>/dev/null; then
    fixed "video engines started: ${eng} of ${exp}"
  else
    needs_you "only ${eng:-0} of ${exp} video engines run. Last lines of the engine logs are below; send the report"
    for out in "$P"/logs/comfyui*.log; do
      [ -s "$out" ] || continue
      line "  -- ${out#$P/}"
      tail -n 6 "$out" | tr '\r' '\n' | cut -c1-200 | sed 's/^/     /'
    done
  fi
}

# ---- 11. the public address -------------------------------------------------------------------
chk_tunnel() {
  local n
  if [ -f "$P/data/tunnel.stopped" ]; then note "the public address was stopped on purpose (open it again: bash tunnel.sh start)"; return; fi
  n="$(ps -eo args= 2>/dev/null | grep -c '[c]loudflared')"
  if [ "${n:-0}" -gt 0 ]; then ok "the Cloudflare tunnel is running"; return; fi
  found "the Cloudflare tunnel is not running (the public address does not open)"
  if [ "$CHECK" -eq 1 ] || [ ! -f "$P/tunnel.sh" ]; then needs_you "start it: bash tunnel.sh start"; return; fi
  quiet_run 5 bash "$P/tunnel.sh" start
  n="$(ps -eo args= 2>/dev/null | grep -c '[c]loudflared')"
  if [ "${n:-0}" -gt 0 ]; then
    fixed "the tunnel is running again. The free address changes each time: show it with  bash access.sh"
  else
    needs_you "the tunnel does not start: bash tunnel.sh   (see the messages it prints)"
  fi
}

# ---- 12. internet and the Hugging Face key ---------------------------------------------------
chk_net() {
  local u c bad="" hf
  if [ "$QUICK" -eq 1 ]; then note "internet check skipped (--quick)"; return; fi
  for u in https://github.com https://huggingface.co https://pypi.org/simple/pip/ https://ollama.com; do
    c="$(http_code "$u")"
    case "$c" in 2*|3*|401|403) ;; *) bad="$bad ${u#https://}(${c:-none})" ;; esac
  done
  if [ -z "$bad" ]; then
    ok "internet works: GitHub, Hugging Face, PyPI, Ollama all answer"
  else
    found "no answer from:${bad}"
    needs_you "downloads from those sites will fail: check the instance's network, or try again in a few minutes"
  fi
  hf="$(env_get HF_TOKEN)"
  if [ -z "$hf" ]; then
    note "no Hugging Face key saved (only LTX-2.5 needs one: bash set_token.sh)"
  else
    c="$(printf 'header = "Authorization: Bearer %s"\n' "$hf" | curl -s -o /dev/null -m 20 -K - -w '%{http_code}' https://huggingface.co/api/whoami-v2 2>/dev/null)"
    hf=""
    if [ "$c" = 200 ]; then ok "the Hugging Face key is accepted"
    elif [ "$c" = 401 ]; then
      found "Hugging Face rejects the saved key (401)"
      needs_you "make a new Read key at huggingface.co/settings/tokens and save it: bash set_token.sh"
    else note "Hugging Face key check gave HTTP ${c:-none}"; fi
  fi
}

# ---- 13. config files -------------------------------------------------------------------------
yaml_error() {
  "$PY" - "$1" <<'PYEOF' 2>&1
import sys
try:
    import yaml
except ImportError:
    sys.exit(0)
try:
    with open(sys.argv[1], encoding="utf-8") as fh:
        yaml.safe_load(fh)
except Exception as e:
    print(str(e).replace("\n", " ")[:170])
PYEOF
}

chk_config() {
  local f e bad=0
  for f in "$P"/config/*.yaml; do
    [ -f "$f" ] || continue
    e="$(yaml_error "$f")"
    if [ -n "$e" ]; then
      bad=1
      found "config/$(basename "$f") cannot be read: ${e}"
      needs_you "fix config/$(basename "$f") with nano (a copy of the original is inside BossAiV2.zip), then bash restart.sh"
    fi
  done
  [ "$bad" -eq 0 ] && ok "config/*.yaml files are readable"
}

# ---- 14. programs a film needs ---------------------------------------------------------------------
chk_tools() {
  if have ffmpeg && have ffprobe; then
    ok "ffmpeg is installed (a film joins its clips, voice and subtitles with it)"
  else
    found "ffmpeg is not installed: a film cannot join its clips, voice and subtitles"
    needs_you "install it with:  apt-get install -y ffmpeg   (about 150 MB, so free some disk first), or press Setup in Story Studio again"
  fi
}

# ---- 15. things running that may be stuck -------------------------------------------------------
chk_setups() {
  local n
  n="$(ps -eo args= 2>/dev/null | grep -cE '(video|ltx|s2v|animate|studio|studio_best)\.sh setup')"
  if [ "${n:-0}" -gt 0 ]; then
    note "${n} install program(s) are running right now (a model or video setup). If one looks stuck, bash fix.sh stops it"
  fi
  find "$P/comfyui" "$P/data" -name '*.part' -printf '     partial download: %s bytes  %p\n' 2>/dev/null | head -5
}

# ------------------------------------------------------------------------------------------------
summary() {
  local x
  sec "SUMMARY"
  line "  problems found: ${FOUND}   fixed by this script: ${FIXED}   still need you: ${#R_OPEN[@]}"
  if [ "${#R_FIXED[@]}" -gt 0 ]; then
    line "  fixed:"
    for x in "${R_FIXED[@]}"; do line "    + ${x}"; done
  fi
  if [ "${#R_OPEN[@]}" -gt 0 ]; then
    line "  still open (needs you):"
    for x in "${R_OPEN[@]}"; do line "    - ${x}"; done
  fi
  if [ "$CHECK" -eq 1 ]; then
    line "  (--check: nothing was changed)"
  elif [ "$FIXED" -gt 0 ]; then
    line "  Next: press Ctrl+F5 in the dashboard. The public address and login: bash access.sh"
  fi
  if [ "$FOUND" -eq 0 ]; then line "  Nothing wrong found."; fi
  line "  (end of report)"
}

report() {
  line "BOSS AI doctor · $(date '+%Y-%m-%d %H:%M:%S %Z') · host $(hostname 2>/dev/null) · mode: $([ "$CHECK" -eq 1 ] && echo 'check only' || echo 'find and fix')"
  line "project folder: ${P:-NOT FOUND}"
  if [ -z "$P" ]; then
    line "  Cannot find the BOSS AI folder (a folder with app/main.py)."
    line "  Run this from inside it, or:  BOSS_DIR=/workspace/BossAiModel bash doctor.sh"
    return 1
  fi
  sec "1. Code";                   chk_code
  sec "2. Script files";           chk_scripts
  sec "3. Settings (.env)";        chk_env
  sec "4. Disk";                   chk_disk
  sec "5. GPUs";                   chk_gpu
  sec "6. Chat models (Ollama)";   chk_ollama
  sec "7. GPU limits";             chk_cards
  sec "8. BOSS AI server";         chk_server
  sec "9. Model list in the dashboard"; chk_models
  sec "10. Video engines";         chk_video
  sec "11. Public address";        chk_tunnel
  sec "12. Internet and keys";     chk_net
  sec "13. Config files";          chk_config
  sec "14. Programs a film needs"; chk_tools
  sec "15. Running installs";      chk_setups
  summary
  [ "${#R_OPEN[@]}" -eq 0 ]
}

run() {
  local out_dir out rc
  out_dir="${P:-.}/logs"
  mkdir -p "$out_dir" 2>/dev/null
  out="${out_dir}/doctor-${TS}.txt"
  report 2>&1 | strip_ansi | redact | tee "$out"
  rc="${PIPESTATUS[0]}"
  chmod 600 "$out" 2>/dev/null
  printf '\nSaved: %s\nCopy everything from the first line to "(end of report)" and paste it in the chat.\n' "$out"
  return "$rc"
}

# the whole script is read before it runs, so unpacking a zip over this file cannot break it
run; exit $?
