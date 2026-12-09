#!/usr/bin/env bash
#  BOSS AI MODEL V2 — video.sh        Build By @Ali
#
#  The video engine: a HIDDEN ComfyUI that only the BOSS AI dashboard talks to.
#  It listens on 127.0.0.1 only, so its own web UI is never on the Cloudflare
#  address — you make videos from the dashboard's Video Studio page.
#
#  Usage: bash video.sh [setup|start|stop|status]
#    setup   install ComfyUI + PyTorch (CUDA 12.8, Blackwell-ready) + the
#            Wan 2.2 TI2V 5B files (~18 GB), then start it. Safe to re-run:
#            what is already there is kept.  (The dashboard's
#            "Setup video" button runs exactly this.)
#    start   start the engine      stop   stop it (the watchdog leaves it off)
#    status  installed? running?
#
#  More than one GPU: one engine per card, so two videos render at the same
#  time. GPU 0 keeps port 8188 and the usual files; GPU N listens on 8188+N
#  with its own pid, log, output and temp folders (models are shared). Set
#  BOSS_VIDEO_CARDS=1 in .env to use only the first card, as before.
#
#  Lines starting with "@@ <percent> <text>" are progress for the dashboard.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

VDIR="${HERE}/comfyui"
CDIR="${VDIR}/ComfyUI"
CVENV="${VDIR}/venv"
CPY="${CVENV}/bin/python"
C_PID="${HERE}/data/comfyui.pid"
C_LOG="${LOG_DIR}/comfyui.log"
READY="${HERE}/data/video.ready"
STOPPED="${HERE}/data/comfyui.stopped"
C_HOST="127.0.0.1"
C_PORT="8188"
C_PAT="ComfyUI/main.py"
HF_BASE="https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"

# file in the repo | folder under ComfyUI/models | fallback size in bytes
FILES=(
  "diffusion_models/wan2.2_ti2v_5B_fp16.safetensors|diffusion_models|9999658848"
  "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors|text_encoders|6735906897"
  "vae/wan2.2_vae.safetensors|vae|1409400960"
)

progress() { printf '@@ %s %s\n' "$1" "$2"; }
gb() { awk -v b="$1" 'BEGIN{printf "%.1f", b/1073741824}'; }

# -- one engine per GPU --------------------------------------------------------
# how many cards get an engine: every GPU nvidia-smi lists, at most BOSS_VIDEO_CARDS
gpu_count() {
  local n
  n="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
  [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -gt 0 ] || n=1
  if [[ "${BOSS_VIDEO_CARDS:-}" =~ ^[0-9]+$ ]] && [ "${BOSS_VIDEO_CARDS}" -gt 0 ] \
     && [ "${BOSS_VIDEO_CARDS}" -lt "$n" ]; then
    n="${BOSS_VIDEO_CARDS}"
  fi
  printf '%s' "$n"
}
card_port() { printf '%s' "$((C_PORT + $1))"; }
card_pid()  { if [ "$1" -eq 0 ]; then printf '%s' "$C_PID"; else printf '%s' "${HERE}/data/comfyui_gpu$1.pid"; fi; }
card_log()  { if [ "$1" -eq 0 ]; then printf '%s' "$C_LOG"; else printf '%s' "${LOG_DIR}/comfyui_gpu$1.log"; fi; }
card_fail() { printf '%s' "${HERE}/data/comfyui_gpu$1.lastfail"; }
card_tag()  { [ "${CARDS:-1}" -gt 1 ] && printf ' (GPU %s)' "$1" || true; }
comfy_up()  { curl -fsS --max-time 3 "http://${C_HOST}:$(card_port "${1:-0}")/system_stats" >/dev/null 2>&1; }
# a card other than the first whose engine failed in the last 10 minutes is
# left alone by the watchdog (it still makes videos on the cards that work)
recently_failed() {
  local f; f="$(card_fail "$1")"
  [ "$1" -gt 0 ] && [ -f "$f" ] && [ $(( $(date +%s) - $(stat -c %Y "$f" 2>/dev/null || echo 0) )) -lt 600 ]
}

remote_size() {
  # Content-Length of the final hop (Hugging Face redirects to a CDN)
  local n
  n="$(curl -fsSIL --max-time 20 ${HF_TOKEN:+-H "Authorization: Bearer ${HF_TOKEN}"} "$1" 2>/dev/null \
       | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')"
  if [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -gt 1000000 ]; then printf '%s' "$n"; fi
  return 0
}

# start the engine for card $1 in the background (does not wait for it)
launch_card() {
  local i="$1" port pidf logf extra vram def="--highvram" place=()
  port="$(card_port "$i")"; pidf="$(card_pid "$i")"; logf="$(card_log "$i")"
  info "starting the video engine$(card_tag "$i") (ComfyUI, hidden on ${C_HOST}:${port})…"
  # A plain backgrounded command: $! is ComfyUI itself, its command line holds
  # the full path (so pid_alive finds it), and stdin/stdout/stderr are all
  # redirected — nothing keeps the dashboard's setup pipe open. (The old
  # "( cd && nohup … & )" form left a shell holding that pipe, so the
  # dashboard sat at 96% forever.)
  # Full GPU: --highvram keeps the video and picture models in VRAM between
  # clips instead of moving them back to system RAM after every run, so a
  # long story does not reload ~18 GB of weights for each scene. ComfyUI still
  # frees VRAM by itself when the next model needs the room. Chat models are
  # unloaded from VRAM before a video starts. Override with BOSS_COMFY_ARGS
  # (for example BOSS_COMFY_ARGS="--normalvram") if a card runs out of memory.
  # Below 32 GB the default is ComfyUI's own mode instead: a model bigger than
  # what is free (LTX-2.5 is 21.5 GB) can then be split between VRAM and RAM
  # rather than failing with out-of-memory. It still uses all the VRAM it can.
  if [ "$CARDS" -gt 1 ]; then
    vram="$(nvidia-smi -i "$i" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9' || true)"
  else
    vram="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9' || true)"
  fi
  if [ -n "$vram" ] && [ "$vram" -lt 30000 ]; then def=""; fi
  read -r -a extra <<<"${BOSS_COMFY_ARGS:-$def}"
  # where this card's engine works: GPU 0 exactly as with one card; any other
  # card gets its own output and temp folders (ComfyUI numbers its files by
  # looking at the folder and empties its temp folder when it starts, so two
  # engines must not share them) and its own settings folder and database
  place=(--output-directory "${VDIR}/output")
  if [ "$CARDS" -gt 1 ]; then
    place=(--cuda-device "$i" "${place[@]}")
    if [ "$i" -gt 0 ]; then
      mkdir -p "${VDIR}/output_gpu${i}" "${VDIR}/temp_gpu${i}" "${VDIR}/user_gpu${i}"
      place=(--cuda-device "$i" --output-directory "${VDIR}/output_gpu${i}"
             --temp-directory "${VDIR}/temp_gpu${i}")
      if grep -q -- '--user-directory' "${CDIR}/comfy/cli_args.py" 2>/dev/null; then
        place+=(--user-directory "${VDIR}/user_gpu${i}")
      fi
      if grep -q -- '--database-url' "${CDIR}/comfy/cli_args.py" 2>/dev/null; then
        place+=(--database-url "sqlite:///${VDIR}/user_gpu${i}/comfyui.db")
      fi
    fi
  fi
  pushd "$CDIR" >/dev/null
  nohup "$CPY" "${CDIR}/main.py" --listen "$C_HOST" --port "$port" \
      --disable-auto-launch --preview-method none "${extra[@]}" \
      "${place[@]}" --input-directory "${VDIR}/input" \
      </dev/null >> "$logf" 2>&1 &
  echo $! > "$pidf"
  popd >/dev/null
}

# wait until card $1's engine answers; non-zero (with the log tail) if it does not
wait_card() {
  local i="$1" pidf logf
  pidf="$(card_pid "$i")"; logf="$(card_log "$i")"
  for _ in $(seq 1 300); do
    comfy_up "$i" && { ok "video engine$(card_tag "$i") running (pid $(cat "$pidf"))"; return 0; }
    pid_alive "$pidf" "$C_PAT" >/dev/null || {
      tail -25 "$logf" | sed 's/^/    /'
      bad "the video engine$(card_tag "$i") exited while starting — see logs/$(basename "$logf")"
      return 1; }
    sleep 1
  done
  tail -25 "$logf" | sed 's/^/    /'
  bad "the video engine$(card_tag "$i") did not answer within 300 s — see logs/$(basename "$logf")"
  return 1
}

# start: every card's engine. ensure: the same, but skips a card (other than
# the first) that failed in the last 10 minutes — the watchdog uses that one.
start_engine() {
  local mode="${1:-start}" i pid started=() rc=0
  rm -f "$STOPPED"
  load_env
  CARDS="$(gpu_count)"
  [ "$mode" = "start" ] && rm -f "${HERE}"/data/comfyui_gpu*.lastfail
  for i in $(seq 0 $((CARDS - 1))); do
    if pid="$(pid_alive "$(card_pid "$i")" "$C_PAT")"; then
      ok "video engine$(card_tag "$i") already running (pid ${pid})"; continue
    fi
    # one started by an older version (its command line did not match) is
    # still a working engine: use it instead of starting a second copy that
    # cannot get the port
    if comfy_up "$i"; then ok "video engine$(card_tag "$i") already answering on ${C_HOST}:$(card_port "$i")"; continue; fi
    if [ "$mode" = "ensure" ] && recently_failed "$i"; then continue; fi
    [ -x "$CPY" ] && [ -f "${CDIR}/main.py" ] || die "the video engine is not installed — use Setup video in the dashboard (or: bash video.sh setup)"
    mkdir -p "${VDIR}/output" "${VDIR}/input"
    launch_card "$i"
    started+=("$i")
  done
  for i in "${started[@]+"${started[@]}"}"; do
    if wait_card "$i"; then
      rm -f "$(card_fail "$i")"
    elif [ "$i" -eq 0 ]; then
      rc=1
    else
      # the other cards keep working; this one is tried again in 10 minutes
      touch "$(card_fail "$i")"
      warn "GPU ${i} makes no videos until its engine starts (often too little RAM for two engines — see logs/$(basename "$(card_log "$i")"))"
    fi
  done
  [ "$rc" -eq 0 ] || die "the video engine did not start — see logs/comfyui.log"
}

# every card's engine is running (or, for a later card, failed a moment ago)
engines_alive() {
  local i
  load_env
  CARDS="$(gpu_count)"
  for i in $(seq 0 $((CARDS - 1))); do
    pid_alive "$(card_pid "$i")" "$C_PAT" >/dev/null && continue
    recently_failed "$i" && continue
    return 1
  done
  return 0
}

stop_engine() {
  touch "$STOPPED"
  local f pid any=0
  for f in "$C_PID" "${HERE}"/data/comfyui_gpu*.pid; do
    [ -f "$f" ] || continue
    if pid="$(pid_alive "$f" "$C_PAT")"; then
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
      kill -9 "$pid" 2>/dev/null || true
      any=1
    fi
    rm -f "$f"
  done
  if [ "$any" -eq 1 ]; then ok "video engine stopped"; else info "video engine was not running"; fi
}

setup() {
  progress 1 "checking the server"
  command -v nvidia-smi >/dev/null 2>&1 && info "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"

  # disk: what is still missing, plus ~8 GB for PyTorch and room for videos
  local need=0 spec rel sub fallback dest have
  for spec in "${FILES[@]}"; do
    IFS='|' read -r rel sub fallback <<<"$spec"
    dest="${CDIR}/models/${sub}/$(basename "$rel")"
    [ -s "$dest" ] || need=$((need + fallback))
  done
  [ -x "$CPY" ] || need=$((need + 8 * 1073741824))
  need=$((need + 3 * 1073741824))
  have="$(df -PB1 "$HERE" | awk 'NR==2{print $4}')"
  if [ -n "$have" ] && [ "$have" -lt "$need" ]; then
    die "not enough disk: this needs about $(gb "$need") GB free, only $(gb "$have") GB is. Delete unused models in Model Hub, or rent a Vast instance with a bigger disk."
  fi
  info "disk: $(gb "$have") GB free, about $(gb "$need") GB needed"

  # 1. ComfyUI itself
  progress 3 "getting ComfyUI"
  if [ ! -f "${CDIR}/main.py" ]; then
    if ! command -v git >/dev/null 2>&1; then
      if [ "$(id -u)" -eq 0 ] && command -v apt-get >/dev/null 2>&1; then
        apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git \
          || die "could not install git"
      else
        die "git is required (apt-get install git)"
      fi
    fi
    mkdir -p "$VDIR"
    rm -rf "${CDIR}.tmp"
    with_heartbeat 3 "getting ComfyUI from GitHub" \
      git_clone https://github.com/comfyanonymous/ComfyUI.git "${CDIR}.tmp" \
      || die "could not download ComfyUI from GitHub — check the internet connection, then press Setup again"
    mv "${CDIR}.tmp" "$CDIR"
    ok "ComfyUI downloaded"
  else
    ok "ComfyUI already present"
  fi

  # 2. its own Python with a Blackwell-capable PyTorch (CUDA 12.8 wheels)
  progress 6 "installing PyTorch for the GPU (a few minutes)"
  if [ ! -x "$CPY" ]; then
    python3 -m venv "$CVENV" || die "could not create the video engine's Python environment"
  fi
  "$CPY" -m pip install -q --upgrade pip >/dev/null 2>&1 || true
  if ! "$CPY" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1; then
    with_heartbeat 6 "installing PyTorch for the GPU (about 3 GB)" \
      "$CPY" -m pip install --no-cache-dir -q torch torchvision torchaudio \
      --index-url https://download.pytorch.org/whl/cu128 \
      || die "could not install PyTorch (CUDA 12.8) — see the lines above"
  fi
  progress 22 "installing ComfyUI requirements"
  with_heartbeat 22 "installing ComfyUI requirements" \
    "$CPY" -m pip install --no-cache-dir -q -r "${CDIR}/requirements.txt" \
    || die "could not install ComfyUI's requirements — see the lines above"
  if "$CPY" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1; then
    ok "PyTorch sees the GPU: $("$CPY" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))' 2>/dev/null)"
  else
    warn "PyTorch cannot see the GPU — video would run on the CPU (very slow). Check the NVIDIA driver."
  fi

  # 3. the Wan 2.2 5B files (text + image to video in one model)
  local total=0 sizes=() s
  for spec in "${FILES[@]}"; do
    IFS='|' read -r rel sub fallback <<<"$spec"
    s="$(remote_size "${HF_BASE}/${rel}" || true)"; s="${s:-$fallback}"
    sizes+=("$s"); total=$((total + s))
  done
  local done_bytes=0 i=0 url part cur pct rc pid
  for spec in "${FILES[@]}"; do
    IFS='|' read -r rel sub fallback <<<"$spec"
    s="${sizes[$i]}"; i=$((i + 1))
    dest="${CDIR}/models/${sub}/$(basename "$rel")"
    mkdir -p "$(dirname "$dest")"
    if [ -s "$dest" ]; then
      ok "$(basename "$dest") already downloaded"
      done_bytes=$((done_bytes + s)); continue
    fi
    url="${HF_BASE}/${rel}"; part="${dest}.part"
    info "downloading $(basename "$dest") ($(gb "$s") GB)"
    fetch_resume "$url" "$part" "$s" &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
      cur="$(stat -c %s "$part" 2>/dev/null || echo 0)"
      pct=$(( 30 + 65 * (done_bytes + cur) / total ))
      progress "$pct" "downloading Wan 2.2 — $(gb $((done_bytes + cur))) of $(gb "$total") GB"
      sleep 3
    done
    set +e; wait "$pid"; rc=$?; set -e
    # an already-complete .part makes `curl -C -` answer HTTP 416: that is done, not failed
    cur="$(stat -c %s "$part" 2>/dev/null || echo 0)"
    [ "$rc" -ne 0 ] && [ "$cur" -eq "$s" ] && rc=0
    [ "$rc" -eq 0 ] && [ -s "$part" ] || die "download of $(basename "$dest") failed (curl exit ${rc}). Run Setup video again — it resumes where it stopped."
    mv -f "$part" "$dest"
    done_bytes=$((done_bytes + s))
    ok "$(basename "$dest") downloaded"
  done

  # 4. start it and remember that video is set up
  progress 96 "starting the video engine"
  start_engine
  touch "$READY"
  progress 100 "video is ready — make one in Video Studio"
  ok "video is ready"
}

case "${1:-status}" in
  setup)  brand; setup ;;
  start)  brand; start_engine start ;;
  ensure) brand; start_engine ensure ;;      # the watchdog's start
  alive)  engines_alive ;;                    # exit code only, for the watchdog
  stop)   brand; stop_engine ;;
  status)
    brand
    [ -f "$READY" ] && ok "installed" || warn "not installed — use Setup video in the dashboard"
    load_env
    CARDS="$(gpu_count)"
    for i in $(seq 0 $((CARDS - 1))); do
      if pid="$(pid_alive "$(card_pid "$i")" "$C_PAT")"; then ok "running$(card_tag "$i") (pid ${pid}, port $(card_port "$i"))"
      else info "not running$(card_tag "$i")"; fi
    done ;;
  *) die "usage: bash video.sh [setup|start|stop|status]" ;;
esac
