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
comfy_up() { curl -fsS --max-time 3 "http://${C_HOST}:${C_PORT}/system_stats" >/dev/null 2>&1; }
gb() { awk -v b="$1" 'BEGIN{printf "%.1f", b/1073741824}'; }

remote_size() {
  # Content-Length of the final hop (Hugging Face redirects to a CDN)
  local n
  n="$(curl -fsSIL --max-time 20 ${HF_TOKEN:+-H "Authorization: Bearer ${HF_TOKEN}"} "$1" 2>/dev/null \
       | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')"
  if [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -gt 1000000 ]; then printf '%s' "$n"; fi
  return 0
}

start_engine() {
  rm -f "$STOPPED"
  if pid="$(pid_alive "$C_PID" "$C_PAT")"; then ok "video engine already running (pid ${pid})"; return 0; fi
  # one started by an older version (its command line did not match) is
  # still a working engine: use it instead of starting a second copy that
  # cannot get the port
  if comfy_up; then ok "video engine already answering on ${C_HOST}:${C_PORT}"; return 0; fi
  [ -x "$CPY" ] && [ -f "${CDIR}/main.py" ] || die "the video engine is not installed — use Setup video in the dashboard (or: bash video.sh setup)"
  mkdir -p "${VDIR}/output" "${VDIR}/input"
  info "starting the video engine (ComfyUI, hidden on ${C_HOST}:${C_PORT})…"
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
  local extra vram def="--highvram"
  load_env
  vram="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9' || true)"
  if [ -n "$vram" ] && [ "$vram" -lt 30000 ]; then def=""; fi
  read -r -a extra <<<"${BOSS_COMFY_ARGS:-$def}"
  pushd "$CDIR" >/dev/null
  nohup "$CPY" "${CDIR}/main.py" --listen "$C_HOST" --port "$C_PORT" \
      --disable-auto-launch --preview-method none "${extra[@]}" \
      --output-directory "${VDIR}/output" --input-directory "${VDIR}/input" \
      </dev/null >> "$C_LOG" 2>&1 &
  echo $! > "$C_PID"
  popd >/dev/null
  for _ in $(seq 1 300); do
    comfy_up && { ok "video engine running (pid $(cat "$C_PID"))"; return 0; }
    pid_alive "$C_PID" "$C_PAT" >/dev/null || { tail -25 "$C_LOG" | sed 's/^/    /'; die "the video engine exited while starting — see logs/comfyui.log"; }
    sleep 1
  done
  tail -25 "$C_LOG" | sed 's/^/    /'
  die "the video engine did not answer within 300 s — see logs/comfyui.log"
}

stop_engine() {
  touch "$STOPPED"
  if pid="$(pid_alive "$C_PID" "$C_PAT")"; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -9 "$pid" 2>/dev/null || true
    ok "video engine stopped"
  else
    info "video engine was not running"
  fi
  rm -f "$C_PID"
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
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${CDIR}.tmp" \
      || die "could not download ComfyUI from GitHub"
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
    "$CPY" -m pip install --no-cache-dir -q torch torchvision torchaudio \
      --index-url https://download.pytorch.org/whl/cu128 \
      || die "could not install PyTorch (CUDA 12.8) — see the lines above"
  fi
  progress 22 "installing ComfyUI requirements"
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
    curl -fL --retry 5 --retry-delay 5 -C - -s ${HF_TOKEN:+-H "Authorization: Bearer ${HF_TOKEN}"} \
      -o "$part" "$url" &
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
  start)  brand; start_engine ;;
  stop)   brand; stop_engine ;;
  status)
    brand
    [ -f "$READY" ] && ok "installed" || warn "not installed — use Setup video in the dashboard"
    if pid="$(pid_alive "$C_PID" "$C_PAT")"; then ok "running (pid ${pid})"; else info "not running"; fi ;;
  *) die "usage: bash video.sh [setup|start|stop|status]" ;;
esac
