#!/usr/bin/env bash
#  BOSS AI MODEL V2 — studio.sh       Build By @Ali
#
#  Character Studio + Story Studio add-ons for the hidden video engine.
#  Needs the video engine first (Video Studio → Setup video).
#
#  Usage: bash studio.sh [setup|status]
#    setup   installs, next to the video engine:
#              * SDXL base (character pictures + the first frame of every scene)
#              * IP-Adapter (keeps a character's look from one reference picture)
#              * a LoRA trainer (kohya sd-scripts) in its own Python environment
#              * the Urdu voice (Meta MMS-TTS Urdu, CC-BY-NC 4.0: non-commercial)
#              * ffmpeg (joins clips, voice and subtitles into one video)
#              * Fast HD mode: Real-ESRGAN x2 upscaler + RIFE frame interpolation
#            ~20 GB. Safe to re-run: what is already there is kept (re-running
#            on an older install only adds what is new, ~100 MB).
#
#  Lines starting with "@@ <percent> <text>" are progress for the dashboard.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

CDIR="${HERE}/comfyui/ComfyUI"
CPY="${HERE}/comfyui/venv/bin/python"
SDIR="${HERE}/studio"
SVENV="${SDIR}/venv"
SPY="${SVENV}/bin/python"
KOHYA="${SDIR}/sd-scripts"
READY="${HERE}/data/studio.ready"
HF="https://huggingface.co"

# url | destination (relative to ComfyUI/models) | fallback size in bytes
FILES=(
  "${HF}/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors|checkpoints/sd_xl_base_1.0.safetensors|6938078334"
  "${HF}/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors|clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors|2528373448"
  "${HF}/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors|ipadapter/ip-adapter-plus_sdxl_vit-h.safetensors|847517512"
  "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth|upscale_models/RealESRGAN_x2plus.pth|67061725"
)
RIFE_DIR="${CDIR}/custom_nodes/ComfyUI-Frame-Interpolation"
RIFE_CKPT="rife47.pth"

progress() { printf '@@ %s %s\n' "$1" "$2"; }
gb() { awk -v b="$1" 'BEGIN{printf "%.1f", b/1073741824}'; }

apt_install() {
  command -v "$1" >/dev/null 2>&1 && return 0
  if [ "$(id -u)" -eq 0 ] && command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$2" \
      || die "could not install $2"
  else
    die "$1 is required (apt-get install $2)"
  fi
}

fetch() {   # url dest size-for-progress  pct-from pct-to
  local url="$1" dest="$2" size="$3" from="$4" to="$5" part pid cur rc
  if [ -s "$dest" ]; then ok "$(basename "$dest") already downloaded"; return 0; fi
  mkdir -p "$(dirname "$dest")"; part="${dest}.part"
  info "downloading $(basename "$dest") ($(gb "$size") GB)"
  fetch_resume "$url" "$part" "$size" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    cur="$(stat -c %s "$part" 2>/dev/null || echo 0)"
    progress $(( from + (to - from) * cur / size )) "downloading $(basename "$dest") — $(gb "$cur") of $(gb "$size") GB"
    sleep 3
  done
  set +e; wait "$pid"; rc=$?; set -e
  cur="$(stat -c %s "$part" 2>/dev/null || echo 0)"
  [ "$rc" -ne 0 ] && [ "$cur" -eq "$size" ] && rc=0      # HTTP 416: already complete
  [ "$rc" -eq 0 ] && [ -s "$part" ] || die "download of $(basename "$dest") failed (curl exit ${rc}). Run the setup again — it resumes."
  mv -f "$part" "$dest"
  ok "$(basename "$dest") downloaded"
}

setup() {
  progress 1 "checking the server"
  [ -x "$CPY" ] && [ -f "${CDIR}/main.py" ] \
    || die "the video engine is not installed yet — first press Setup video in Video Studio"

  local need=0 spec url rel size
  for spec in "${FILES[@]}"; do
    IFS='|' read -r url rel size <<<"$spec"
    [ -s "${CDIR}/models/${rel}" ] || need=$((need + size))
  done
  [ -x "$SPY" ] || need=$((need + 9 * 1073741824))
  need=$((need + 2 * 1073741824))
  local have; have="$(df -PB1 "$HERE" | awk 'NR==2{print $4}')"
  if [ -n "$have" ] && [ "$have" -lt "$need" ]; then
    die "not enough disk: this needs about $(gb "$need") GB free, only $(gb "$have") GB is. Delete unused models in Model Hub, or use a Vast instance with a bigger disk."
  fi
  info "disk: $(gb "$have") GB free, about $(gb "$need") GB needed"

  progress 2 "installing ffmpeg and git"
  apt_install ffmpeg ffmpeg
  apt_install ffprobe ffmpeg
  apt_install git git

  # 1. models for the image side
  fetch "$(cut -d'|' -f1 <<<"${FILES[0]}")" "${CDIR}/models/$(cut -d'|' -f2 <<<"${FILES[0]}")" "$(cut -d'|' -f3 <<<"${FILES[0]}")" 3 40
  fetch "$(cut -d'|' -f1 <<<"${FILES[1]}")" "${CDIR}/models/$(cut -d'|' -f2 <<<"${FILES[1]}")" "$(cut -d'|' -f3 <<<"${FILES[1]}")" 40 55
  fetch "$(cut -d'|' -f1 <<<"${FILES[2]}")" "${CDIR}/models/$(cut -d'|' -f2 <<<"${FILES[2]}")" "$(cut -d'|' -f3 <<<"${FILES[2]}")" 55 60
  mkdir -p "${CDIR}/models/loras"

  # 2. IP-Adapter nodes for ComfyUI
  progress 61 "adding the IP-Adapter nodes"
  if [ ! -d "${CDIR}/custom_nodes/ComfyUI_IPAdapter_plus" ]; then
    git_net clone --depth 1 https://github.com/cubiq/ComfyUI_IPAdapter_plus.git \
      "${CDIR}/custom_nodes/ComfyUI_IPAdapter_plus" || die "could not download ComfyUI_IPAdapter_plus"
  fi
  ok "IP-Adapter nodes present"

  # 2b. Fast HD mode: a small upscaler + frame interpolation. Not fatal — without
  #     them Story Studio still works, only slower (it says so in the dashboard).
  progress 62 "adding Fast HD mode (upscaler + frame interpolation)"
  ( fetch "$(cut -d'|' -f1 <<<"${FILES[3]}")" "${CDIR}/models/$(cut -d'|' -f2 <<<"${FILES[3]}")" "$(cut -d'|' -f3 <<<"${FILES[3]}")" 62 62 ) \
    || warn "the upscaler did not download — Fast HD mode will scale with ffmpeg instead"
  if [ ! -d "$RIFE_DIR" ]; then
    git_net clone --depth 1 https://github.com/Fannovel16/ComfyUI-Frame-Interpolation.git "$RIFE_DIR" \
      || warn "could not download ComfyUI-Frame-Interpolation — clips will be made at full frame rate"
  fi
  if [ -d "$RIFE_DIR" ]; then
    local req="${RIFE_DIR}/requirements-no-cupy.txt"
    [ -f "$req" ] || req="${RIFE_DIR}/requirements.txt"
    "$CPY" -m pip install --no-cache-dir -q -r "$req" \
      || warn "frame interpolation packages did not install — clips will be made at full frame rate"
    mkdir -p "${RIFE_DIR}/ckpts/rife"
    if [ ! -s "${RIFE_DIR}/ckpts/rife/${RIFE_CKPT}" ]; then
      local u
      for u in "https://github.com/styler00dollar/VSGAN-tensorrt-docker/releases/download/models/${RIFE_CKPT}" \
               "https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/${RIFE_CKPT}"; do
        curl -fsSL --retry 3 -o "${RIFE_DIR}/ckpts/rife/${RIFE_CKPT}.part" "$u" \
          && mv -f "${RIFE_DIR}/ckpts/rife/${RIFE_CKPT}.part" "${RIFE_DIR}/ckpts/rife/${RIFE_CKPT}" && break
      done
      [ -s "${RIFE_DIR}/ckpts/rife/${RIFE_CKPT}" ] || warn "the RIFE model will be fetched on first use instead"
    fi
  fi
  ok "Fast HD mode added"

  # 3. LoRA trainer in its own Python (its pinned packages must not touch ComfyUI's)
  progress 63 "installing the character trainer (a few minutes)"
  mkdir -p "$SDIR"
  if [ ! -f "${KOHYA}/sdxl_train_network.py" ]; then
    rm -rf "${KOHYA}.tmp"
    git_net clone --depth 1 https://github.com/kohya-ss/sd-scripts.git "${KOHYA}.tmp" \
      || die "could not download sd-scripts from GitHub"
    mv "${KOHYA}.tmp" "$KOHYA"
  fi
  [ -x "$SPY" ] || python3 -m venv "$SVENV" || die "could not create the trainer's Python environment"
  "$SPY" -m pip install -q --upgrade pip >/dev/null 2>&1 || true
  if ! "$SPY" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1; then
    with_heartbeat 63 "installing PyTorch for the character trainer (about 3 GB)" \
      "$SPY" -m pip install --no-cache-dir -q torch torchvision \
      --index-url https://download.pytorch.org/whl/cu128 \
      || die "could not install PyTorch for the trainer"
  fi
  progress 80 "installing the trainer's packages"
  ( cd "$KOHYA" && "$SPY" -m pip install --no-cache-dir -q -r requirements.txt ) \
    || die "could not install sd-scripts' requirements — see the lines above"
  ok "character trainer ready"

  # 4. the Urdu voice (downloaded once into the trainer's Hugging Face cache)
  progress 90 "getting the Urdu voice"
  HF_HOME="${SDIR}/hf" "$SPY" "${HERE}/tools/urdu_tts.py" --selftest \
    || die "the Urdu voice could not be installed or did not speak — see the lines above"
  ok "Urdu voice ready"

  # 5. restart the video engine so it loads the new nodes
  progress 96 "restarting the video engine"
  bash "${HERE}/video.sh" stop >/dev/null 2>&1 || true
  bash "${HERE}/video.sh" start || die "the video engine did not come back up — see logs/comfyui.log"

  touch "$READY"
  progress 100 "Story Studio is ready"
  ok "Character Studio + Story Studio are ready"
}

case "${1:-status}" in
  setup)  brand; setup ;;
  status)
    brand
    [ -f "$READY" ] && ok "installed" || warn "not installed — use Setup in Story Studio" ;;
  *) die "usage: bash studio.sh [setup|status]" ;;
esac
