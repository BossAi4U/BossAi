#!/usr/bin/env bash
#  BOSS AI MODEL V2 — animate.sh    Build By @Ali
#
#  Wan 2.2 Animate-14B for Video Studio: a PHOTO of a character + a MOTION
#  VIDEO (someone dancing, talking, walking…) become a video of that character
#  making the same moves and expressions. ~20.6 GB of model files:
#      Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ          18.4 GB
#      lightx2v I2V 480p step-distill LoRA (6 steps)     0.7 GB
#      clip_vision_h (reads the photo)                  1.3 GB
#      wan_2.1_vae (skipped if Best quality has it)     0.25 GB
#  plus the comfyui_controlnet_aux node pack (DWPose: finds the body and face
#  in the motion video; its two small pose models download on the first run).
#  Needs the video engine (Video Studio) — it reuses its text encoder.
#
#  Usage: bash animate.sh [setup|status]
#  Lines starting with "@@ <percent> <text>" are progress for the dashboard.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_env

VDIR="${HERE}/comfyui"
CDIR="${VDIR}/ComfyUI"
CPY="${VDIR}/venv/bin/python"
READY="${HERE}/data/animate.ready"
AUX="${CDIR}/custom_nodes/comfyui_controlnet_aux"
AUX_GIT="https://github.com/Fannovel16/comfyui_controlnet_aux"

# url | destination (relative to ComfyUI/models) | size in bytes
FILES=(
  "https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/Wan22Animate/Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors|diffusion_models/Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors|18401760586"
  "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors|loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors|738005744"
  "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors|clip_vision/clip_vision_h.safetensors|1264219396"
  "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors|vae/wan_2.1_vae.safetensors|253815318"
)
# progress range for each file (from to), roughly by size
RANGES=("12 89" "89 92" "92 97" "97 98")

progress() { printf '@@ %s %s\n' "$1" "$2"; }
gb() { awk -v b="$1" 'BEGIN{printf "%.1f", b/1073741824}'; }

fetch() {   # url dest size pct-from pct-to
  local url="$1" dest="$2" size="$3" from="$4" to="$5" part pid cur rc
  if [ -s "$dest" ]; then ok "$(basename "$dest") already downloaded"; return 0; fi
  mkdir -p "$(dirname "$dest")"; part="${dest}.part"
  info "downloading $(basename "$dest") ($(gb "$size") GB)"
  curl -fL --retry 5 --retry-delay 5 -C - -s ${HF_TOKEN:+-H "Authorization: Bearer ${HF_TOKEN}"} \
    -o "$part" "$url" &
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

# WanAnimateToVideo and friends are core ComfyUI nodes, from late 2025 on.
comfy_has_animate() {
  grep -rq 'WanAnimateToVideo' "${CDIR}/comfy_extras/" 2>/dev/null \
    && grep -rq 'TrimVideoLatent' "${CDIR}/comfy_extras/" 2>/dev/null \
    && grep -rq 'GetVideoComponents' "${CDIR}/comfy_extras/" 2>/dev/null
}

update_comfy() {
  progress 2 "updating the video engine (ComfyUI) for Animate"
  info "this ComfyUI is too old for Wan 2.2 Animate — updating it (your models and custom nodes stay)"
  git -C "$CDIR" fetch --depth 1 origin HEAD || die "could not download the newer ComfyUI — check the internet connection"
  git -C "$CDIR" reset --hard FETCH_HEAD >/dev/null || die "could not update ComfyUI"
  progress 4 "installing the newer ComfyUI's requirements"
  "$CPY" -m pip install --no-cache-dir -q -r "${CDIR}/requirements.txt" \
    || die "could not install ComfyUI's requirements — see the lines above"
  comfy_has_animate || die "even the newest ComfyUI does not have the Animate nodes — please report this"
  ok "ComfyUI updated"
  RESTART=1
}

install_pose_nodes() {
  if [ -f "${AUX}/__init__.py" ] && grep -rq 'DWPreprocessor' "${AUX}/node_wrappers/" 2>/dev/null; then
    ok "pose detection (comfyui_controlnet_aux) already installed"
    return 0
  fi
  progress 6 "adding pose detection (comfyui_controlnet_aux)"
  rm -rf "${AUX}.tmp"
  git clone --depth 1 "$AUX_GIT" "${AUX}.tmp" || die "could not download comfyui_controlnet_aux — check the internet connection"
  rm -rf "$AUX"; mv "${AUX}.tmp" "$AUX"
  progress 9 "installing pose detection's requirements"
  "$CPY" -m pip install --no-cache-dir -q -r "${AUX}/requirements.txt" \
    || die "could not install comfyui_controlnet_aux's requirements — see the lines above"
  # faster DWPose on the GPU; without it OpenCV is used (slower, still works)
  "$CPY" -m pip install --no-cache-dir -q onnxruntime-gpu \
    || warn "onnxruntime-gpu did not install — pose detection will use the slower OpenCV path"
  ok "pose detection installed"
  RESTART=1
}

setup() {
  RESTART=0
  progress 1 "checking the server"
  [ -f "${CDIR}/main.py" ] && [ -x "$CPY" ] \
    || die "the video engine is not installed yet — first press Setup video in Video Studio"
  [ -s "${CDIR}/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" ] \
    || die "the video engine's text encoder is missing — run Setup video in Video Studio again"
  command -v git >/dev/null 2>&1 || die "git is required (apt-get install git)"

  comfy_has_animate || update_comfy
  install_pose_nodes

  local need=0 spec url rel size i have
  for spec in "${FILES[@]}"; do
    IFS='|' read -r url rel size <<<"$spec"
    [ -s "${CDIR}/models/${rel}" ] || need=$((need + size))
  done
  need=$((need + 2147483648))
  have="$(df -PB1 "$HERE" | awk 'NR==2{print $4}')"
  if [ -n "$have" ] && [ "$have" -lt "$need" ]; then
    die "not enough disk: this needs about $(gb "$need") GB free, only $(gb "$have") GB is. Delete unused models in Model Hub, or use a Vast instance with a bigger disk."
  fi
  info "disk: $(gb "$have") GB free, about $(gb "$need") GB needed"

  for i in "${!FILES[@]}"; do
    IFS='|' read -r url rel size <<<"${FILES[$i]}"
    read -r from to <<<"${RANGES[$i]}"
    fetch "$url" "${CDIR}/models/${rel}" "$size" "$from" "$to"
  done

  if [ "$RESTART" -eq 1 ]; then
    progress 99 "restarting the video engine with the new nodes"
    bash "${HERE}/video.sh" stop >/dev/null 2>&1 || true
    bash "${HERE}/video.sh" start || die "the video engine did not start again — see logs/comfyui.log"
  fi
  touch "$READY"
  progress 100 "Wan 2.2 Animate is ready"
  ok "Wan 2.2 Animate is ready — pick it under Model in Video Studio"
}

case "${1:-status}" in
  setup)  brand; setup ;;
  status)
    brand
    [ -f "$READY" ] && ok "installed" || warn "not installed — use Install under Model in Video Studio" ;;
  *) die "usage: bash animate.sh [setup|status]" ;;
esac
