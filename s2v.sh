#!/usr/bin/env bash
#  BOSS AI MODEL V2 — s2v.sh        Build By @Ali
#
#  Wan 2.2 S2V-14B for Video Studio: a PHOTO + a VOICE become a talking video
#  (lips, face and body move with the words). The voice can be your own file
#  or typed text spoken by the Urdu voice. ~17 GB of model files:
#      wan2.2_s2v_14B_fp8_scaled                       16.4 GB
#      wav2vec2_large_english_fp16 (hears the voice)    0.6 GB
#      lightx2v 4-step LoRA (4 steps instead of 20)     1.2 GB
#      wan_2.1_vae (skipped if Best quality has it)     0.25 GB
#  Needs the video engine (Video Studio) — it reuses its text encoder.
#
#  Usage: bash s2v.sh [setup|status]
#  Lines starting with "@@ <percent> <text>" are progress for the dashboard.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_env

VDIR="${HERE}/comfyui"
CDIR="${VDIR}/ComfyUI"
CPY="${VDIR}/venv/bin/python"
READY="${HERE}/data/s2v.ready"
R="https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"

# url | destination (relative to ComfyUI/models) | size in bytes
FILES=(
  "${R}/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors|diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors|16394832474"
  "${R}/audio_encoders/wav2vec2_large_english_fp16.safetensors|audio_encoders/wav2vec2_large_english_fp16.safetensors|630997322"
  "${R}/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors|loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors|1226977424"
  "${R}/vae/wan_2.1_vae.safetensors|vae/wan_2.1_vae.safetensors|253815318"
)
# progress range for each file (from to), roughly by size
RANGES=("6 88" "88 91" "91 97" "97 98")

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

# The S2V nodes are core ComfyUI nodes, but only in versions from late 2025 on.
comfy_has_s2v() {
  grep -rq 'WanSoundImageToVideoExtend' "${CDIR}/comfy_extras/" 2>/dev/null \
    && grep -rq 'AudioEncoderEncode' "${CDIR}/comfy_extras/" 2>/dev/null \
    && grep -rq 'class LatentCut' "${CDIR}/comfy_extras/" 2>/dev/null
}

update_comfy() {
  progress 3 "updating the video engine (ComfyUI) for S2V"
  info "this ComfyUI is too old for Wan 2.2 S2V — updating it (your models and custom nodes stay)"
  command -v git >/dev/null 2>&1 || die "git is required to update ComfyUI (apt-get install git)"
  git -C "$CDIR" fetch --depth 1 origin HEAD || die "could not download the newer ComfyUI — check the internet connection"
  git -C "$CDIR" reset --hard FETCH_HEAD >/dev/null || die "could not update ComfyUI"
  progress 5 "installing the newer ComfyUI's requirements"
  "$CPY" -m pip install --no-cache-dir -q -r "${CDIR}/requirements.txt" \
    || die "could not install ComfyUI's requirements — see the lines above"
  comfy_has_s2v || die "even the newest ComfyUI does not have the S2V nodes — please report this"
  ok "ComfyUI updated"
  RESTART=1
}

setup() {
  RESTART=0
  progress 1 "checking the server"
  [ -f "${CDIR}/main.py" ] && [ -x "$CPY" ] \
    || die "the video engine is not installed yet — first press Setup video in Video Studio"
  [ -s "${CDIR}/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" ] \
    || die "the video engine's text encoder is missing — run Setup video in Video Studio again"

  comfy_has_s2v || update_comfy

  local need=0 spec url rel size i have
  for spec in "${FILES[@]}"; do
    IFS='|' read -r url rel size <<<"$spec"
    [ -s "${CDIR}/models/${rel}" ] || need=$((need + size))
  done
  need=$((need + 1073741824))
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
    progress 99 "restarting the video engine with the new ComfyUI"
    bash "${HERE}/video.sh" stop >/dev/null 2>&1 || true
    bash "${HERE}/video.sh" start || die "the video engine did not start again — see logs/comfyui.log"
  fi
  touch "$READY"
  progress 100 "Wan 2.2 S2V is ready"
  ok "Wan 2.2 S2V (talking video) is ready — pick it under Model in Video Studio"
}

case "${1:-status}" in
  setup)  brand; setup ;;
  status)
    brand
    [ -f "$READY" ] && ok "installed" || warn "not installed — use Install under Model in Video Studio" ;;
  *) die "usage: bash s2v.sh [setup|status]" ;;
esac
