#!/usr/bin/env bash
#  BOSS AI MODEL V8 — studio_best.sh       Build By Ali Raja
#
#  "Best quality" for Story Studio: Wan 2.2 image-to-video 14B (fp8, two
#  experts: high-noise + low-noise) with the lightx2v 4-step LoRAs, so the
#  bigger model runs in a few steps. ~31 GB of model files, nothing else.
#  Needs the video engine (Video Studio) — it reuses its text encoder.
#
#  Usage: bash studio_best.sh [setup|status]
#  Lines starting with "@@ <percent> <text>" are progress for the dashboard.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

CDIR="${HERE}/comfyui/ComfyUI"
READY="${HERE}/data/studio_best.ready"
R="https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"

# url | destination (relative to ComfyUI/models) | size in bytes
FILES=(
  "${R}/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors|diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors|14294742832"
  "${R}/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors|diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors|14294742832"
  "${R}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors|loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors|1226977424"
  "${R}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors|loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors|1226977424"
  "${R}/vae/wan_2.1_vae.safetensors|vae/wan_2.1_vae.safetensors|253815318"
)
# progress range for each file (from to), roughly by size
RANGES=("2 46" "46 90" "90 94" "94 98" "98 99")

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

setup() {
  progress 1 "checking the server"
  [ -f "${CDIR}/main.py" ] \
    || die "the video engine is not installed yet — first press Setup video in Video Studio"
  [ -s "${CDIR}/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" ] \
    || die "the video engine's text encoder is missing — run Setup video in Video Studio again"

  local need=0 spec url rel size i
  for spec in "${FILES[@]}"; do
    IFS='|' read -r url rel size <<<"$spec"
    [ -s "${CDIR}/models/${rel}" ] || need=$((need + size))
  done
  need=$((need + 1073741824))
  local have; have="$(df -PB1 "$HERE" | awk 'NR==2{print $4}')"
  if [ -n "$have" ] && [ "$have" -lt "$need" ]; then
    die "not enough disk: this needs about $(gb "$need") GB free, only $(gb "$have") GB is. Delete unused models in Model Hub, or use a Vast instance with a bigger disk."
  fi
  info "disk: $(gb "$have") GB free, about $(gb "$need") GB needed"

  for i in "${!FILES[@]}"; do
    IFS='|' read -r url rel size <<<"${FILES[$i]}"
    read -r from to <<<"${RANGES[$i]}"
    fetch "$url" "${CDIR}/models/${rel}" "$size" "$from" "$to"
  done

  touch "$READY"
  progress 100 "Best quality is ready"
  ok "Best quality (Wan 2.2 14B) is ready"
}

case "${1:-status}" in
  setup)  brand; setup ;;
  status)
    brand
    [ -f "$READY" ] && ok "installed" || warn "not installed — use Add Best quality in Story Studio" ;;
  *) die "usage: bash studio_best.sh [setup|status]" ;;
esac
