#!/usr/bin/env bash
#  BOSS AI MODEL V2 — ltx.sh        Build By @Ali
#
#  LTX-2.5 (Lightricks, 22B) for Video Studio: video WITH its own sound, from
#  text or from a start photo. Installs the lower-VRAM ComfyUI pack the
#  official templates use (INT8 ConvRot model + text encoder), ~40 GB:
#      ltx-2.5-22b-distilled-transformer-comfy-int8-convrot   21.5 GB
#      gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot        15.4 GB
#      video VAE, audio VAE, x2 spatial upscaler                2.8 GB
#  Lightricks recommends a 32 GB+ GPU. On 24 GB it can run out of memory.
#
#  The model is GATED on Hugging Face. Once, before setup:
#    1. log in at https://huggingface.co/Lightricks/LTX-2.5 and accept the licence
#    2. make a READ token at https://huggingface.co/settings/tokens
#    3. on the server:  echo 'HF_TOKEN=hf_your_token' >> /workspace/BossAiModel/.env
#
#  Usage: bash ltx.sh [setup|status]
#  Lines starting with "@@ <percent> <text>" are progress for the dashboard.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_env

VDIR="${HERE}/comfyui"
CDIR="${VDIR}/ComfyUI"
CPY="${VDIR}/venv/bin/python"
READY="${HERE}/data/ltx.ready"
R="https://huggingface.co/Lightricks/LTX-2.5/resolve/main"
PAGE="https://huggingface.co/Lightricks/LTX-2.5"

# url | destination (relative to ComfyUI/models) | size in bytes
FILES=(
  "${R}/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors|diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors|21504034224"
  "${R}/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors|text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors|15372969374"
  "${R}/vae/ltx-2.5-video-vae-bf16.safetensors|vae/ltx-2.5-video-vae-bf16.safetensors|1472223346"
  "${R}/vae/ltx-2.5-audio-vae-bf16.safetensors|vae/ltx-2.5-audio-vae-bf16.safetensors|364866540"
  "${R}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors|latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors|995778752"
)
# progress range for each file (from to), roughly by size
RANGES=("8 56" "56 91" "91 95" "95 96" "96 98")

progress() { printf '@@ %s %s\n' "$1" "$2"; }
gb() { awk -v b="$1" 'BEGIN{printf "%.1f", b/1073741824}'; }

fetch() {   # url dest size pct-from pct-to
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

# Does this ComfyUI have the LTX-2.5 nodes the workflows use? (They are core
# ComfyUI nodes — no custom node pack — but only in recent versions.)
comfy_has_ltx25() {
  comfy_has_ltx_nodes && grep -rqil 'gemma4' "${CDIR}/comfy" 2>/dev/null   # LTX-2.5's text encoder
}
comfy_has_ltx_nodes() {
  grep -q 'LTXVDualCFGGuider' "${CDIR}/comfy_extras/nodes_lt.py" 2>/dev/null \
    && grep -q 'LTXVLatentUpsampler' "${CDIR}/comfy_extras/nodes_lt_upsampler.py" 2>/dev/null \
    && grep -q 'LTXVEmptyLatentAudio' "${CDIR}/comfy_extras/nodes_lt_audio.py" 2>/dev/null \
    && grep -q 'ManualSigmas' "${CDIR}/comfy_extras/nodes_custom_sampler.py" 2>/dev/null
}

update_comfy() {
  progress 3 "updating the video engine (ComfyUI) for LTX-2.5"
  info "this ComfyUI is too old for LTX-2.5 — updating it (your models and custom nodes stay)"
  command -v git >/dev/null 2>&1 || die "git is required to update ComfyUI (apt-get install git)"
  git_net -C "$CDIR" fetch --depth 1 origin HEAD || die "could not download the newer ComfyUI — check the internet connection"
  git -C "$CDIR" reset --hard FETCH_HEAD >/dev/null || die "could not update ComfyUI"
  progress 5 "installing the newer ComfyUI's requirements"
  "$CPY" -m pip install --no-cache-dir -q -r "${CDIR}/requirements.txt" \
    || die "could not install ComfyUI's requirements — see the lines above"
  comfy_has_ltx_nodes || die "even the newest ComfyUI does not have the LTX-2.5 nodes — please report this"
  ok "ComfyUI updated"
  RESTART=1
}

setup() {
  RESTART=0
  progress 1 "checking the server"
  [ -f "${CDIR}/main.py" ] && [ -x "$CPY" ] \
    || die "the video engine is not installed yet — first press Setup video in Video Studio"
  if [ -z "${HF_TOKEN:-}" ]; then
    die "LTX-2.5 is gated on Hugging Face. Accept its licence at ${PAGE} (logged in), make a READ token at https://huggingface.co/settings/tokens, then on the server run:  bash ${HERE}/set_token.sh  — and press Setup again."
  fi
  # a placeholder or a half-pasted token would only give a confusing error later
  case "$HF_TOKEN" in
    hf_*) ;;
    *) die "the HF_TOKEN saved in .env is not a Hugging Face token (it should start with hf_). Save a real one with:  bash ${HERE}/set_token.sh  — then press Setup again." ;;
  esac
  case "$HF_TOKEN" in
    *[!A-Za-z0-9_]*) die "the HF_TOKEN saved in .env has characters a Hugging Face token never has. Save it again with:  bash ${HERE}/set_token.sh  — then press Setup again." ;;
  esac
  progress 2 "checking your access to LTX-2.5"
  # the token goes to curl on its standard input (-K -), so it is not in the process list
  local code
  code="$(printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" \
          | curl -sIL --max-time 30 -K - -o /dev/null -w '%{http_code}' \
            "${R}/vae/ltx-2.5-audio-vae-bf16.safetensors" 2>/dev/null)"
  case "$code" in
    200) ok "Hugging Face access to LTX-2.5 confirmed" ;;
    401) die "Hugging Face does not accept the HF_TOKEN saved in .env (wrong, expired, revoked or a placeholder). Make a new READ token at https://huggingface.co/settings/tokens and save it with:  bash ${HERE}/set_token.sh  — then press Setup again." ;;
    403) die "the token is fine, but its Hugging Face account has no access to LTX-2.5 yet. Open ${PAGE} while logged in to the SAME account the token belongs to and press 'Agree and access' (a fine-grained token must also allow reading public gated repos). Then press Setup again." ;;
    000|"") die "could not reach Hugging Face. Check the server's internet connection, then press Setup again." ;;
    *) die "Hugging Face answered HTTP ${code} for the LTX-2.5 files. Press Setup again; if it repeats, run:  bash ${HERE}/diagnose.sh" ;;
  esac

  comfy_has_ltx25 || update_comfy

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
    progress 99 "restarting the video engine with the new ComfyUI"
    bash "${HERE}/video.sh" stop >/dev/null 2>&1 || true
    bash "${HERE}/video.sh" start || die "the video engine did not start again — see logs/comfyui.log"
  fi
  touch "$READY"
  progress 100 "LTX-2.5 is ready"
  ok "LTX-2.5 is ready — pick it under Model in Video Studio"
}

case "${1:-status}" in
  setup)  brand; setup ;;
  status)
    brand
    [ -f "$READY" ] && ok "installed" || warn "not installed — use Install LTX-2.5 in Video Studio" ;;
  *) die "usage: bash ltx.sh [setup|status]" ;;
esac
