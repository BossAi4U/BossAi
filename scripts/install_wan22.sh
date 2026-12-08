#!/usr/bin/env bash
# BOSS AI MODEL V8 — WAN 2.2 model installer for an EXISTING ComfyUI instance.
# Safe/idempotent: never clones, upgrades, stops, or overwrites ComfyUI itself.
set -Eeuo pipefail

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/install_wan22.sh --comfy-dir /path/to/ComfyUI [--include-14b-t2v]

Installs the official WAN 2.2 5B hybrid model (text-to-video + image-to-video)
into the selected ComfyUI model folders and downloads official UI workflow
examples into ComfyUI/user/default/workflows/BOSS-WAN22.

Optional --include-14b-t2v downloads both official FP8 14B T2V experts too.
This requires substantial persistent disk and system RAM; it is not required
for the 5B hybrid workflow. The script does not touch a running ComfyUI process.
USAGE
}

COMFY_DIR=""
INCLUDE_14B=0
while (($#)); do
  case "$1" in
    --comfy-dir) COMFY_DIR="${2:-}"; shift 2 ;;
    --include-14b-t2v) INCLUDE_14B=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$COMFY_DIR" ]]; then
  # Safe convenience for common Vast.ai layouts. Only auto-select when exactly
  # one candidate exists; ambiguity must never choose a random ComfyUI tree.
  candidates=()
  for d in "${HOME:-}/ComfyUI" /workspace/ComfyUI /root/ComfyUI /opt/ComfyUI "$PWD/ComfyUI"; do
    [[ -n "$d" && -f "$d/main.py" ]] && candidates+=("$d")
  done
  if (( ${#candidates[@]} == 1 )); then
    COMFY_DIR="${candidates[0]}"
    echo "Auto-detected existing ComfyUI: $COMFY_DIR"
  else
    echo "ERROR: Could not uniquely detect an existing ComfyUI directory." >&2
    echo "Run: bash scripts/install_wan22.sh --comfy-dir /path/to/ComfyUI" >&2
    if (( ${#candidates[@]} > 1 )); then printf 'Candidates: %s\n' "${candidates[@]}" >&2; fi
    exit 2
  fi
fi
COMFY_DIR="$(cd "$COMFY_DIR" 2>/dev/null && pwd)" || { echo "ComfyUI directory not found" >&2; exit 2; }
[[ -f "$COMFY_DIR/main.py" ]] || { echo "No main.py found in $COMFY_DIR; refusing to install into an unknown directory." >&2; exit 2; }

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Run this on the Vast.ai RTX 5090 instance." >&2; exit 3
fi
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
echo "Detected GPU: $GPU_INFO"
if ! grep -qi '5090' <<<"$GPU_INFO"; then
  echo "WARNING: Expected RTX 5090; detected a different GPU. Check available VRAM before generation."
fi

for cmd in curl; do command -v "$cmd" >/dev/null 2>&1 || { echo "ERROR: $cmd is required" >&2; exit 3; }; done
if command -v aria2c >/dev/null 2>&1; then
  downloader=aria2
elif command -v wget >/dev/null 2>&1; then
  downloader=wget
else
  echo "ERROR: install wget or aria2 first" >&2; exit 3
fi

mkdir -p "$COMFY_DIR/models/diffusion_models" "$COMFY_DIR/models/text_encoders" "$COMFY_DIR/models/vae" \
         "$COMFY_DIR/user/default/workflows/BOSS-WAN22"

# Avoid filling the root filesystem silently. The 5B set is roughly 15 GB;
# reserve 20 GB for downloads, temporary files and generated outputs.
AVAIL_GB="$(df -BG "$COMFY_DIR" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')"
NEED_GB=20
(( INCLUDE_14B )) && NEED_GB=55
if [[ -n "$AVAIL_GB" ]] && (( AVAIL_GB < NEED_GB )); then
  echo "ERROR: only ${AVAIL_GB}GB free at $COMFY_DIR; need at least ${NEED_GB}GB free." >&2
  echo "Attach/expand a persistent Vast volume, then rerun." >&2
  exit 4
fi

BASE="https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"
download() {
  local url="$1" dest="$2"
  if [[ -s "$dest" ]]; then echo "Already present: $dest"; return; fi
  echo "Downloading $(basename "$dest") …"
  if [[ "$downloader" == aria2 ]]; then
    aria2c -c -x 8 -s 8 -k 1M --file-allocation=none -d "$(dirname "$dest")" -o "$(basename "$dest")" "$url"
  else
    wget -c --progress=bar:force:noscroll -O "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  [[ -s "$dest" ]] || { echo "Download failed or empty: $dest" >&2; exit 5; }
}

# Official 5B hybrid model supports both T2V and I2V and is the default
# balanced preset for a single 32GB card.
download "$BASE/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors" "$COMFY_DIR/models/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"
download "$BASE/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" "$COMFY_DIR/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
download "$BASE/vae/wan2.2_vae.safetensors" "$COMFY_DIR/models/vae/wan2.2_vae.safetensors"

# Optional higher-capacity 14B text-to-video experts. FP8 is selected for
# lower memory use; ComfyUI offload still needs sufficient host RAM.
if (( INCLUDE_14B )); then
  download "$BASE/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors" "$COMFY_DIR/models/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors"
  download "$BASE/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors" "$COMFY_DIR/models/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors"
  download "$BASE/vae/wan_2.1_vae.safetensors" "$COMFY_DIR/models/vae/wan_2.1_vae.safetensors"
fi

WF="$COMFY_DIR/user/default/workflows/BOSS-WAN22"
curl -fL --retry 3 "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/video_wan2_2_5B_ti2v.json" -o "$WF/wan22-5b-ti2v-ui.json"
if (( INCLUDE_14B )); then
  curl -fL --retry 3 "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/video_wan2_2_14B_t2v.json" -o "$WF/wan22-14b-t2v-ui.json"
fi

cat <<EOF2

WAN 2.2 model files installed into:
  $COMFY_DIR/models

Official ComfyUI workflow templates downloaded into:
  $WF

NEXT STEPS:
  1. Restart/reload your EXISTING ComfyUI so it scans the new models.
  2. Open the WAN 2.2 workflow from the BOSS-WAN22 workflow folder.
  3. Run a small test in ComfyUI first.
  4. For BOSS API integration, export the tested graph using 'Save (API Format)'
     and copy that JSON into BOSS AI's config/workflows/ as wan22-video.json.
  5. Set multimodal.comfyui_url in BOSS config/settings.yaml to this ComfyUI URL,
     then POST /v1/multimodal/probe.

This installer does NOT stop or modify your running ComfyUI, does NOT install
custom nodes, and does NOT claim a generation test has passed. See docs/WAN22_VASTAI.md.
EOF2
