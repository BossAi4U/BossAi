# BOSS AI V5 — WAN 2.2 on Vast.ai (RTX 5090 32GB)

## What this adds

BOSS V4 already has a queued video adapter that submits API-format workflows to
an existing ComfyUI instance. It deliberately does not install or alter that
instance. V5 adds a safe, repeatable WAN 2.2 model setup script for Vast.ai.

## Recommended model plan

- **Default: WAN 2.2 TI2V 5B hybrid** — one model supports text-to-video and
  image-to-video. This is the practical first install on a single 32GB GPU.
- **Optional: WAN 2.2 T2V A14B FP8** — higher-capacity text-to-video option,
  downloaded only with `--include-14b-t2v`. It uses two expert weights and
  requires substantial disk and host RAM. It is not a promise of faster output.
- WAN 2.2 I2V A14B is not installed by this script; the 5B hybrid handles I2V
  without adding another large expert pair.

A 5090 is fast, but “full speed” depends on frame count, resolution, steps,
model/offload mode, host RAM, PCIe and storage. Start with short 480p/576p clips
and modest frame counts, then benchmark. Do not run text LLMs and video jobs
concurrently if they compete for VRAM. BOSS's exclusive GPU lease is retained.

## Install on Vast.ai

1. Attach persistent storage to the Vast instance. Keep at least 20GB free for
   the 5B set; use at least 55GB free before choosing the optional 14B T2V set.
2. Locate your existing ComfyUI folder. Do not create a second ComfyUI if you
   already have one managing video jobs.
3. From the BOSS AI project root run:

   ```bash
   bash scripts/install_wan22.sh --comfy-dir /path/to/ComfyUI
   ```

   Optional 14B T2V experts:

   ```bash
   bash scripts/install_wan22.sh --comfy-dir /path/to/ComfyUI --include-14b-t2v
   ```

4. Reload/restart ComfyUI during a maintenance window so it rescans models.
   The script itself does not stop or restart it.
5. Open `BOSS-WAN22/wan22-5b-ti2v-ui.json` in ComfyUI and run a small test.
6. Once it works, use **Save (API Format)** in ComfyUI and copy that API JSON
   into `BossAiModel/config/workflows/wan22-video.json`. The UI workflow JSON
   and API workflow JSON are different formats; do not copy the UI graph into
   BOSS's API workflow folder.
7. Set `multimodal.comfyui_url` in `config/settings.yaml` to the reachable
   ComfyUI URL. From BOSS, call `POST /v1/multimodal/probe` and check
   `GET /v1/multimodal/status`.

## Safety and limitations

- The installer requires an explicit existing ComfyUI path and checks for
  `main.py`; it will not clone or overwrite ComfyUI.
- Downloads are resumable and existing non-empty model files are skipped.
- It does not install third-party custom nodes or update PyTorch/CUDA.
- The official UI workflow template is not automatically an API-format graph.
  Export a tested API graph before using BOSS's video endpoint.
- First generation is the real compatibility test. Verify output, peak VRAM,
  host RAM, latency and thermal behavior on the actual Vast instance.

## Official references

- ComfyUI Wan 2.2 guide: https://docs.comfy.org/tutorials/video/wan/wan2_2
- Official ComfyUI workflow templates: https://github.com/Comfy-Org/workflow_templates
- Official repackaged weights: https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged
