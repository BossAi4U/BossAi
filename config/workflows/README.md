# ComfyUI workflows go here

**Build By Ali Raja**

This directory is empty on purpose. A ComfyUI workflow depends entirely on which
custom nodes and checkpoints **you** have installed, so one cannot be shipped or
guessed — a guessed workflow produces a confident request that fails deep inside
a node on your machine.

## How to add one

1. Build the workflow in your own ComfyUI until it produces what you want.
2. **Save (API Format)** — not the normal Save. The API format is a JSON object
   keyed by node id.
3. Drop the `.json` in this directory. The name decides which capability picks
   it up:

| Capability | Name must contain one of |
|---|---|
| image generation | `image`, `sdxl`, `flux`, `txt2img`, `sd` |
| video generation | `video`, `wan`, `ltx`, `hunyuan`, `cogvideo`, `svd`, `animate` |

e.g. `flux-image.json`, `wan-video-720p.json`

## Making it parameterised

Replace the values you want the API to control with these placeholders, as
literal strings:

| Placeholder | Image | Video |
|---|---|---|
| `{{PROMPT}}` | ✓ | ✓ |
| `{{NEGATIVE}}` | ✓ | ✓ |
| `{{WIDTH}}` `{{HEIGHT}}` | ✓ | ✓ |
| `{{STEPS}}` `{{CFG}}` `{{SEED}}` | ✓ | ✓ |
| `{{BATCH}}` | ✓ | |
| `{{FRAMES}}` `{{FPS}}` | | ✓ |
| `{{IMAGE}}` | | ✓ (image-to-video) |

Example, inside a CLIPTextEncode node:

```json
"6": {
  "class_type": "CLIPTextEncode",
  "inputs": { "text": "{{PROMPT}}", "clip": ["4", 1] }
}
```

A placeholder the request cannot fill is reported as an error naming it — it is
never passed through to ComfyUI as a literal `{{PROMPT}}`.

## Rules this engine follows

- It talks to your **existing** ComfyUI. It never installs one, adds nodes, or
  touches your models.
- Image and video take an **EXCLUSIVE** GPU lease, and the arbiter refuses one
  while another process is holding VRAM — your existing video system has
  priority.
- The first real run of each workflow **measures** its peak VRAM, and that
  measured number is what the arbiter admits against afterwards.
- Workflows must end in a Save node, or the run reports "completed but produced
  no output files".

## WAN 2.2 on Vast.ai (BOSS AI V5)

For an RTX 5090 32GB instance, see `docs/WAN22_VASTAI.md` and run
`bash scripts/install_wan22.sh --comfy-dir /path/to/ComfyUI` from the project
root. This installs the official WAN 2.2 TI2V 5B hybrid weights into an
**existing** ComfyUI (supports text-to-video and image-to-video) and downloads
the official UI workflow template. An optional FP8 14B T2V expert pair is
available with `--include-14b-t2v` if sufficient persistent disk and host RAM
are available.

Important: ComfyUI's regular UI workflow JSON is not the same as its API-format
JSON. Test the official template in ComfyUI, then use **Save (API Format)** and
place that exported JSON in this directory as `wan22-video.json`. BOSS will not
submit a UI-format graph to the API because that would fail unpredictably.
