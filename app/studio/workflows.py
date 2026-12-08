"""
ComfyUI API-format workflows for the studio, built in code.

Only core ComfyUI nodes plus ComfyUI_IPAdapter_plus (installed by studio.sh)
are used; their input names were checked against the node sources.
"""

from __future__ import annotations

from typing import Any

SDXL_CKPT = "sd_xl_base_1.0.safetensors"
IPA_MODEL = "ip-adapter-plus_sdxl_vit-h.safetensors"
CLIP_VISION = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"

IMG_NEGATIVE = (
    "blurry, low quality, deformed, extra fingers, extra limbs, bad anatomy, "
    "text, watermark, signature, cropped, duplicate, two heads, ugly"
)

STYLES = {
    "cartoon": "2D cartoon, clean bold outlines, flat bright colours, children's animation style",
    "pixar": "3D animated film style, soft lighting, expressive, high quality render",
    "anime": "anime style, cel shading, vibrant colours",
    "storybook": "storybook watercolour illustration, soft textures, warm colours",
    "realistic": "photorealistic, natural lighting, detailed",
}


def style_text(style: str) -> str:
    return STYLES.get(style, STYLES["cartoon"])


def sdxl_image(
    prompt: str,
    *,
    negative: str = IMG_NEGATIVE,
    width: int = 1024,
    height: int = 1024,
    seed: int = 1,
    steps: int = 30,
    cfg: float = 6.5,
    batch: int = 1,
    loras: list[tuple[str, float]] | None = None,
    ref_image: str | None = None,
    ref_weight: float = 0.7,
    prefix: str = "boss/studio",
) -> dict[str, Any]:
    """SDXL text-to-image; optional LoRAs (chained) and an IP-Adapter reference."""
    wf: dict[str, Any] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SDXL_CKPT}},
    }
    model: list = ["1", 0]
    clip: list = ["1", 1]
    for i, (name, strength) in enumerate(loras or []):
        nid = str(20 + i)
        wf[nid] = {"class_type": "LoraLoader", "inputs": {
            "model": model, "clip": clip, "lora_name": name,
            "strength_model": float(strength), "strength_clip": float(strength)}}
        model, clip = [nid, 0], [nid, 1]
    if ref_image:
        wf["10"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": IPA_MODEL}}
        wf["11"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION}}
        wf["12"] = {"class_type": "LoadImage", "inputs": {"image": ref_image}}
        wf["13"] = {"class_type": "IPAdapterAdvanced", "inputs": {
            "model": model, "ipadapter": ["10", 0], "image": ["12", 0],
            "weight": float(ref_weight), "weight_type": "linear", "combine_embeds": "concat",
            "start_at": 0.0, "end_at": 1.0, "embeds_scaling": "V only",
            "clip_vision": ["11", 0]}}
        model = ["13", 0]
    wf.update({
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {
            "width": int(width) // 8 * 8, "height": int(height) // 8 * 8, "batch_size": int(batch)}},
        "6": {"class_type": "KSampler", "inputs": {
            "model": model, "seed": int(seed), "steps": int(steps), "cfg": float(cfg),
            "sampler_name": "dpmpp_2m", "scheduler": "karras",
            "positive": ["3", 0], "negative": ["4", 0], "latent_image": ["5", 0],
            "denoise": 1.0}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": prefix}},
    })
    return wf


def sdxl_refresh(
    image: str,
    prompt: str,
    *,
    width: int,
    height: int,
    denoise: float = 0.3,
    seed: int = 1,
    steps: int = 20,
    loras: list[tuple[str, float]] | None = None,
    ref_image: str | None = None,
    ref_weight: float = 0.45,
    prefix: str = "boss/studio",
) -> dict[str, Any]:
    """
    Light image-to-image over a frame with the characters' LoRAs: the picture
    keeps its layout, faces are pulled back to the trained look. Used on the
    last frame of a clip before the next clip starts from it.
    """
    wf = sdxl_image(prompt, width=width, height=height, seed=seed, steps=steps,
                    loras=loras, ref_image=ref_image, ref_weight=ref_weight, prefix=prefix)
    del wf["5"]
    wf["30"] = {"class_type": "LoadImage", "inputs": {"image": image}}
    wf["31"] = {"class_type": "ImageScale", "inputs": {
        "image": ["30", 0], "upscale_method": "lanczos",
        "width": int(width) // 8 * 8, "height": int(height) // 8 * 8, "crop": "center"}}
    wf["32"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["31", 0], "vae": ["1", 2]}}
    wf["6"]["inputs"].update(latent_image=["32", 0], denoise=float(denoise))
    return wf


UPSCALE_MODEL = "RealESRGAN_x2plus.pth"
RIFE_NODE = "RIFE VFI"
RIFE_CKPT = "rife47.pth"


def smooth_and_sharp(wf: dict[str, Any], *, interpolate: bool, upscale: bool) -> dict[str, Any]:
    """
    Fast HD for a Wan workflow: after decoding, double the frames with RIFE
    (the clip is made with half the frames) and upscale 2x with Real-ESRGAN,
    then hand the result to CreateVideo.
    """
    create = next((k for k, n in wf.items() if n["class_type"] == "CreateVideo"), None)
    if create is None:
        raise ValueError("the video workflow has no CreateVideo node")
    frames = wf[create]["inputs"]["images"]
    if interpolate:
        wf["70"] = {"class_type": RIFE_NODE, "inputs": {
            "ckpt_name": RIFE_CKPT, "frames": frames, "clear_cache_after_n_frames": 10,
            "multiplier": 2, "fast_mode": True, "ensemble": True, "scale_factor": 1.0}}
        frames = ["70", 0]
    if upscale:
        wf["71"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": UPSCALE_MODEL}}
        wf["72"] = {"class_type": "ImageUpscaleWithModel", "inputs": {
            "upscale_model": ["71", 0], "image": frames}}
        frames = ["72", 0]
    wf[create]["inputs"]["images"] = frames
    return wf


WAN14_HIGH = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
WAN14_LOW = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
WAN14_LORA_HIGH = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
WAN14_LORA_LOW = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
WAN14_VAE = "wan_2.1_vae.safetensors"            # the 14B models use the Wan 2.1 VAE
WAN_TEXT = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
WAN14_FPS = 16                                   # the 14B models make 16 frames a second


def wan14b_i2v(
    prompt: str,
    negative: str,
    image: str,
    *,
    width: int,
    height: int,
    frames: int = 81,
    steps: int = 4,
    seed: int = 1,
    fps: int = WAN14_FPS,
    prefix: str = "boss/wan14b",
) -> dict[str, Any]:
    """
    Wan 2.2 image-to-video 14B, "Best quality": the high-noise expert lays out
    the motion for the first half of the steps, the low-noise expert finishes
    the detail. The lightx2v LoRAs make a few steps (cfg 1) enough.
    """
    half = max(1, int(steps) // 2)
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": WAN14_HIGH, "weight_dtype": "default"}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": WAN14_LOW, "weight_dtype": "default"}},
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": WAN14_LORA_HIGH, "strength_model": 1.0}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["2", 0], "lora_name": WAN14_LORA_LOW, "strength_model": 1.0}},
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": 5.0}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": 5.0}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": WAN_TEXT, "type": "wan", "device": "default"}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["7", 0]}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["7", 0]}},
        "10": {"class_type": "VAELoader", "inputs": {"vae_name": WAN14_VAE}},
        "11": {"class_type": "LoadImage", "inputs": {"image": image}},
        "12": {"class_type": "WanImageToVideo", "inputs": {
            "positive": ["8", 0], "negative": ["9", 0], "vae": ["10", 0],
            "width": int(width) // 16 * 16, "height": int(height) // 16 * 16,
            "length": int(frames), "batch_size": 1, "start_image": ["11", 0]}},
        "13": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["5", 0], "add_noise": "enable", "noise_seed": int(seed), "steps": int(steps),
            "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
            "positive": ["12", 0], "negative": ["12", 1], "latent_image": ["12", 2],
            "start_at_step": 0, "end_at_step": half, "return_with_leftover_noise": "enable"}},
        "14": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["6", 0], "add_noise": "disable", "noise_seed": 0, "steps": int(steps),
            "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
            "positive": ["12", 0], "negative": ["12", 1], "latent_image": ["13", 0],
            "start_at_step": half, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["10", 0]}},
        "16": {"class_type": "CreateVideo", "inputs": {"fps": int(fps), "images": ["15", 0]}},
        "17": {"class_type": "SaveVideo", "inputs": {
            "filename_prefix": prefix, "format": "auto", "codec": "auto", "video": ["16", 0]}},
    }


def links_ok(wf: dict[str, Any]) -> bool:
    """Every [node, slot] link points at a node that exists."""
    for node in wf.values():
        for v in node["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in wf:
                return False
    return True
