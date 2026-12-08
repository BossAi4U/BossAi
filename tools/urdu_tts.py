"""
Urdu narration for Story Studio — Meta MMS-TTS Urdu (Arabic script).
Licence: CC-BY-NC 4.0 (non-commercial use only).

Runs in the studio's own Python (studio/venv), never in the engine's:

    python tools/urdu_tts.py --selftest
    python tools/urdu_tts.py --jobs jobs.json      # [{"text": "...", "out": "a.wav"}, ...]

Prints one JSON line per finished file: {"out": ..., "seconds": ...}.
Long text is split at sentence ends, spoken piece by piece and joined with a
short pause, because the model degrades on very long inputs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import wave
from pathlib import Path

MODEL = "facebook/mms-tts-urd-script_arabic"
PAUSE_S = 0.35
MAX_CHARS = 220


def split_text(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[۔؟!?.\n])\s*", text) if p.strip()]
    out: list[str] = []
    for p in parts:
        while len(p) > MAX_CHARS:                      # very long sentence: cut at a comma or space
            cut = max(p.rfind("،", 0, MAX_CHARS), p.rfind(",", 0, MAX_CHARS), p.rfind(" ", 0, MAX_CHARS))
            cut = cut if cut > 40 else MAX_CHARS
            out.append(p[:cut].strip()); p = p[cut:].strip()
        if p:
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--jobs")
    a = ap.parse_args()

    import numpy as np
    import torch
    from transformers import AutoTokenizer, VitsModel

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = VitsModel.from_pretrained(MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    rate = int(model.config.sampling_rate)

    def speak(text: str) -> "np.ndarray":
        pieces = []
        gap = np.zeros(int(rate * PAUSE_S), dtype=np.float32)
        for s in split_text(text):
            inputs = tok(s, return_tensors="pt").to(device)
            if inputs["input_ids"].shape[-1] < 2:
                continue
            with torch.no_grad():
                wav = model(**inputs).waveform[0].float().cpu().numpy()
            pieces += [wav, gap]
        if not pieces:
            raise ValueError("nothing speakable in this text")
        return np.concatenate(pieces)

    def save(audio, out: Path) -> float:
        out.parent.mkdir(parents=True, exist_ok=True)
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
            w.writeframes(pcm.tobytes())
        return len(audio) / rate

    if a.selftest:
        secs = len(speak("السلام علیکم، یہ ایک آزمائش ہے۔")) / rate
        print(json.dumps({"selftest": "ok", "seconds": round(secs, 2), "device": device}))
        return 0

    if not a.jobs:
        ap.error("--jobs or --selftest")
    jobs = json.loads(Path(a.jobs).read_text("utf-8"))
    failed = 0
    for j in jobs:
        try:
            secs = save(speak(j["text"]), Path(j["out"]))
            print(json.dumps({"out": j["out"], "seconds": round(secs, 3)}), flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(json.dumps({"out": j["out"], "error": f"{type(e).__name__}: {e}"}), flush=True)
    return 1 if failed == len(jobs) and jobs else 0


if __name__ == "__main__":
    sys.exit(main())
