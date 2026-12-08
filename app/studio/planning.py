"""
Story planning: turning an idea (or the user's own Urdu script) into scenes,
and scenes into prompts. Pure functions — the LLM calls live in studio.py.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

CLIP_SECONDS = 5.0          # Wan 2.2 TI2V: 121 frames at 24 fps
MAX_CLIPS_PER_SCENE = 3
SECONDS_PER_SCENE = 8.0     # what the planner aims for
MAX_SCENES = 200

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def scene_count(minutes: float) -> int:
    return max(3, min(MAX_SCENES, round(float(minutes) * 60 / SECONDS_PER_SCENE)))


def clip_count(seconds: float) -> int:
    """How many 5-second clips cover a scene whose voice lasts `seconds`."""
    return max(1, min(MAX_CLIPS_PER_SCENE, math.ceil((max(0.5, seconds) + 0.2) / CLIP_SECONDS)))


def clean_llm(text: str) -> str:
    return _THINK.sub("", text or "").strip()


def extract_json_array(text: str) -> list[Any]:
    """The first JSON array in an LLM answer (code fences, chatter and <think> tolerated)."""
    t = clean_llm(text)
    t = re.sub(r"```(?:json)?", "", t)
    start = t.find("[")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    try:
                        val = json.loads(t[start:i + 1])
                        if isinstance(val, list):
                            return val
                    except json.JSONDecodeError:
                        pass
                    break
        start = t.find("[", start + 1)
    raise ValueError("the model did not return a JSON list")


def parse_beats(text: str) -> list[str]:
    """Numbered lines ("1. ...", "2) ...") from an outline answer."""
    beats = []
    for line in clean_llm(text).splitlines():
        m = re.match(r"^\s*(?:scene\s*)?(\d{1,3})\s*[.):\-]\s*(.+)$", line, re.I)
        if m and m.group(2).strip():
            beats.append(m.group(2).strip().strip("*").strip())
    return beats


def split_script(script: str) -> list[str]:
    """The user's own script: one scene per paragraph (or per line if no blank lines)."""
    script = (script or "").strip()
    if not script:
        return []
    paras = [p.strip() for p in re.split(r"\n\s*\n", script) if p.strip()]
    if len(paras) <= 1:
        paras = [p.strip() for p in script.splitlines() if p.strip()]
    return [" ".join(p.split()) for p in paras][:MAX_SCENES]


def outline_prompt(idea: str, n: int, names: list[str], style: str) -> list[dict[str, str]]:
    who = f" The main characters are: {', '.join(names)}." if names else ""
    return [
        {"role": "system", "content":
            "You write stories for short animated films. Answer with a numbered list only."},
        {"role": "user", "content":
            f"Write the outline of an animated {style} story in exactly {n} short scenes.{who}\n"
            f"Story idea: {idea}\n\n"
            f"Give {n} numbered lines (1. 2. 3. ...). Each line is ONE simple visual moment "
            "in English, max 20 words, saying who is where doing what. The story must have "
            "a beginning, a middle and a happy, clear ending. No other text."},
    ]


def scenes_prompt(idea: str, beats: list[tuple[int, str]], names: list[str],
                  previous: str) -> list[dict[str, str]]:
    who = (f"Characters (use these exact names in 'visual'): {', '.join(names)}.\n"
           if names else "")
    listing = "\n".join(f"{n}. {b}" for n, b in beats)
    return [
        {"role": "system", "content":
            "You turn story outlines into narrated scenes. You write natural, simple Urdu "
            "(Urdu script, not Roman Urdu) for children and families. Answer with JSON only."},
        {"role": "user", "content":
            f"Story idea: {idea}\n{who}"
            f"Story so far: {previous or '(start of the story)'}\n\n"
            f"Scenes to write:\n{listing}\n\n"
            "Return a JSON array, one object per scene, in the same order:\n"
            '[{"n": <scene number>, "narration": "<1-2 short Urdu sentences the narrator '
            'says, max 25 words, in Urdu script>", "visual": "<English description of the '
            'picture: who, where, doing what, camera framing; max 40 words>", "moving": '
            '<true if the scene needs real movement (walking, running, playing, flying, '
            'action); false if a still picture with a slow camera zoom is enough (talking, '
            'thinking, looking, a place or a feeling)>}]'},
    ]


def visuals_prompt(narrations: list[tuple[int, str]], names: list[str], style: str) -> list[dict[str, str]]:
    who = (f"Characters (use these exact names when they appear): {', '.join(names)}.\n"
           if names else "")
    listing = "\n".join(f"{n}. {t}" for n, t in narrations)
    return [
        {"role": "system", "content": "You are a storyboard artist. Answer with JSON only."},
        {"role": "user", "content":
            f"{who}For each narrated line of this {style} animated story, describe the picture.\n"
            f"{listing}\n\n"
            'Return a JSON array: [{"n": <number>, "visual": "<English: who, where, doing '
            'what, camera framing; max 40 words>", "moving": <true if it needs real movement '
            '(walking, running, playing, action); false if a still picture with a slow zoom '
            'is enough (talking, thinking, scenery)>}]'},
    ]


def as_bool(value: Any, default: bool = True) -> bool:
    """A model's true/false, tolerant of "yes", "false", 0, missing."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "1", "y"):
            return True
        if v in ("false", "no", "0", "n"):
            return False
    return default


def characters_in(text: str, characters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    low = (text or "").lower()
    return [c for c in characters if c.get("name") and c["name"].lower() in low]


def image_prompt(visual: str, present: list[dict[str, Any]], style: str) -> str:
    """Scene picture prompt: each character's trigger word goes next to its name."""
    text = visual
    for c in present:
        text = re.sub(re.escape(c["name"]), f"{c['trigger']} {c['name']}", text, count=1,
                      flags=re.I)
    return f"{text}, {style}, cinematic composition, high quality, detailed background"


def video_prompt(visual: str, style: str) -> str:
    return f"{visual}. {style}. Smooth natural motion, gentle camera movement, consistent characters."
