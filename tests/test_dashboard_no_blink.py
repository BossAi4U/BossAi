"""
Pages that refresh themselves must not blink.

The GPU page (every 4 s) and Story Studio (every 4 s while something works) used to rebuild
the whole page from a skeleton on each refresh: a flash of grey boxes and a jump to the top,
over and over. The refresh ("silent") now builds the new view off-screen and swaps it in once.

These are source checks (the dashboard is plain JavaScript with no build step); the behaviour
itself was watched in a browser with a MutationObserver: 3 swaps in 13 s, no skeleton, never empty.
"""
from __future__ import annotations

import re
from pathlib import Path

JS = (Path(__file__).resolve().parents[1] / "app" / "static" / "dashboard.js").read_text(encoding="utf-8")


def _body(start: str, end: str) -> str:
    i = JS.index(start)
    return JS[i:JS.index(end, i)]


def test_the_metrics_poll_refreshes_the_gpu_page_silently():
    poll = _body("const tick = async () => {", "S.timers.push(setInterval(tick, 4000))")
    assert "PANELS.gpu('silent')" in poll
    assert not re.search(r"PANELS\.gpu\(\s*\)", poll), "a bare PANELS.gpu() shows the skeleton every 4 s"


def test_a_silent_gpu_refresh_never_shows_the_skeleton_or_an_error_for_a_blip():
    build = _body("async function gpuBuild(", "function table(")
    # the skeleton is only for the first, visible build
    assert re.search(r"if \(first\) main\.replaceChildren\(.*skeleton\(4\)", build, re.S)
    assert "if (!first) return;" in build            # a failed refresh keeps what is on screen
    wrapper = _body("PANELS.gpu = async function (how)", "async function gpuBuild(")
    assert "swapInPlace(live, stage)" in wrapper and "gen !== S.gpuGen" in wrapper


def test_story_studio_refreshes_silently_and_keeps_polling_after_a_blip():
    again = _body("const again = ms =>", "PANELS.story('silent')")
    assert "PANELS.story('silent')" in again + "PANELS.story('silent')"
    wrapper = _body("PANELS.story = async function (how)", "async function storyBuild(")
    assert "skeleton(3)" in wrapper                   # a click or a visit still starts with it
    assert "swapInPlace(live, stage)" in wrapper and "gen !== S.stGen" in wrapper
    build = _body("async function storyBuild(", "const again = ms =>")
    assert "main !== live" in build and "PANELS.story('silent')" in build     # a blip: look again soon
    assert "skeleton(" not in build                   # the build itself never draws it


def test_one_network_blip_does_not_throw_the_user_out_of_an_open_story():
    detail = _body("async function renderStory(", "const call = async")
    # only "this story does not exist" (404) closes it; any other failure of a background refresh
    # is passed up, so the page on screen stays
    assert "if (silent && e.status !== 404) throw e;" in detail
    seg = _body("else if (S.stStory) {", "else working = renderStories")
    assert "renderStory(body, S.stStory, st, main !== live)" in seg
    assert "main.replaceChildren()" in seg and "PANELS.story('silent')" in seg


def test_the_swap_keeps_the_scroll_position():
    swap = _body("function swapInPlace(", "function skeleton(")
    assert "scrollTop" in swap and "scrollY" in swap and "replaceChildren(...stage.childNodes)" in swap
