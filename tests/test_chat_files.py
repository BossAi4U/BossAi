"""
Files and ZIPs from chat: "is ki zip bana do" must give the user something to download.

Two halves:
  * server (app/deliverables.py): a request that asks for files tells the models to write each
    file in its own named block, in full — and a request that does not gets no note at all;
  * dashboard (static/dashboard.js): every fenced block of an answer becomes a download, and all
    of them one ZIP, built in the browser. That block of JavaScript has no DOM, so it is run here
    on its own with node (skipped when node is not installed) and the ZIP it makes is opened with
    Python's own zipfile, which is the real test that other programs can read it.
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.deliverables import FILES_NOTE, files_note_for, wants_files  # noqa: E402

JS = (ROOT / "app" / "static" / "dashboard.js").read_text(encoding="utf-8")
NODE = shutil.which("node")


# ---------------------------------------------------------------- server side

@pytest.mark.parametrize("text", [
    "is ki zip bana do",
    "make me a zip of a todo app",
    "write app.py and index.html for a clock",
    "I need the whole project as files",
    "download the script",
    "ek file bana do jo folder ke naam badal de",
    "اس کی فائل بنا دو",
    "mujhe is ka zip chahiye",
])
def test_requests_for_files_are_recognised(text):
    assert wants_files(text)


@pytest.mark.parametrize("text", [
    "explain how gradient descent works",
    "what is the capital of France",
    "compare postgres and mysql for our workload",
    "", None,
])
def test_ordinary_requests_get_no_note(text):
    assert not wants_files(text)


def test_the_note_follows_the_last_user_message_only():
    asks = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "now put it in a zip"}]
    assert files_note_for(asks) == FILES_NOTE
    later = asks + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "thanks, what is 2+2"}]
    assert files_note_for(later) == ""
    assert files_note_for([]) == "" and files_note_for(None) == ""


def test_the_note_tells_the_model_how_the_dashboard_finds_files():
    # the parser in dashboard.js reads exactly this: a fenced block, its path on the line before
    for need in ("own fenced block", "File: src/app.py", "COMPLETE content", "cannot create files or ZIPs"):
        assert need in FILES_NOTE


def test_python_and_javascript_agree_on_which_requests_want_files():
    if NODE is None:
        pytest.skip("node is not installed")
    prompts = ["is ki zip bana do", "write app.py", "explain gradient descent", "the project folder",
               "download it", "what is a file system", "اس کی فائل چاہیے", "hello there"]
    out = _node("process.stdout.write(JSON.stringify(PROMPTS.map(p => WANTS_FILES.test(p))))",
                prompts=prompts)
    # JavaScript has no file-name rule (it only decides whether to show buttons for unnamed code),
    # so the words must agree, and a bare file name such as "app.py" is allowed to differ
    js = dict(zip(prompts, json.loads(out)))
    for p in prompts:
        if "app.py" not in p:
            assert js[p] == wants_files(p), p


@pytest.mark.asyncio
async def test_the_models_that_write_the_answer_are_told(tmp_path):
    from tests.test_pipeline import rig
    r = await rig(tmp_path)
    try:
        d = await r.router.route("compare postgres and mysql for our workload")
        plain = r.orch._messages_for("general", [{"role": "user", "content": "compare postgres and mysql"}], d)
        asked = r.orch._messages_for("general", [{"role": "user", "content": "compare them and give me a zip"}], d)
        assert "FILES:" not in plain[0]["content"]
        assert "FILES:" in asked[0]["content"] and "File: src/app.py" in asked[0]["content"]

        seen: list = []
        real = r.synth.client.chat

        async def spy(model, messages, **kw):
            seen.append(messages)
            return await real(model, messages, **kw)
        r.synth.client.chat = spy
        results = await r.orch.run_collective(d, [{"role": "user", "content": "go"}])
        await r.synth.synthesize("compare them and give me a zip", results, d)
        await r.synth.synthesize("compare them", results, d)
        systems = [m[0]["content"] for m in seen if m and m[0]["role"] == "system"]
        assert any("FILES:" in s for s in systems) and any("FILES:" not in s for s in systems)
    finally:
        await r.teardown()
        r._cm.__exit__(None, None, None)


# ------------------------------------------------------------- dashboard side

def _block() -> str:
    start = JS.index("const WANTS_FILES")
    end = JS.index("/* ── end of files in a chat answer ── */")
    return JS[start:end]


def _node(body: str, **data) -> str:
    prog = (_block() + "\n;const DATA = " + json.dumps(data, ensure_ascii=False)
            + ";\nconst PROMPTS = DATA.prompts;\n" + body)
    p = subprocess.run([NODE, "-e", prog], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    return p.stdout


def _extract(text: str, asked: bool = False) -> list[dict]:
    out = _node("process.stdout.write(JSON.stringify(extractFiles(DATA.text, DATA.asked)))",
                text=text, asked=asked)
    return json.loads(out)


needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def test_the_file_helpers_do_not_touch_the_page():
    block = _block()
    for banned in ("document.", "window.", "S.chat", "el("):
        assert banned not in block, banned


@needs_node
def test_a_file_is_named_from_the_fence_the_line_before_or_a_first_line_comment():
    text = (
        "Here you go.\n\n"
        "```python title=\"app.py\"\nprint('a')\n```\n\n"
        "File: src/util.py\n```python\ndef f():\n    return 1\n```\n\n"
        "**index.html**\n```html\n<h1>hi</h1>\n```\n\n"
        "```js\n// file: static/app.js\nconsole.log(1)\n```\n"
    )
    files = _extract(text)
    assert [f["name"] for f in files] == ["app.py", "src/util.py", "index.html", "static/app.js"]
    assert all(f["named"] for f in files)
    assert files[1]["text"] == "def f():\n    return 1\n"


@needs_node
def test_names_with_several_dots_and_dotfiles_work_but_versions_are_not_files():
    text = ("`app.config.json`\n```json\n{}\n```\n"
            "File: .env.example\n```\nA=1\n```\n"
            "v1.2\n```python\nx = 1\n```\n")
    names = [f["name"] for f in _extract(text, asked=True)]
    assert names[:2] == ["app.config.json", ".env.example"]
    assert names[2] == "file-1.py"                       # "v1.2" is not a file name


@needs_node
def test_a_name_can_never_leave_the_zip_folder():
    text = ("File: ../../etc/passwd.txt\n```\nx\n```\n"
            "File: /etc/shadow.conf\n```\ny\n```\n"
            "File: C:\\Users\\me\\run.bat\n```\nz\n```\n")
    names = [f["name"] for f in _extract(text)]
    assert names == ["etc/passwd.txt", "etc/shadow.conf", "Users/me/run.bat"]
    assert not any(n.startswith(("/", "..")) or ".." in n.split("/") for n in names)


@needs_node
def test_two_files_with_one_name_both_survive():
    text = "File: a.py\n```\n1\n```\nFile: a.py\n```\n2\n```\n"
    assert [f["name"] for f in _extract(text)] == ["a.py", "a-2.py"]


@needs_node
def test_a_one_line_example_is_not_a_file_unless_the_user_asked_for_files():
    text = "Run this:\n```bash\npip install flask\n```\n"
    assert _extract(text) == []
    asked = _extract(text, asked=True)
    assert [f["name"] for f in asked] == ["file-1.sh"]
    long_code = "```python\n" + "\n".join(f"x{i} = {i}" for i in range(9)) + "\n```\n"
    assert [f["name"] for f in _extract(long_code)] == ["file-1.py"]


@needs_node
def test_a_cut_off_answer_still_gives_what_was_written():
    files = _extract("File: a.py\n```python\nprint(1)\nprint(2)")
    assert files and files[0]["name"] == "a.py" and "print(2)" in files[0]["text"]


@needs_node
def test_the_zip_opens_in_python_with_every_file_intact():
    files = [
        {"name": "app.py", "text": "print('سلام')\n"},
        {"name": "src/deep/util.py", "text": "x = 1\n" * 500},
        {"name": "README.md", "text": "# اردو + English\n"},
    ]
    out = _node("process.stdout.write(Buffer.from(zipBytes(DATA.files, new Date(2026, 11, 10, 3, 4, 6))).toString('base64'))",
                files=files)
    raw = base64.b64decode(out)
    zf = zipfile.ZipFile(io.BytesIO(raw))
    assert zf.testzip() is None
    assert zf.namelist() == [f["name"] for f in files]
    for f in files:
        assert zf.read(f["name"]).decode("utf-8") == f["text"]
    info = zf.getinfo("app.py")
    assert info.date_time == (2026, 12, 10, 3, 4, 6)
    assert raw[:4] == b"PK\x03\x04" and raw[-22:-18] == b"PK\x05\x06"


@needs_node
def test_an_empty_zip_is_still_a_valid_zip():
    out = _node("process.stdout.write(Buffer.from(zipBytes([])).toString('base64'))")
    assert zipfile.ZipFile(io.BytesIO(base64.b64decode(out))).namelist() == []


def test_the_chat_shows_the_buttons_under_an_answer_and_for_agent_runs():
    render = JS[JS.index("function renderChat()"):]
    render = render[:render.index("function traceView(")]
    assert "filesBar(m.body, WANTS_FILES.test(lastAsk))" in render
    assert "Open Build Studio" in render and "go('build')" in render
    bar = JS[JS.index("function filesBar("):JS.index("function renderChat()")]
    assert "Download" in bar and "zipBytes(files)" in bar and "application/zip" in bar
