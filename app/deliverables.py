"""
Files and ZIPs from chat.

The dashboard turns every fenced code block in an answer into a file the user can download,
and all of them together into a ZIP (see "files in a chat answer" in static/dashboard.js).
That only works well when the model writes each file in its own block, names it, and writes
all of it. Left alone, models often answer "I cannot create ZIP files" or use '...'.

So when a request asks for a file / files / a project / a ZIP, this note is added to the
system prompt of the models that write the answer. Nothing else changes: no extra model call,
nothing is stored, and a request that does not ask for files gets no note at all.
"""
from __future__ import annotations

import re

# file / zip words in English, and the Urdu-script spellings (Roman Urdu uses the English words:
# "is ki zip file bana do"). Keep in step with WANTS_FILES in static/dashboard.js.
_WANTS_FILES = re.compile(
    r"\b(?:zip|zipped|archive|download|downloadable|files?|project|folder)\b"
    r"|\.zip\b|فائل|زپ|ذپ",
    re.IGNORECASE,
)
# a file name with a known extension ("app.py", "index.html") also means a file is wanted
_FILE_NAME = re.compile(
    r"\b[\w-]+\.(?:py|js|jsx|ts|tsx|html|css|json|txt|md|csv|sh|bat|ps1|java|kt|go|rs|c|cpp|h|cs"
    r"|php|rb|sql|ya?ml|toml|xml|ini|env|zip)\b",
    re.IGNORECASE,
)

FILES_NOTE = (
    "\n\nFILES: this chat turns every fenced code block in your answer into a file the user "
    "can download, and all of them together into a ZIP. So when the user asks for a file, "
    "files, a project or a ZIP: put each file in its own fenced block, write its path on the "
    "line right before the fence (for example `File: src/app.py`), give the COMPLETE content of "
    "every file (no '...', no 'rest of the code here'), and keep the explanation short. Never "
    "say you cannot create files or ZIPs: the download buttons appear under your answer. Do "
    "not mention a file you did not write out in full."
)


def wants_files(text: str | None) -> bool:
    """Does this request ask for a file, files, a project or a ZIP?"""
    if not text:
        return False
    t = text[:4000]
    return bool(_WANTS_FILES.search(t) or _FILE_NAME.search(t))


def files_note_for(messages: list[dict[str, str]] | None) -> str:
    """The note to add when the LAST user message asks for files, else an empty string."""
    for m in reversed(messages or []):
        if m.get("role") == "user":
            return FILES_NOTE if wants_files(m.get("content")) else ""
    return ""
