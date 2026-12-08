"""
Turn a file the user attached in chat into text a model can read.

Supported: code / text files, PDF (needs pypdf), Word .docx, and .zip archives
of those. Images are not read here: the dashboard sends them to the vision
model instead.

Nothing is written to disk and nothing is executed. A zip is read in memory
with hard limits on member count and uncompressed size, so a zip bomb costs a
bounded amount of work. Anything cut is reported as truncated: a model told it
saw "the file" when it saw half of it gives confident wrong answers.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from xml.etree import ElementTree

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_CHARS = 40_000   # ~10k tokens: fits Ollama's 16k context with room to answer

TEXT_EXT = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv", ".json", ".jsonl",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env.example", ".xml",
    ".html", ".htm", ".css", ".scss", ".sass", ".less", ".js", ".jsx", ".mjs",
    ".cjs", ".ts", ".tsx", ".vue", ".svelte", ".py", ".pyi", ".ipynb", ".java",
    ".kt", ".kts", ".scala", ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".cs", ".swift", ".m", ".rb", ".php", ".pl", ".lua", ".r", ".dart", ".sql",
    ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".dockerfile", ".gradle",
    ".properties", ".tf", ".graphql", ".proto", ".svg",
}
TEXT_NAMES = {"dockerfile", "makefile", "readme", "license", ".gitignore",
              ".dockerignore", "procfile", "requirements.txt"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

# folders inside a zip that are never worth a model's attention
SKIP_DIRS = {"node_modules", ".git", "__pycache__", "venv", ".venv", "env",
             "dist", "build", ".next", ".idea", ".vscode", "vendor", "target",
             ".mypy_cache", ".pytest_cache", "__MACOSX"}
# never forwarded, even if they are text: they are where secrets live
SECRET_NAMES = {".env", "id_rsa", "id_ed25519", ".npmrc", ".pypirc", "credentials.json"}

ZIP_MAX_MEMBERS = 2000
ZIP_MAX_TOTAL = 60 * 1024 * 1024     # uncompressed bytes we are willing to read
ZIP_MAX_MEMBER = 2 * 1024 * 1024


class ExtractError(ValueError):
    """The file cannot be read; the message says why, in words for the user."""


@dataclass
class Extracted:
    name: str
    kind: str                      # text | pdf | docx | zip
    text: str
    chars: int = 0
    truncated: bool = False
    files: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    note: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name, "kind": self.kind, "text": self.text,
            "chars": self.chars, "truncated": self.truncated,
            "files": self.files[:200], "file_count": len(self.files),
            "skipped": self.skipped[:50], "skipped_count": len(self.skipped),
            "note": self.note,
        }


def _ext(name: str) -> str:
    n = name.lower()
    if n.endswith(".env.example"):
        return ".env.example"
    return PurePosixPath(n).suffix


def is_image(name: str) -> bool:
    return _ext(name) in IMAGE_EXT


def _is_secret(base: str) -> bool:
    base = base.lower()
    if base in (".env.example", ".env.sample", ".env.template"):
        return False
    return base in SECRET_NAMES or base.startswith(".env") or base.endswith((".pem", ".key"))


def _is_text_name(name: str) -> bool:
    base = PurePosixPath(name.lower()).name
    return _ext(name) in TEXT_EXT or base in TEXT_NAMES


def _decode(data: bytes) -> str | None:
    """Text, or None if this looks binary."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):          # UTF-16 (Windows Notepad)
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            return None
    if b"\x00" in data[:8192]:
        return None
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    # mostly-text with a few odd bytes (latin-1 files): keep it readable
    text = data.decode("utf-8", errors="replace")
    if text.count("�") > max(20, len(text) // 50):
        return None
    return text


def _pdf(data: bytes) -> tuple[str, str | None]:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ExtractError(
            "PDF reading needs the pypdf package on the server. Run `bash boot.sh` "
            "once (it installs it), or: ./venv/bin/pip install pypdf"
        ) from e
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:  # noqa: BLE001
                raise ExtractError("this PDF is password-protected") from None
        pages = []
        for i, page in enumerate(reader.pages, 1):
            t = (page.extract_text() or "").strip()
            if t:
                pages.append(f"--- page {i} ---\n{t}")
    except ExtractError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ExtractError(f"could not read this PDF: {type(e).__name__}") from e
    if not pages:
        return "", ("no text found — this PDF is probably scanned images. Take a "
                    "screenshot of the page and attach that instead (needs a vision model).")
    return "\n\n".join(pages), None


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            info = z.getinfo("word/document.xml")
            if info.file_size > ZIP_MAX_TOTAL:
                raise ExtractError("this Word file is too large to read")
            xml = z.read(info)
    except KeyError as e:
        raise ExtractError("this does not look like a Word .docx file") from e
    except zipfile.BadZipFile as e:
        raise ExtractError("this .docx file is damaged (or is an old .doc — save it as .docx)") from e
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as e:
        raise ExtractError("this Word file is damaged") from e
    out = []
    for p in root.iter(f"{_W}p"):
        parts = []
        for node in p.iter():
            if node.tag == f"{_W}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{_W}tab":
                parts.append("\t")
            elif node.tag in (f"{_W}br", f"{_W}cr"):
                parts.append("\n")
        out.append("".join(parts))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _zip(data: bytes, max_chars: int) -> Extracted:
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise ExtractError("this zip file is damaged") from e
    files: list[str] = []
    skipped: list[str] = []
    blocks: list[str] = []
    used = 0
    read_total = 0
    truncated = False
    with z:
        members = [i for i in z.infolist() if not i.is_dir()]
        if len(members) > ZIP_MAX_MEMBERS:
            truncated = True
            members = members[:ZIP_MAX_MEMBERS]
        # small, shallow files first: README and config tell a model the most
        members.sort(key=lambda i: (i.filename.count("/"),
                                    0 if "readme" in i.filename.lower() else 1,
                                    i.file_size))
        for info in members:
            path = info.filename
            parts = PurePosixPath(path).parts
            base = parts[-1].lower() if parts else ""
            if any(p in SKIP_DIRS for p in parts[:-1]) or _is_secret(base):
                skipped.append(path)
                continue
            if not _is_text_name(path) or info.file_size > ZIP_MAX_MEMBER:
                skipped.append(path)
                continue
            if read_total + info.file_size > ZIP_MAX_TOTAL:
                truncated = True
                skipped.append(path)
                continue
            raw = z.read(info)
            read_total += len(raw)
            text = _decode(raw)
            if text is None:
                skipped.append(path)
                continue
            files.append(path)
            block = f"===== {path} =====\n{text.strip()}\n"
            room = max_chars - used
            if room <= 200:
                truncated = True
                continue           # still list the file name, just no content
            if len(block) > room:
                block = block[:room] + "\n… [cut: file continues]\n"
                truncated = True
            blocks.append(block)
            used += len(block)
    tree = "\n".join(f"  {f}" for f in sorted(files)[:300])
    header = f"Project files ({len(files)} readable):\n{tree}\n\n"
    text = header + "\n".join(blocks)
    note = None
    if not files:
        note = "no readable text or code files inside this zip"
    return Extracted(name="", kind="zip", text=text, chars=len(text),
                     truncated=truncated, files=files, skipped=skipped, note=note)


def extract(name: str, data: bytes, *, max_chars: int = DEFAULT_MAX_CHARS) -> Extracted:
    name = (name or "file").strip()[:200] or "file"
    if not data:
        raise ExtractError("the file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ExtractError(f"the file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    ext = _ext(name)
    base = PurePosixPath(name.lower()).name

    if ext in IMAGE_EXT:
        raise ExtractError("images are read by the vision model, not as text")
    if _is_secret(base):
        raise ExtractError("this looks like a secrets file (.env, keys) — it is not sent to the model")

    note = None
    if ext == ".pdf" or data[:5] == b"%PDF-":
        text, note = _pdf(data)
        kind = "pdf"
    elif ext == ".docx":
        text, kind = _docx(data), "docx"
    elif ext == ".doc":
        raise ExtractError("old .doc files cannot be read — open it in Word and save as .docx")
    elif ext == ".zip" or (data[:4] == b"PK\x03\x04" and not _is_text_name(name)):
        out = _zip(data, max_chars)
        out.name = name
        return out
    else:
        text = _decode(data)
        if text is None:
            raise ExtractError(
                f"'{name}' is a binary file, not text. Supported: code and text "
                "files, PDF, Word .docx, .zip, and images (with a vision model).")
        kind = "text"

    text = text.strip()
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars] + "\n… [cut: the file is longer than the model can read at once]"
    if not text and note is None:
        note = "the file has no text"
    return Extracted(name=name, kind=kind, text=text, chars=len(text),
                     truncated=truncated, note=note)
