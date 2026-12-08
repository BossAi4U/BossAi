"""
Files attached in chat: code/text, PDF, Word and zip become text; secrets,
binaries and junk folders do not reach the model; limits are reported.
"""

from __future__ import annotations

import base64
import io
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.file_extract import ExtractError, extract  # noqa: E402


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def _docx(paragraphs: list[str]) -> bytes:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = ('<?xml version="1.0" encoding="UTF-8"?>'
           '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
           f"<w:body>{body}</w:body></w:document>")
    return _zip({"word/document.xml": xml.encode(), "[Content_Types].xml": b"<Types/>"})


def _pdf(text: str) -> bytes:
    """A minimal one-page PDF with real text, built by hand."""
    stream = f"BT /F1 18 Tf 50 700 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + o + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref))
    return out.getvalue()


def test_code_file_is_read_as_text():
    r = extract("app.py", b"def hello():\n    return 'hi'\n")
    assert r.kind == "text" and "def hello" in r.text and not r.truncated


def test_long_file_is_cut_and_says_so():
    r = extract("big.txt", b"x" * 5000, max_chars=1000)
    assert r.truncated and "[cut" in r.text and len(r.text) < 1200


def test_binary_and_secrets_are_refused():
    with pytest.raises(ExtractError):
        extract("tool.exe", b"MZ\x00\x00\x00binary")
    with pytest.raises(ExtractError):
        extract(".env", b"OPENAI_KEY=sk-123")
    with pytest.raises(ExtractError):
        extract("photo.png", b"\x89PNG\r\n\x1a\n")


def test_docx_paragraphs_come_through():
    r = extract("report.docx", _docx(["Quarterly report", "Sales grew 12%"]))
    assert r.kind == "docx"
    assert "Quarterly report" in r.text and "Sales grew 12%" in r.text


def test_pdf_text_comes_through():
    pytest.importorskip("pypdf")
    r = extract("doc.pdf", _pdf("Hello BOSS PDF"))
    assert r.kind == "pdf" and "Hello BOSS PDF" in r.text


def test_zip_reads_code_and_skips_junk_and_secrets():
    data = _zip({
        "site/README.md": b"# My site",
        "site/index.html": b"<h1>Hi</h1>",
        "site/app.js": b"console.log(1)",
        "site/.env": b"SECRET=1",
        "site/node_modules/lib/index.js": b"junk",
        "site/logo.png": b"\x89PNG\r\n\x1a\n...",
    })
    r = extract("site.zip", data)
    assert r.kind == "zip"
    assert set(r.files) == {"site/README.md", "site/index.html", "site/app.js"}
    assert "<h1>Hi</h1>" in r.text and "SECRET" not in r.text and "junk" not in r.text
    assert "site/.env" in r.skipped and "site/logo.png" in r.skipped


def test_zip_content_respects_the_budget():
    data = _zip({f"f{i}.py": b"y" * 3000 for i in range(20)})
    r = extract("p.zip", data, max_chars=10_000)
    assert r.truncated and len(r.text) < 12_000
    assert len(r.files) == 20          # every file is still listed by name


# --- API -------------------------------------------------------------------

from tests.test_api import KEY, api  # noqa: E402,F401  (fixture reuse)


def test_extract_endpoint(api):
    client, _, _ = api
    b64 = "data:text/plain;base64," + base64.b64encode(b"print('ok')").decode()
    r = client.post("/v1/files/extract", headers=KEY, json={"name": "a.py", "data_b64": b64})
    assert r.status_code == 200, r.text
    assert "print('ok')" in r.json()["text"]
    bad = client.post("/v1/files/extract", headers=KEY, json={"name": "a.py", "data_b64": "@@@"})
    assert bad.status_code == 422
    sec = client.post("/v1/files/extract", headers=KEY,
                      json={"name": ".env", "data_b64": base64.b64encode(b"K=1").decode()})
    assert sec.status_code == 422
