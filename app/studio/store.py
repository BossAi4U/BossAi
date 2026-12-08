"""A folder of JSON records (one folder per character / story) that survive restarts."""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

_ID = re.compile(r"^[a-f0-9]{10}$")


class Store:
    def __init__(self, root: Path, record: str) -> None:
        self.root = Path(root)
        self.record = record           # "character.json" / "story.json"
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:10]

    def dir(self, rid: str) -> Path:
        if not _ID.match(rid or ""):
            raise KeyError("unknown id")
        return self.root / rid

    def get(self, rid: str) -> dict[str, Any]:
        p = self.dir(rid) / self.record
        try:
            return json.loads(p.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise KeyError("not found") from e

    def save(self, rec: dict[str, Any]) -> dict[str, Any]:
        rec["updated_at"] = time.time()
        d = self.dir(rec["id"])
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / (self.record + ".tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), "utf-8")
        tmp.replace(d / self.record)
        return rec

    def all(self) -> list[dict[str, Any]]:
        out = []
        for p in self.root.glob(f"*/{self.record}"):
            try:
                out.append(json.loads(p.read_text("utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(out, key=lambda r: r.get("created_at", 0), reverse=True)

    def delete(self, rid: str) -> None:
        d = self.dir(rid)
        if d.is_dir():
            shutil.rmtree(d)
