"""
BOSS AI MODEL V8 — response cache
Build By Ali Raja

Section 12. Two layers:

* exact     — hash(prompt + model set + params). Safe and cheap.
* semantic  — embed the prompt, match above a cosine threshold. Powerful and
              dangerous, so it is off for the classes where a near-miss answer
              is worse than no answer at all (code, debugging, maths,
              creative), and off for any message inside a thread.

Redis if reachable, in-process LRU otherwise. The engine must boot and serve on
a server where Redis was never installed — discovery never confirmed it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from app.config import CacheCfg

log = logging.getLogger("boss.cache")


@dataclass
class CacheHit:
    answer: str
    kind: str  # "exact" | "semantic"
    similarity: float | None = None
    age_s: float = 0.0
    models_used: list[str] | None = None


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class _LRU:
    def __init__(self, maxsize: int = 512) -> None:
        self.maxsize = maxsize
        self._d: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> tuple[float, Any] | None:
        item = self._d.get(key)
        if item is None:
            return None
        self._d.move_to_end(key)
        return item

    def set(self, key: str, value: Any) -> None:
        self._d[key] = (time.time(), value)
        self._d.move_to_end(key)
        while len(self._d) > self.maxsize:
            self._d.popitem(last=False)

    def clear(self) -> int:
        n = len(self._d)
        self._d.clear()
        return n

    def __len__(self) -> int:
        return len(self._d)


class ResponseCache:
    def __init__(
        self,
        cfg: CacheCfg,
        *,
        redis_client: Any | None = None,
        embed_fn=None,
    ) -> None:
        self.cfg = cfg
        self.redis = redis_client
        self.embed_fn = embed_fn  # async (list[str]) -> list[list[float]]
        self._exact = _LRU(1024)
        self._semantic: list[tuple[list[float], str, float, str]] = []  # vec, answer, ts, prompt
        self._semantic_max = 400
        self.hits = {"exact": 0, "semantic": 0}
        self.misses = 0

    @property
    def semantic_available(self) -> bool:
        return bool(self.cfg.semantic_enabled and self.embed_fn)

    # -- keys --------------------------------------------------------------

    @staticmethod
    def exact_key(prompt: str, models: list[str], params: dict[str, Any]) -> str:
        payload = json.dumps(
            {"p": prompt, "m": sorted(models), "o": {k: params[k] for k in sorted(params)}},
            sort_keys=True,
            ensure_ascii=False,
        )
        return "boss:exact:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def semantic_allowed(self, request_class: str, *, in_thread: bool) -> tuple[bool, str]:
        if not self.semantic_available:
            return False, "semantic cache not available (no embedding model)"
        if request_class in (self.cfg.semantic_exclude_classes or []):
            return False, f"semantic cache disabled for '{request_class}'"
        if in_thread:
            # In a conversation, a similar-looking question usually means
            # something different because of what came before it.
            return False, "semantic cache skipped inside a thread"
        return True, ""

    # -- lookup ------------------------------------------------------------

    async def get(
        self,
        prompt: str,
        models: list[str],
        params: dict[str, Any],
        *,
        request_class: str = "general_chat",
        in_thread: bool = False,
    ) -> CacheHit | None:
        if not self.cfg.enabled:
            return None

        key = self.exact_key(prompt, models, params)
        rec = await self._read(key, self.cfg.exact_ttl_s)
        if rec is not None:
            ts, value = rec
            self.hits["exact"] += 1
            log.debug("exact cache hit")
            return CacheHit(
                answer=value.get("answer", ""),
                kind="exact",
                age_s=round(time.time() - ts, 1),
                models_used=value.get("models_used"),
            )

        allowed, _why = self.semantic_allowed(request_class, in_thread=in_thread)
        if allowed:
            hit = await self._semantic_lookup(prompt)
            if hit is not None:
                self.hits["semantic"] += 1
                return hit

        self.misses += 1
        return None

    async def _semantic_lookup(self, prompt: str) -> CacheHit | None:
        try:
            vecs = await self.embed_fn([prompt])  # type: ignore[misc]
        except Exception as e:
            log.debug("semantic cache embedding failed: %s", e)
            return None
        if not vecs:
            return None
        q = vecs[0]
        now = time.time()
        best: tuple[float, str, float] | None = None
        self._semantic = [
            e for e in self._semantic if now - e[2] <= self.cfg.semantic_ttl_s
        ]
        for vec, answer, ts, _p in self._semantic:
            sim = _cosine(q, vec)
            if sim >= self.cfg.semantic_threshold and (best is None or sim > best[0]):
                best = (sim, answer, ts)
        if best is None:
            return None
        log.info("semantic cache hit at similarity %.4f", best[0])
        return CacheHit(
            answer=best[1], kind="semantic", similarity=round(best[0], 4),
            age_s=round(now - best[2], 1),
        )

    # -- store -------------------------------------------------------------

    async def put(
        self,
        prompt: str,
        models: list[str],
        params: dict[str, Any],
        answer: str,
        *,
        request_class: str = "general_chat",
        in_thread: bool = False,
    ) -> None:
        if not self.cfg.enabled or not answer.strip():
            return
        key = self.exact_key(prompt, models, params)
        await self._write(key, {"answer": answer, "models_used": models}, self.cfg.exact_ttl_s)

        allowed, _ = self.semantic_allowed(request_class, in_thread=in_thread)
        if allowed:
            try:
                vecs = await self.embed_fn([prompt])  # type: ignore[misc]
                if vecs:
                    self._semantic.append((vecs[0], answer, time.time(), prompt[:200]))
                    if len(self._semantic) > self._semantic_max:
                        self._semantic = self._semantic[-self._semantic_max :]
            except Exception as e:
                log.debug("semantic cache store failed: %s", e)

    # -- specialist-level cache -------------------------------------------

    async def get_specialist(self, model: str, prompt: str, params: dict) -> str | None:
        """
        Caching individual specialist answers means a failed synthesis can be
        re-run without paying for every model again.
        """
        if not self.cfg.enabled:
            return None
        key = "boss:spec:" + hashlib.sha256(
            json.dumps({"m": model, "p": prompt, "o": params}, sort_keys=True).encode()
        ).hexdigest()
        rec = await self._read(key, self.cfg.exact_ttl_s)
        return rec[1].get("answer") if rec else None

    async def put_specialist(self, model: str, prompt: str, params: dict, answer: str) -> None:
        if not self.cfg.enabled or not answer.strip():
            return
        key = "boss:spec:" + hashlib.sha256(
            json.dumps({"m": model, "p": prompt, "o": params}, sort_keys=True).encode()
        ).hexdigest()
        await self._write(key, {"answer": answer}, self.cfg.exact_ttl_s)

    # -- backends ----------------------------------------------------------

    async def _read(self, key: str, ttl: int) -> tuple[float, dict] | None:
        if self.redis is not None:
            try:
                raw = await self.redis.get(key)
                if raw:
                    obj = json.loads(raw)
                    return float(obj.get("_ts", time.time())), obj
            except Exception as e:
                log.warning("redis read failed, falling back to memory: %s", e)
                self.redis = None
        item = self._exact.get(key)
        if item is None:
            return None
        ts, value = item
        if ttl and time.time() - ts > ttl:
            return None
        return ts, value

    async def _write(self, key: str, value: dict, ttl: int) -> None:
        value = {**value, "_ts": time.time()}
        if self.redis is not None:
            try:
                await self.redis.set(key, json.dumps(value), ex=ttl or None)
                return
            except Exception as e:
                log.warning("redis write failed, falling back to memory: %s", e)
                self.redis = None
        self._exact.set(key, value)

    async def clear(self) -> dict[str, int]:
        n_sem = len(self._semantic)
        self._semantic.clear()
        n_mem = self._exact.clear()
        n_redis = 0
        if self.redis is not None:
            try:
                async for k in self.redis.scan_iter(match="boss:*"):
                    await self.redis.delete(k)
                    n_redis += 1
            except Exception as e:
                log.warning("redis clear failed: %s", e)
        return {"memory": n_mem, "semantic": n_sem, "redis": n_redis}

    def stats(self) -> dict[str, Any]:
        total = self.hits["exact"] + self.hits["semantic"] + self.misses
        return {
            "enabled": self.cfg.enabled,
            "backend": "redis" if self.redis is not None else "memory",
            "semantic_available": self.semantic_available,
            "hits_exact": self.hits["exact"],
            "hits_semantic": self.hits["semantic"],
            "misses": self.misses,
            "hit_rate": round((total - self.misses) / total, 3) if total else 0.0,
            "entries_memory": len(self._exact),
            "entries_semantic": len(self._semantic),
        }
