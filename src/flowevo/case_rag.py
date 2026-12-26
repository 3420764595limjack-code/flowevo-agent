import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np


class LRUCaseCache:
    def __init__(self, maxsize: int = 128, ttl_seconds: float = 300.0) -> None:
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._data: OrderedDict[str, tuple[float, list[dict[str, Any]]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> list[dict[str, Any]] | None:
        entry = self._data.get(key)
        if entry is None:
            self.misses += 1
            return None
        ts, value = entry
        if (time.monotonic() - ts) > self.ttl_seconds:
            self._data.pop(key, None)
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key: str, value: list[dict[str, Any]]) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (time.monotonic(), value)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "size": len(self._data),
            "maxsize": self.maxsize,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
        }


class LocalCaseRetriever:
    def __init__(
        self,
        cases_path: Path,
        cache_maxsize: int = 128,
        cache_ttl_seconds: float = 300.0,
    ) -> None:
        self.cases_path = cases_path
        self.cases_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = LRUCaseCache(maxsize=cache_maxsize, ttl_seconds=cache_ttl_seconds)
        self._cases: list[dict[str, Any]] = []
        self._index_version = 0
        self._vectorizer: Any = None
        self._matrix: Any = None
        self.reload()

    def reload(self) -> None:
        if self.cases_path.exists():
            raw = json.loads(self.cases_path.read_text(encoding="utf-8"))
            self._cases = raw if isinstance(raw, list) else []
        else:
            self._cases = []
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._index_version += 1
        self._cache.clear()
        if not self._cases:
            self._vectorizer = None
            self._matrix = None
            return
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]

        texts = [
            " ".join(
                [
                    str(c.get("title", "")),
                    str(c.get("kind", "")),
                    str(c.get("summary", "")),
                    str(c.get("resolution", "")),
                ]
            )
            for c in self._cases
        ]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=2048)
        self._matrix = self._vectorizer.fit_transform(texts)

    def add_case(self, case: dict[str, Any]) -> None:
        self._cases.append(case)
        self.cases_path.write_text(
            json.dumps(self._cases, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._rebuild_index()

    def _make_cache_key(self, query: str, top_k: int) -> str:
        norm = " ".join(query.lower().strip().split())
        digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]
        return f"v{self._index_version}:k{top_k}:{digest}"

    def search(self, query: str, top_k: int = 3) -> tuple[list[dict[str, Any]], bool]:
        if not self._cases or self._vectorizer is None or self._matrix is None:
            return [], False
        key = self._make_cache_key(query, top_k)
        cached = self._cache.get(key)
        if cached is not None:
            return cached, True

        q_vec = self._vectorizer.transform([query])
        sims = (self._matrix @ q_vec.T).toarray().ravel()
        order = np.argsort(-sims)[:top_k]
        results: list[dict[str, Any]] = []
        for idx in order:
            score = float(sims[idx])
            if score <= 0.0:
                continue
            item = dict(self._cases[int(idx)])
            item["similarity"] = round(score, 4)
            results.append(item)
        self._cache.put(key, results)
        return results, False

    def cache_stats(self) -> dict[str, Any]:
        return self._cache.stats()
