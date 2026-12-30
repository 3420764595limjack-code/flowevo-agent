import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np


class LRUCaseCache:
    def __init__(
        self,
        maxsize: int = 128,
        ttl_seconds: float = 300.0,
        semantic_threshold: float = 0.75,
    ) -> None:
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self.semantic_threshold = semantic_threshold
        self._data: OrderedDict[str, tuple[float, str, np.ndarray | None, list[dict[str, Any]]]] = OrderedDict()
        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0

    def get(
        self,
        key: str,
        scope: str,
        query_vec: np.ndarray | None = None,
    ) -> list[dict[str, Any]] | None:
        now = time.monotonic()
        entry = self._data.get(key)
        if entry is not None:
            ts, _, _, value = entry
            if (now - ts) <= self.ttl_seconds:
                self._data.move_to_end(key)
                self.exact_hits += 1
                return value
            self._data.pop(key, None)

        if query_vec is not None and float(np.linalg.norm(query_vec)) > 0.0:
            best_key: str | None = None
            best_sim = -1.0
            expired: list[str] = []
            for k, (ts, sc, vec, _) in self._data.items():
                if (now - ts) > self.ttl_seconds:
                    expired.append(k)
                    continue
                if sc != scope or vec is None:
                    continue
                sim = float(np.dot(query_vec, vec))
                if sim > best_sim:
                    best_sim = sim
                    best_key = k
            for k in expired:
                self._data.pop(k, None)
            if best_key is not None and best_sim >= self.semantic_threshold:
                self._data.move_to_end(best_key)
                self.semantic_hits += 1
                return self._data[best_key][3]

        self.misses += 1
        return None

    def put(
        self,
        key: str,
        scope: str,
        value: list[dict[str, Any]],
        query_vec: np.ndarray | None = None,
    ) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (time.monotonic(), scope, query_vec, value)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()

    def stats(self) -> dict[str, Any]:
        hits = self.exact_hits + self.semantic_hits
        total = hits + self.misses
        return {
            "size": len(self._data),
            "maxsize": self.maxsize,
            "hits": hits,
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "hit_rate": round(hits / total, 4) if total else 0.0,
        }


class LocalCaseRetriever:
    def __init__(
        self,
        cases_path: Path,
        cache_maxsize: int = 128,
        cache_ttl_seconds: float = 300.0,
        semantic_threshold: float = 0.75,
    ) -> None:
        self.cases_path = cases_path
        self.cases_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = LRUCaseCache(
            maxsize=cache_maxsize,
            ttl_seconds=cache_ttl_seconds,
            semantic_threshold=semantic_threshold,
        )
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
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=4096)
        self._matrix = self._vectorizer.fit_transform(texts)

    def add_case(self, case: dict[str, Any]) -> None:
        self._cases.append(case)
        self.cases_path.write_text(
            json.dumps(self._cases, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._rebuild_index()

    def _make_cache_key(self, query: str, top_k: int) -> tuple[str, str]:
        norm = " ".join(query.lower().strip().split())
        digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]
        scope = f"v{self._index_version}:k{top_k}"
        return f"{scope}:{digest}", scope

    def search(self, query: str, top_k: int = 3) -> tuple[list[dict[str, Any]], bool]:
        if not self._cases or self._vectorizer is None or self._matrix is None:
            return [], False
        key, scope = self._make_cache_key(query, top_k)
        q_sparse = self._vectorizer.transform([query])
        q_dense = q_sparse.toarray().ravel().astype(np.float32)
        q_norm = float(np.linalg.norm(q_dense))
        q_unit = (q_dense / q_norm) if q_norm > 0.0 else None

        cached = self._cache.get(key, scope=scope, query_vec=q_unit)
        if cached is not None:
            return cached, True

        sims = (self._matrix @ q_sparse.T).toarray().ravel()
        order = np.argsort(-sims)[:top_k]
        results: list[dict[str, Any]] = []
        for idx in order:
            score = float(sims[idx])
            if score <= 0.0:
                continue
            item = dict(self._cases[int(idx)])
            item["similarity"] = round(score, 4)
            results.append(item)
        self._cache.put(key, scope=scope, value=results, query_vec=q_unit)
        return results, False

    def cache_stats(self) -> dict[str, Any]:
        return self._cache.stats()
