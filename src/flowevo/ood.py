import numpy as np

from .schemas import ClusterInfo


class PrototypeOODDetector:
    def __init__(
        self,
        distance_threshold: float = 0.35,
        min_cluster_size: int = 15,
        knn_k: int = 10,
        fusion_weight_knn: float = 0.5,
        calibration_quantile: float = 0.95,
    ) -> None:
        self.distance_threshold = distance_threshold
        self.min_cluster_size = min_cluster_size
        self.knn_k = knn_k
        self.fusion_weight_knn = fusion_weight_knn
        self.calibration_quantile = calibration_quantile
        self.prototypes: dict[int, np.ndarray] = {}
        self.class_names: dict[int, str] = {}
        self._knn_index: object | None = None
        self._knn_mean: float = 0.0
        self._knn_std: float = 1.0
        self._score_mean: float = 0.0
        self._score_std: float = 1.0
        self._score_threshold: float | None = None
        self._use_fusion: bool = False

    @staticmethod
    def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.maximum(norms, eps)

    def fit_prototypes(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        class_names: dict[int, str] | None = None,
    ) -> dict[int, np.ndarray]:
        normed = self._l2_normalize(embeddings.astype(np.float32))
        self.prototypes = {}
        for cls_id in sorted(np.unique(labels).tolist()):
            cls_vecs = normed[labels == cls_id]
            mean_vec = cls_vecs.mean(axis=0, keepdims=True)
            self.prototypes[int(cls_id)] = self._l2_normalize(mean_vec)[0]
        if class_names is not None:
            self.class_names = dict(class_names)
        self._fit_knn_index(normed)
        return self.prototypes

    def _fit_knn_index(self, normed_embeddings: np.ndarray) -> None:
        if len(normed_embeddings) < 2:
            self._knn_index = None
            return
        from sklearn.neighbors import NearestNeighbors  # type: ignore[import-untyped]

        k = min(self.knn_k, len(normed_embeddings))
        self._knn_index = NearestNeighbors(n_neighbors=k, metric="cosine").fit(normed_embeddings)

    def _knn_distances(self, normed_embeddings: np.ndarray) -> np.ndarray:
        if self._knn_index is None:
            raise RuntimeError("kNN index is empty. Call fit_prototypes() first.")
        dists, _ = self._knn_index.kneighbors(normed_embeddings)  # type: ignore[attr-defined]
        return dists[:, -1].astype(np.float32)

    def _proto_distances(self, normed_embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.prototypes:
            raise RuntimeError("Prototypes are empty. Call fit_prototypes() first.")
        cls_ids = sorted(self.prototypes.keys())
        proto_mat = np.stack([self.prototypes[c] for c in cls_ids], axis=0)
        sims = normed_embeddings @ proto_mat.T
        best_idx = np.argmax(sims, axis=1)
        max_sim = sims[np.arange(len(sims)), best_idx]
        distances = (1.0 - max_sim).astype(np.float32)
        nearest_cls = np.array([cls_ids[i] for i in best_idx], dtype=np.int64)
        return distances, nearest_cls

    def calibrate_fusion(
        self,
        cal_embeddings: np.ndarray,
        cal_scores: np.ndarray,
        quantile: float | None = None,
    ) -> float:
        q = self.calibration_quantile if quantile is None else quantile
        normed = self._l2_normalize(cal_embeddings.astype(np.float32))
        knn_d = self._knn_distances(normed)
        neg_max_s = -cal_scores.max(axis=1).astype(np.float32)

        self._knn_mean = float(knn_d.mean())
        self._knn_std = max(float(knn_d.std()), 1e-8)
        self._score_mean = float(neg_max_s.mean())
        self._score_std = max(float(neg_max_s.std()), 1e-8)

        w = self.fusion_weight_knn
        fused_cal = w * ((knn_d - self._knn_mean) / self._knn_std) + (1.0 - w) * (
            (neg_max_s - self._score_mean) / self._score_std
        )
        self._score_threshold = float(np.quantile(fused_cal, q))
        self._use_fusion = True
        return self._score_threshold

    def score(
        self,
        embeddings: np.ndarray,
        scores: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        normed = self._l2_normalize(embeddings.astype(np.float32))
        proto_dists, nearest_cls = self._proto_distances(normed)
        if self._use_fusion and scores is not None and self._score_threshold is not None:
            knn_d = self._knn_distances(normed)
            neg_max_s = -scores.max(axis=1).astype(np.float32)
            w = self.fusion_weight_knn
            ood_score = (
                w * ((knn_d - self._knn_mean) / self._knn_std)
                + (1.0 - w) * ((neg_max_s - self._score_mean) / self._score_std)
            ).astype(np.float32)
            is_unknown = ood_score > self._score_threshold
            return ood_score, nearest_cls, is_unknown
        is_unknown = proto_dists > self.distance_threshold
        return proto_dists, nearest_cls, is_unknown

    def cluster_unknowns_with_members(
        self,
        embeddings: np.ndarray,
        flow_ids: list[str],
        min_cluster_size: int | None = None,
        top_k_reps: int = 8,
    ) -> tuple[list[ClusterInfo], dict[str, list[str]], int]:
        if len(embeddings) == 0:
            return [], {}, 0
        min_size = min_cluster_size or self.min_cluster_size
        if len(embeddings) < min_size:
            return [], {}, len(embeddings)
        normed = self._l2_normalize(embeddings.astype(np.float32))
        labels = self._run_clustering(normed, min_size)

        clusters: list[ClusterInfo] = []
        members_by_cluster: dict[str, list[str]] = {}
        noise_count = 0
        for cid in sorted(set(labels.tolist())):
            mask = labels == cid
            if cid == -1 or int(mask.sum()) < min_size:
                noise_count += int(mask.sum())
                continue
            pts = normed[mask]
            idx = np.where(mask)[0]
            centroid = self._l2_normalize(pts.mean(axis=0, keepdims=True))[0]
            cos_to_center = pts @ centroid
            compactness = float(cos_to_center.mean())
            rep_order = np.argsort(-cos_to_center)[:top_k_reps]
            rep_ids = [flow_ids[int(idx[i])] for i in rep_order]
            cluster_name = f"cluster_{cid:03d}"
            members_by_cluster[cluster_name] = [flow_ids[int(i)] for i in idx]

            nearest_name, nearest_dist = self._nearest_known(centroid)
            kind = "possible_drift" if nearest_dist < self.distance_threshold else "candidate_new_class"
            clusters.append(
                ClusterInfo(
                    cluster_id=cluster_name,
                    size=int(mask.sum()),
                    compactness=round(compactness, 4),
                    nearest_known_class=nearest_name,
                    nearest_known_distance=round(nearest_dist, 4),
                    representative_flow_ids=rep_ids,
                    suggested_kind=kind,
                )
            )
        clusters.sort(key=lambda c: c.size, reverse=True)
        return clusters, members_by_cluster, noise_count

    def cluster_unknowns(
        self,
        embeddings: np.ndarray,
        flow_ids: list[str],
        min_cluster_size: int | None = None,
        top_k_reps: int = 8,
    ) -> tuple[list[ClusterInfo], int]:
        clusters, _, noise_count = self.cluster_unknowns_with_members(
            embeddings, flow_ids, min_cluster_size=min_cluster_size, top_k_reps=top_k_reps
        )
        return clusters, noise_count

    def _nearest_known(self, vec: np.ndarray) -> tuple[str, float]:
        if not self.prototypes:
            return "unknown", 1.0
        best_cls = -1
        best_sim = -2.0
        for cls_id, proto in self.prototypes.items():
            sim = float(np.dot(vec, proto))
            if sim > best_sim:
                best_sim = sim
                best_cls = cls_id
        return self.class_names.get(best_cls, f"class_{best_cls}"), float(1.0 - best_sim)

    @staticmethod
    def _run_clustering(normed: np.ndarray, min_cluster_size: int) -> np.ndarray:
        try:
            from sklearn.cluster import HDBSCAN  # type: ignore[import-untyped]

            return HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean").fit_predict(normed)
        except ImportError:
            pass
        try:
            import hdbscan  # type: ignore[import-untyped]

            clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")
            return clusterer.fit_predict(normed)
        except ImportError:
            pass
        try:
            from sklearn.cluster import DBSCAN  # type: ignore[import-untyped]

            return DBSCAN(eps=0.35, min_samples=max(2, min_cluster_size // 2), metric="cosine").fit_predict(normed)
        except ImportError:
            return np.full(len(normed), -1, dtype=np.int64)
