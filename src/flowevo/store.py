import json
import sqlite3
from pathlib import Path
from typing import Any

from .schemas import ApprovalRequest, ModelVersionInfo, utc_now_iso


class FlowEvoStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_versions (
                    version TEXT PRIMARY KEY,
                    parent_version TEXT,
                    stage INTEGER NOT NULL,
                    seen_classes_json TEXT NOT NULL,
                    class_names_json TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    memory_path TEXT NOT NULL,
                    storage_bytes INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS prediction_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    total_flows INTEGER NOT NULL,
                    known_flows INTEGER NOT NULL,
                    unknown_flows INTEGER NOT NULL,
                    class_distribution_json TEXT NOT NULL,
                    mean_latency_ms REAL NOT NULL,
                    empty_flow_rate REAL NOT NULL,
                    truncated_rate REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS quarantine_flows (
                    flow_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    pred_class INTEGER,
                    ood_distance REAL,
                    embedding_ref TEXT,
                    stats_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cluster_mappings (
                    cluster_id TEXT PRIMARY KEY,
                    data_path TEXT NOT NULL,
                    sample_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS approvals (
                    request_id TEXT PRIMARY KEY,
                    cluster_id TEXT NOT NULL,
                    proposed_label TEXT,
                    decision TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def register_version(self, info: ModelVersionInfo) -> None:
        with self._connect() as conn:
            if info.status == "production":
                conn.execute(
                    "UPDATE model_versions SET status = 'archived' WHERE status = 'production'"
                )
            conn.execute(
                """
                INSERT OR REPLACE INTO model_versions (
                    version, parent_version, stage, seen_classes_json, class_names_json,
                    model_path, memory_path, storage_bytes, status, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    info.version,
                    info.parent_version,
                    info.stage,
                    json.dumps(info.seen_classes),
                    json.dumps({str(k): v for k, v in info.class_names.items()}),
                    info.model_path,
                    info.memory_path,
                    info.storage_bytes,
                    info.status,
                    json.dumps(info.metrics),
                    info.created_at,
                ),
            )

    def get_version(self, version: str) -> ModelVersionInfo | None:
        with self._connect() as conn:
            row = (
                conn.execute(
                    "SELECT * FROM model_versions WHERE status = 'production' LIMIT 1"
                ).fetchone()
                if version == "production"
                else conn.execute(
                    "SELECT * FROM model_versions WHERE version = ?", (version,)
                ).fetchone()
            )
        if row is None:
            return None
        return ModelVersionInfo(
            version=row["version"],
            parent_version=row["parent_version"],
            stage=row["stage"],
            seen_classes=json.loads(row["seen_classes_json"]),
            class_names={int(k): v for k, v in json.loads(row["class_names_json"]).items()},
            model_path=row["model_path"],
            memory_path=row["memory_path"],
            storage_bytes=row["storage_bytes"],
            status=row["status"],
            metrics=json.loads(row["metrics_json"]),
            created_at=row["created_at"],
        )

    def set_version_status(self, version: str, status: str) -> None:
        with self._connect() as conn:
            if status == "production":
                conn.execute(
                    "UPDATE model_versions SET status = 'archived' WHERE status = 'production'"
                )
            conn.execute(
                "UPDATE model_versions SET status = ? WHERE version = ?",
                (status, version),
            )

    def record_prediction_batch(
        self,
        batch_id: str,
        model_version: str,
        total_flows: int,
        known_flows: int,
        unknown_flows: int,
        class_distribution: dict[str, int],
        mean_latency_ms: float,
        empty_flow_rate: float = 0.0,
        truncated_rate: float = 0.0,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO prediction_stats (
                    batch_id, model_version, total_flows, known_flows, unknown_flows,
                    class_distribution_json, mean_latency_ms, empty_flow_rate, truncated_rate, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    model_version,
                    total_flows,
                    known_flows,
                    unknown_flows,
                    json.dumps(class_distribution, ensure_ascii=False),
                    mean_latency_ms,
                    empty_flow_rate,
                    truncated_rate,
                    utc_now_iso(),
                ),
            )

    def get_aggregated_health_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT total_flows, unknown_flows, class_distribution_json, empty_flow_rate, truncated_rate FROM prediction_stats"
            ).fetchall()
        if not rows:
            return {
                "total_flows": 0,
                "unknown_flows": 0,
                "class_distribution": {},
                "empty_flow_rate": 0.0,
                "truncated_rate": 0.0,
            }
        total = 0
        unknown = 0
        empty_weighted = 0.0
        trunc_weighted = 0.0
        merged_dist: dict[str, int] = {}
        for r in rows:
            n = int(r["total_flows"])
            total += n
            unknown += int(r["unknown_flows"])
            empty_weighted += float(r["empty_flow_rate"]) * n
            trunc_weighted += float(r["truncated_rate"]) * n
            for k, v in json.loads(r["class_distribution_json"]).items():
                merged_dist[k] = merged_dist.get(k, 0) + int(v)
        denom = max(1, total)
        return {
            "total_flows": total,
            "unknown_flows": unknown,
            "class_distribution": merged_dist,
            "empty_flow_rate": round(empty_weighted / denom, 4),
            "truncated_rate": round(trunc_weighted / denom, 4),
        }

    def get_recent_batches(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT batch_id, model_version, total_flows, known_flows, unknown_flows,
                       mean_latency_ms, empty_flow_rate, truncated_rate, created_at
                FROM prediction_stats ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            tot = int(r["total_flows"])
            unk = int(r["unknown_flows"])
            out.append(
                {
                    "batch_id": r["batch_id"],
                    "model_version": r["model_version"],
                    "total_flows": tot,
                    "known_flows": int(r["known_flows"]),
                    "unknown_flows": unk,
                    "unknown_ratio": round(unk / max(1, tot), 4),
                    "mean_latency_ms": float(r["mean_latency_ms"]),
                    "empty_flow_rate": float(r["empty_flow_rate"]),
                    "truncated_rate": float(r["truncated_rate"]),
                    "created_at": r["created_at"],
                }
            )
        return out

    def save_cluster_mapping(self, cluster_id: str, data_path: str, sample_count: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cluster_mappings (cluster_id, data_path, sample_count, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (cluster_id, data_path, sample_count, utc_now_iso()),
            )

    def get_cluster_data_ref(self, cluster_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data_path FROM cluster_mappings WHERE cluster_id = ?", (cluster_id,)
            ).fetchone()
        return str(row["data_path"]) if row else None

    def add_quarantine_flows(self, rows: list[dict[str, Any]]) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO quarantine_flows (
                    flow_id, batch_id, pred_class, ood_distance, embedding_ref, stats_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["flow_id"],
                        r["batch_id"],
                        r.get("pred_class"),
                        r.get("ood_distance"),
                        r.get("embedding_ref"),
                        json.dumps(r.get("stats", {})),
                        now,
                    )
                    for r in rows
                ],
            )

    def count_quarantine(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM quarantine_flows").fetchone()
        return int(row["cnt"]) if row else 0

    def save_approval(self, req: ApprovalRequest) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO approvals (
                    request_id, cluster_id, proposed_label, decision, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    req.request_id,
                    req.cluster_id,
                    req.proposed_label,
                    req.decision,
                    req.notes,
                    req.created_at,
                ),
            )

    def log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_logs (event_type, payload_json, created_at) VALUES (?, ?, ?)",
                (event_type, json.dumps(payload, ensure_ascii=False), utc_now_iso()),
            )
