from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class EventLogger:
    """SQLite-backed event logger for pipeline + API telemetry."""

    def __init__(self, db_path: Optional[str] = None):
        base_dir = Path(__file__).resolve().parents[1]
        default_path = base_dir / "logs" / "interaction_logs.db"
        resolved_path = Path(db_path) if db_path else default_path
        resolved_path.parent.mkdir(parents=True, exist_ok=True)

        self.db_path = resolved_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interaction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    stage TEXT,
                    detail TEXT,
                    payload TEXT
                )
                """
            )
            self._conn.commit()

    @staticmethod
    def _timestamp() -> str:
        return datetime.utcnow().isoformat(timespec="milliseconds") + "Z"

    @staticmethod
    def _normalize_payload(payload: Optional[Dict[str, Any]]) -> Optional[str]:
        if payload is None:
            return None
        try:
            return json.dumps(payload, ensure_ascii=False)
        except TypeError:
            try:
                serialized = json.dumps(EventLogger._stringify(payload), ensure_ascii=False)
                return serialized
            except Exception:
                return json.dumps({"value": str(payload)}, ensure_ascii=False)

    @staticmethod
    def _stringify(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: EventLogger._stringify(v) for k, v in value.items()}
        if isinstance(value, list):
            return [EventLogger._stringify(v) for v in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    def log_event(
        self,
        session_id: Optional[str],
        event_type: str,
        stage: Optional[str] = None,
        detail: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        sid = session_id or "unknown"
        payload_str = self._normalize_payload(payload)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO interaction_logs (timestamp, session_id, event_type, stage, detail, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (self._timestamp(), sid, event_type, stage, detail, payload_str),
            )
            self._conn.commit()

    def log_session_start(self, session_id: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.log_event(session_id, "session", "session_start", payload=metadata)

    def log_session_end(self, session_id: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.log_event(session_id, "session", "session_end", payload=metadata)

    def log_transcription(
        self,
        session_id: Optional[str],
        transcript: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload = {"transcript": transcript}
        if metadata:
            payload.update(metadata)
        self.log_event(session_id, "transcription", "speech_to_text", payload=payload)

    def log_pipeline_stage(
        self,
        session_id: Optional[str],
        stage: str,
        detail: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_event(session_id, "pipeline_stage", stage, detail, payload)

    def log_tool_event(
        self,
        session_id: Optional[str],
        tool_name: str,
        status: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        detail = f"{tool_name}:{status}"
        self.log_event(session_id, "tool", tool_name, detail, payload)

    def get_logs(
        self,
        limit: int = 500,
        offset: int = 0,
        session_id: Optional[str] = None,
        event_type: Optional[str] = None,
        stage: Optional[str] = None,
        ascending: bool = False,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []

        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        if stage:
            clauses.append("stage = ?")
            params.append(stage)

        where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = "ASC" if ascending else "DESC"
        query = (
            "SELECT id, timestamp, session_id, event_type, stage, detail, payload "
            f"FROM interaction_logs {where_clause} "
            f"ORDER BY id {order} LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])

        with self._lock:
            rows = list(self._conn.execute(query, params))

        return [
            {
                "id": row["id"],
                "timestamp": row["timestamp"],
                "session_id": row["session_id"],
                "event_type": row["event_type"],
                "stage": row["stage"],
                "detail": row["detail"],
                "payload": self._decode_payload(row["payload"]),
            }
            for row in rows
        ]

    def _decode_payload(self, raw: Optional[str]) -> Optional[Any]:
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw

    def export_all(self) -> List[Dict[str, Any]]:
        return self.get_logs(limit=10000, offset=0, ascending=True)

    def db_file_path(self) -> str:
        return str(self.db_path)

    def clear_logs(self) -> int:
        """Remove all rows from the log table and return number deleted."""
        with self._lock:
            cursor = self._conn.execute("DELETE FROM interaction_logs")
            self._conn.commit()
        return cursor.rowcount or 0


event_logger = EventLogger()

