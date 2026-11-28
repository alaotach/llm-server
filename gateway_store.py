"""SQLite persistence for managed API keys and request/token telemetry."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class GatewayStore:
    """Thread-safe SQLite store for API keys and LLM gateway usage telemetry."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    created_at REAL NOT NULL,
                    last_used_at REAL,
                    requests_count INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    revoked INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    model TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    key_name TEXT NOT NULL DEFAULT 'master',
                    stream INTEGER NOT NULL DEFAULT 0,
                    country TEXT NOT NULL DEFAULT '',
                    client_ip TEXT NOT NULL DEFAULT '',
                    prompt_text TEXT NOT NULL DEFAULT '',
                    response_text TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_logs_created_at ON request_logs(created_at DESC);
                """
            )
            # Safe migration for existing databases
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(request_logs)").fetchall()
            }
            for col, ddl in [
                ("country", "TEXT NOT NULL DEFAULT ''"),
                ("client_ip", "TEXT NOT NULL DEFAULT ''"),
                ("prompt_text", "TEXT NOT NULL DEFAULT ''"),
                ("response_text", "TEXT NOT NULL DEFAULT ''"),
            ]:
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE request_logs ADD COLUMN {col} {ddl}")

    @staticmethod
    def _hash_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def create_key(self, name: str) -> tuple[dict[str, Any], str]:
        """Create a new managed API key and return (metadata, plaintext_key)."""
        clean_name = (name or "Default Key").strip()[:80]
        key_id = secrets.token_hex(6)
        raw_key = f"sk-llm-{secrets.token_urlsafe(24)}"
        prefix = f"{raw_key[:12]}...{raw_key[-4:]}"
        now = time.time()

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_keys (id, name, key_prefix, key_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key_id, clean_name, prefix, self._hash_key(raw_key), now),
            )
        return (
            {
                "id": key_id,
                "name": clean_name,
                "key_prefix": prefix,
                "created_at": now,
                "last_used_at": None,
                "requests_count": 0,
                "total_tokens": 0,
                "revoked": False,
            },
            raw_key,
        )

    def list_keys(self) -> list[dict[str, Any]]:
        """List all managed API keys (without hashes)."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, name, key_prefix, created_at, last_used_at,
                       requests_count, total_tokens, revoked
                FROM api_keys
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [
            {
                "id": r["id"],
                "name": r["name"],
                "key_prefix": r["key_prefix"],
                "created_at": r["created_at"],
                "last_used_at": r["last_used_at"],
                "requests_count": r["requests_count"],
                "total_tokens": r["total_tokens"],
                "revoked": bool(r["revoked"]),
            }
            for r in rows
        ]

    def revoke_key(self, key_id: str) -> bool:
        """Mark a managed API key as revoked."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE api_keys SET revoked = 1 WHERE id = ?", (key_id,)
            )
            return cur.rowcount > 0

    def verify_key(self, raw_key: str) -> dict[str, Any] | None:
        """Verify a managed API key; returns key metadata if active."""
        if not raw_key:
            return None
        key_hash = self._hash_key(raw_key)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, name, key_prefix, revoked
                FROM api_keys
                WHERE key_hash = ?
                """,
                (key_hash,),
            ).fetchone()
        if not row or row["revoked"]:
            return None
        return {"id": row["id"], "name": row["name"], "key_prefix": row["key_prefix"]}

    def record_request(
        self,
        *,
        model: str,
        backend: str,
        status_code: int,
        latency_ms: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        key_id: str | None = None,
        key_name: str = "master",
        stream: bool = False,
        country: str = "",
        client_ip: str = "",
        prompt_text: str = "",
        response_text: str = "",
    ) -> None:
        """Record a completed request and update per-key usage counters."""
        now = time.time()
        if total_tokens == 0 and (prompt_tokens or completion_tokens):
            total_tokens = prompt_tokens + completion_tokens

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO request_logs (
                    created_at, model, backend, status_code, latency_ms,
                    prompt_tokens, completion_tokens, total_tokens, key_name,
                    stream, country, client_ip, prompt_text, response_text
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    model,
                    backend,
                    status_code,
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    key_name,
                    1 if stream else 0,
                    country[:64],
                    client_ip[:64],
                    prompt_text[:4000],
                    response_text[:4000],
                ),
            )
            if key_id:
                conn.execute(
                    """
                    UPDATE api_keys
                    SET last_used_at = ?,
                        requests_count = requests_count + 1,
                        total_tokens = total_tokens + ?
                    WHERE id = ?
                    """,
                    (now, total_tokens, key_id),
                )

    def get_stats(self, key_name: str | None = None) -> dict[str, Any]:
        """Return aggregate request and token counters, optionally scoped to a key."""
        where = "WHERE key_name = ?" if key_name is not None else ""
        params = (key_name,) if key_name is not None else ()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS requests,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(AVG(latency_ms), 0) AS avg_latency_ms
                FROM request_logs
                {where}
                """,
                params,
            ).fetchone()
        return {
            "requests": int(row["requests"]),
            "total_tokens": int(row["total_tokens"]),
            "prompt_tokens": int(row["prompt_tokens"]),
            "completion_tokens": int(row["completion_tokens"]),
            "avg_latency_ms": round(float(row["avg_latency_ms"])),
        }

    def get_activity(
        self, limit: int = 50, key_name: str | None = None
    ) -> list[dict[str, Any]]:
        """Return recent request logs, optionally scoped to a key."""
        where = "WHERE key_name = ?" if key_name is not None else ""
        params: tuple[Any, ...] = (
            (key_name, limit) if key_name is not None else (limit,)
        )
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, created_at, model, backend, status_code, latency_ms,
                       prompt_tokens, completion_tokens, total_tokens, key_name,
                       stream, country, client_ip, prompt_text, response_text
                FROM request_logs
                {where}
                ORDER BY id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "model": r["model"],
                "backend": r["backend"],
                "status_code": r["status_code"],
                "latency_ms": r["latency_ms"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "total_tokens": r["total_tokens"],
                "key_name": r["key_name"],
                "stream": bool(r["stream"]),
                "country": r["country"],
                "client_ip": r["client_ip"],
                "prompt_text": r["prompt_text"],
                "response_text": r["response_text"],
            }
            for r in rows
        ]
