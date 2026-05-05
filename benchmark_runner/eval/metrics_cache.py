"""Unified SQLite cache for expensive per-sample metrics.

Stores embeddings, difficulty scores, and dependability scores so they
are not recomputed across pipeline runs when the same (model, text) pair
is encountered again.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


def _default_cache_path(override: str | Path | None = None) -> Path:
    if override is not None:
        path = Path(override)
    else:
        path = Path(__file__).resolve().parents[2] / ".cache" / "embedding_metrics.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS embeddings (
    model TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    text TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (model, text_hash)
);

CREATE TABLE IF NOT EXISTS difficulty (
    model TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    output_hash TEXT NOT NULL,
    top_k INTEGER NOT NULL,
    upd_beta REAL NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (model, input_hash, output_hash, top_k, upd_beta)
);

CREATE TABLE IF NOT EXISTS dependability (
    judge_model TEXT NOT NULL,
    task_type TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    output_hash TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (judge_model, task_type, input_hash, output_hash)
);
"""


class MetricsCache:
    """Thread-safe SQLite cache for embeddings, difficulty, and dependability."""

    def __init__(self, cache_path: str | Path | None = None):
        self._path = _default_cache_path(cache_path)
        self._local = threading.local()
        self._init_conn = self._connect()
        self._ensure_schema(self._init_conn)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._connect()
            self._ensure_schema(conn)
            self._local.conn = conn
        return conn

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None
        if self._init_conn is not None:
            self._init_conn.close()
            self._init_conn = None

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def load_embeddings(
        self, texts: list[str], model: str,
    ) -> tuple[dict[str, Any], list[str]]:
        import numpy as np

        conn = self._get_conn()
        cached: dict[str, Any] = {}
        missing: list[str] = []
        for text in texts:
            row = conn.execute(
                "SELECT dim, vector FROM embeddings WHERE model = ? AND text_hash = ?",
                (model, hash_text(text)),
            ).fetchone()
            if row is None:
                missing.append(text)
                continue
            dim, vector_blob = row
            cached[text] = np.frombuffer(vector_blob, dtype=np.float32, count=dim)
        return cached, missing

    def store_embeddings(
        self, model: str, embeddings: dict[str, Any],
    ) -> None:
        conn = self._get_conn()
        rows = []
        for text, vector in embeddings.items():
            rows.append((
                model,
                hash_text(text),
                text,
                int(vector.shape[0]),
                vector.astype("float32").tobytes(),
            ))
        conn.executemany(
            "INSERT OR REPLACE INTO embeddings (model, text_hash, text, dim, vector) VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()

    # ------------------------------------------------------------------
    # Difficulty
    # ------------------------------------------------------------------

    def get_difficulty(
        self,
        model: str,
        input_text: str,
        output_text: str,
        top_k: int,
        upd_beta: float,
    ) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT result_json FROM difficulty "
            "WHERE model = ? AND input_hash = ? AND output_hash = ? AND top_k = ? AND upd_beta = ?",
            (model, hash_text(input_text), hash_text(output_text), top_k, upd_beta),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def store_difficulty(
        self,
        model: str,
        input_text: str,
        output_text: str,
        top_k: int,
        upd_beta: float,
        result: dict[str, Any],
    ) -> None:
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO difficulty "
            "(model, input_hash, output_hash, top_k, upd_beta, result_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (model, hash_text(input_text), hash_text(output_text), top_k, upd_beta, json.dumps(result)),
        )
        conn.commit()

    # ------------------------------------------------------------------
    # Dependability
    # ------------------------------------------------------------------

    def get_dependability(
        self,
        judge_model: str,
        task_type: str,
        input_text: str,
        output_text: str,
    ) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT result_json FROM dependability "
            "WHERE judge_model = ? AND task_type = ? AND input_hash = ? AND output_hash = ?",
            (judge_model, task_type, hash_text(input_text), hash_text(output_text)),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def store_dependability(
        self,
        judge_model: str,
        task_type: str,
        input_text: str,
        output_text: str,
        result: dict[str, Any],
    ) -> None:
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO dependability "
            "(judge_model, task_type, input_hash, output_hash, result_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (judge_model, task_type, hash_text(input_text), hash_text(output_text), json.dumps(result)),
        )
        conn.commit()

