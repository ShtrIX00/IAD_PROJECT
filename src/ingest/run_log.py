"""Журнал загрузок и управление водяными знаками.

Решает две задачи:
  * журнал загрузок — сведения о каждом запуске, включая упавшие;
  * инкрементальная загрузка — повторный запуск догружает только новое.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import duckdb
import pandas as pd

from src.utils.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class RunStats:
    """Счётчики одного запуска загрузки."""

    rows_fetched: int = 0
    rows_inserted: int = 0
    rows_duplicated: int = 0
    requests_made: int = 0
    retries_made: int = 0
    params: dict[str, Any] = field(default_factory=dict)


class IngestionRun:
    """Контекстный менеджер одного запуска загрузки.

    Записывает в service.ingestion_log строку со статусом running при входе
    и обновляет её при выходе — успешном или аварийном. Благодаря этому
    в журнале остаётся след даже у упавших запусков.
    """

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        source: str,
        mode: str = "api",
    ) -> None:
        self.con = con
        self.source = source
        self.mode = mode
        self.run_id = f"{source}-{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.stats = RunStats()
        self.watermark_before: str | None = None
        self.watermark_after: str | None = None
        self._t0 = 0.0

    def __enter__(self) -> IngestionRun:
        self._t0 = time.perf_counter()
        self.watermark_before = get_watermark(self.con, self.source)
        self.con.execute(
            """
            INSERT INTO service.ingestion_log
                (run_id, source, started_at, status, mode, watermark_before)
            VALUES (?, ?, ?, 'running', ?, ?)
            """,
            [self.run_id, self.source, datetime.now(), self.mode, self.watermark_before],
        )
        log.info("[%s] запуск загрузки, водяной знак до: %s", self.source, self.watermark_before)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        duration = time.perf_counter() - self._t0
        status = "success" if exc_type is None else "failed"
        error = None if exc is None else f"{exc_type.__name__}: {exc}"[:1000]

        self.con.execute(
            """
            UPDATE service.ingestion_log SET
                finished_at = ?, status = ?, watermark_after = ?,
                rows_fetched = ?, rows_inserted = ?, rows_duplicated = ?,
                requests_made = ?, retries_made = ?, duration_seconds = ?,
                error_message = ?, params = ?
            WHERE run_id = ?
            """,
            [
                datetime.now(), status, self.watermark_after,
                self.stats.rows_fetched, self.stats.rows_inserted, self.stats.rows_duplicated,
                self.stats.requests_made, self.stats.retries_made, round(duration, 3),
                error, json.dumps(self.stats.params, ensure_ascii=False, default=str),
                self.run_id,
            ],
        )

        if exc_type is None:
            log.info(
                "[%s] загрузка завершена за %.1f c: получено %d, вставлено %d, дубликатов %d",
                self.source, duration, self.stats.rows_fetched,
                self.stats.rows_inserted, self.stats.rows_duplicated,
            )
        else:
            log.error("[%s] загрузка упала через %.1f c: %s", self.source, duration, error)

        return False  # исключение не подавляем


# --------------------------------------------------------------------------
# Водяные знаки
# --------------------------------------------------------------------------

def get_watermark(con: duckdb.DuckDBPyConnection, source: str) -> str | None:
    row = con.execute(
        "SELECT value FROM service.watermarks WHERE source = ?", [source]
    ).fetchone()
    return row[0] if row else None


def set_watermark(
    con: duckdb.DuckDBPyConnection,
    source: str,
    column_name: str,
    value: str,
) -> None:
    con.execute(
        """
        INSERT INTO service.watermarks (source, column_name, value, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT (source) DO UPDATE SET
            column_name = excluded.column_name,
            value       = excluded.value,
            updated_at  = excluded.updated_at
        """,
        [source, column_name, value, datetime.now()],
    )


def read_log(con: duckdb.DuckDBPyConnection, limit: int = 50) -> pd.DataFrame:
    return con.execute(
        """
        SELECT run_id, source, started_at, finished_at, status, mode,
               rows_fetched, rows_inserted, rows_duplicated,
               requests_made, retries_made, duration_seconds, error_message
        FROM service.ingestion_log
        ORDER BY started_at DESC
        LIMIT ?
        """,
        [limit],
    ).fetch_df()
