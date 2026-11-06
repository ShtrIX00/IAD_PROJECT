"""Источник 1: NYC Open Data — 311 Service Requests (Socrata SODA API).

Слабоструктурированный источник: журнал событий со свободным текстом
в полях descriptor и resolution_description и геокоординатами.

Инкрементальность: водяной знак по created_date. Повторный запуск
запрашивает только записи, созданные позже сохранённой отметки.

Идемпотентность: вставка через upsert по unique_key, повторная загрузка
того же периода не создаёт дубликатов.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any

import duckdb
import pandas as pd

from src.ingest.http_client import ResilientClient, RetryPolicy
from src.ingest.run_log import IngestionRun, set_watermark
from src.storage.database import upsert_by_key
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

SOURCE = "nyc311"
RAW_TABLE = "nyc311_requests"

# Колонки, у которых в raw-слое должен быть строковый тип: Socrata отдаёт
# всё строками, приведение типов — задача staging-слоя.
_TEXT_COLUMNS = (
    "unique_key", "agency", "agency_name", "complaint_type", "descriptor",
    "status", "resolution_description", "borough", "incident_zip",
    "incident_address", "open_data_channel_type", "community_board",
)


def _build_where(watermark: str | None, history_start: str) -> str:
    """SoQL-условие отбора: всё, что создано позже водяного знака."""
    floor = watermark or f"{history_start}T00:00:00.000"
    return f"created_date > '{floor}'"


def fetch_page(
    client: ResilientClient,
    source_cfg: dict[str, Any],
    where: str,
    offset: int,
    limit: int,
) -> list[dict[str, Any]]:
    params = {
        "$select": ",".join(source_cfg["select_columns"]),
        "$where": where,
        "$order": "created_date ASC, unique_key ASC",
        "$limit": limit,
        "$offset": offset,
    }
    token = os.environ.get(source_cfg.get("app_token_env", ""), "")
    if token:
        params["$$app_token"] = token
    payload = client.get_json(source_cfg["base_url"], params=params)
    return payload if isinstance(payload, list) else []


def normalize(records: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    """Приведение сырого ответа API к стабильной схеме raw-слоя.

    Никакой очистки здесь нет сознательно: raw-слой хранит данные как пришли,
    чтобы любую логику обработки можно было переиграть без повторной загрузки.
    """
    frame = pd.DataFrame.from_records(records)
    for col in columns:
        if col not in frame.columns:
            frame[col] = None
    frame = frame[columns].copy()

    for col in _TEXT_COLUMNS:
        if col in frame.columns:
            frame[col] = frame[col].astype("string")
    for col in ("latitude", "longitude"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in ("created_date", "closed_date"):
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col], errors="coerce")

    frame["_ingested_at"] = datetime.now()
    return frame


def ingest(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    max_pages: int | None = None,
    until: datetime | None = None,
) -> dict[str, Any]:
    """Инкрементальная загрузка обращений.

    Возвращает сводку запуска для вызывающего кода (CLI печатает её в консоль).
    """
    cfg = config or load_config()
    source_cfg = cfg.source(SOURCE)
    page_size = int(source_cfg.get("page_size", 50000))
    page_limit = max_pages or int(source_cfg.get("max_pages_per_run", 400))
    key = source_cfg["primary_key"]
    watermark_col = source_cfg["watermark_column"]
    columns = list(source_cfg["select_columns"])

    with IngestionRun(con, SOURCE, mode="api") as run:
        where = _build_where(run.watermark_before, source_cfg["history_start"])
        if until is not None:
            where += f" AND created_date < '{until:%Y-%m-%dT%H:%M:%S}'"
        run.stats.params = {"where": where, "page_size": page_size}

        policy = RetryPolicy.from_config(source_cfg.get("retry"))
        max_seen = run.watermark_before

        with ResilientClient(policy) as client:
            for page in range(page_limit):
                offset = page * page_size
                records = fetch_page(client, source_cfg, where, offset, page_size)
                if not records:
                    break

                frame = normalize(records, columns)
                run.stats.rows_fetched += len(frame)

                inserted, duplicated = upsert_by_key(
                    con, cfg.get("storage.schemas.raw", "raw"), RAW_TABLE, frame, [key]
                )
                run.stats.rows_inserted += inserted
                run.stats.rows_duplicated += duplicated

                page_max = frame[watermark_col].max()
                if pd.notna(page_max):
                    candidate = pd.Timestamp(page_max).strftime("%Y-%m-%dT%H:%M:%S.000")
                    if max_seen is None or candidate > max_seen:
                        max_seen = candidate

                log.info(
                    "[%s] страница %d: получено %d, вставлено %d",
                    SOURCE, page + 1, len(frame), inserted,
                )

                if len(records) < page_size:
                    break
            else:
                log.warning(
                    "[%s] достигнут предел в %d страниц за запуск. "
                    "Запустите загрузку повторно, чтобы догрузить остаток.",
                    SOURCE, page_limit,
                )

            run.stats.requests_made = client.requests_made
            run.stats.retries_made = client.retries_made

        if max_seen and max_seen != run.watermark_before:
            set_watermark(con, SOURCE, watermark_col, max_seen)
            run.watermark_after = max_seen
        else:
            run.watermark_after = run.watermark_before

        return {
            "run_id": run.run_id,
            "rows_fetched": run.stats.rows_fetched,
            "rows_inserted": run.stats.rows_inserted,
            "rows_duplicated": run.stats.rows_duplicated,
            "watermark": run.watermark_after,
        }


def load_synthetic(
    con: duckdb.DuckDBPyConnection,
    frame: pd.DataFrame,
    config: Config | None = None,
) -> dict[str, Any]:
    """Загрузка синтетических обращений тем же путём, что и реальные.

    Синтетика проходит через тот же upsert и тот же журнал, поэтому
    офлайн-режим работает по той же механике, что и боевой.
    """
    cfg = config or load_config()
    key = cfg.source(SOURCE)["primary_key"]

    with IngestionRun(con, SOURCE, mode="synthetic") as run:
        run.stats.rows_fetched = len(frame)
        inserted, duplicated = upsert_by_key(
            con, cfg.get("storage.schemas.raw", "raw"), RAW_TABLE, frame, [key]
        )
        run.stats.rows_inserted = inserted
        run.stats.rows_duplicated = duplicated
        run.stats.params = {"generator": "synthetic"}

        max_seen = pd.Timestamp(frame["created_date"].max()).strftime("%Y-%m-%dT%H:%M:%S.000")
        set_watermark(con, SOURCE, "created_date", max_seen)
        run.watermark_after = max_seen

        return {
            "run_id": run.run_id,
            "rows_fetched": run.stats.rows_fetched,
            "rows_inserted": inserted,
            "rows_duplicated": duplicated,
            "watermark": max_seen,
        }
