"""Источник 2: Open-Meteo — архив наблюдений и прогноз погоды.

Второй разнородный источник: обычный REST с плотными числовыми рядами,
в отличие от SoQL-запросов и полуструктурированных записей 311.

Принципиальный момент для предотвращения утечки:
    * архив (archive-api) используется ТОЛЬКО для обучения на прошлом;
    * прогноз (forecast) используется для построения признаков на будущие
      даты, потому что на момент прогноза фактической погоды ещё нет.
Разделение зафиксировано в колонке observation_kind: 'actual' или 'forecast'.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import duckdb
import pandas as pd

from src.ingest.http_client import ResilientClient, RetryPolicy
from src.ingest.run_log import IngestionRun, set_watermark
from src.storage.database import upsert_by_key
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

SOURCE = "weather"
RAW_TABLE = "weather_daily"

# Архив Open-Meteo отстаёт от сегодняшнего дня примерно на 5 суток
ARCHIVE_LAG_DAYS = 5


def _parse_daily(payload: dict[str, Any], borough: str, kind: str) -> pd.DataFrame:
    daily = payload.get("daily") or {}
    if not daily.get("time"):
        return pd.DataFrame()

    frame = pd.DataFrame(daily)
    frame = frame.rename(columns={"time": "date"})
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    frame["borough"] = borough
    frame["observation_kind"] = kind
    frame["_ingested_at"] = datetime.now()

    rename_map = {
        "temperature_2m_max": "temp_max",
        "temperature_2m_min": "temp_min",
        "temperature_2m_mean": "temp_mean",
        "apparent_temperature_min": "feels_like_min",
        "precipitation_sum": "precipitation_sum",
        "rain_sum": "rain_sum",
        "snowfall_sum": "snowfall_sum",
        "windspeed_10m_max": "wind_max",
        "windgusts_10m_max": "wind_gust_max",
    }
    return frame.rename(columns=rename_map)


def fetch_archive(
    client: ResilientClient,
    source_cfg: dict[str, Any],
    borough: str,
    coords: dict[str, float],
    start: date,
    end: date,
    timezone: str,
) -> pd.DataFrame:
    params = {
        "latitude": coords["latitude"],
        "longitude": coords["longitude"],
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": ",".join(source_cfg["daily_variables"]),
        "timezone": timezone,
    }
    payload = client.get_json(source_cfg["archive_url"], params=params)
    return _parse_daily(payload, borough, "actual")


def fetch_forecast(
    client: ResilientClient,
    source_cfg: dict[str, Any],
    borough: str,
    coords: dict[str, float],
    timezone: str,
) -> pd.DataFrame:
    params = {
        "latitude": coords["latitude"],
        "longitude": coords["longitude"],
        "daily": ",".join(source_cfg["daily_variables"]),
        "forecast_days": int(source_cfg.get("forecast_days", 16)),
        "past_days": 0,
        "timezone": timezone,
    }
    payload = client.get_json(source_cfg["forecast_url"], params=params)
    return _parse_daily(payload, borough, "forecast")


def ingest(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    with_forecast: bool = True,
) -> dict[str, Any]:
    cfg = config or load_config()
    source_cfg = cfg.source(SOURCE)
    timezone = cfg.get("project.timezone", "America/New_York")
    history_start = date.fromisoformat(cfg.source("nyc311")["history_start"])
    key = ["date", "borough", "observation_kind"]

    with IngestionRun(con, SOURCE, mode="api") as run:
        # Инкрементальность: архив догружаем с даты последнего факта
        if run.watermark_before:
            start = date.fromisoformat(run.watermark_before) + timedelta(days=1)
        else:
            start = history_start
        end = date.today() - timedelta(days=ARCHIVE_LAG_DAYS)

        run.stats.params = {"archive_from": str(start), "archive_to": str(end)}
        policy = RetryPolicy.from_config(source_cfg.get("retry"))
        max_actual_date = run.watermark_before

        with ResilientClient(policy) as client:
            for borough, coords in source_cfg["locations"].items():
                # --- архив фактических наблюдений -------------------------
                if start <= end:
                    frame = fetch_archive(
                        client, source_cfg, borough, coords, start, end, timezone
                    )
                    if not frame.empty:
                        run.stats.rows_fetched += len(frame)
                        inserted, dups = upsert_by_key(
                            con, cfg.get("storage.schemas.raw", "raw"), RAW_TABLE, frame, key
                        )
                        run.stats.rows_inserted += inserted
                        run.stats.rows_duplicated += dups
                        borough_max = max(frame["date"]).isoformat()
                        if max_actual_date is None or borough_max > max_actual_date:
                            max_actual_date = borough_max
                else:
                    log.info("[%s] архив уже актуален для %s", SOURCE, borough)

                # --- прогноз на будущее -----------------------------------
                if with_forecast:
                    fframe = fetch_forecast(client, source_cfg, borough, coords, timezone)
                    if not fframe.empty:
                        run.stats.rows_fetched += len(fframe)
                        # Прогноз перезаписываем: вчерашний прогноз на завтра
                        # неинтересен, нужен самый свежий. Операция остаётся
                        # идемпотентной — результат не зависит от числа запусков.
                        _drop_stale_forecast(con, cfg, borough, fframe["date"].unique())
                        inserted, dups = upsert_by_key(
                            con, cfg.get("storage.schemas.raw", "raw"), RAW_TABLE, fframe, key
                        )
                        run.stats.rows_inserted += inserted
                        run.stats.rows_duplicated += dups

            run.stats.requests_made = client.requests_made
            run.stats.retries_made = client.retries_made

        if max_actual_date:
            set_watermark(con, SOURCE, "date", max_actual_date)
            run.watermark_after = max_actual_date

        return {
            "run_id": run.run_id,
            "rows_fetched": run.stats.rows_fetched,
            "rows_inserted": run.stats.rows_inserted,
            "watermark": run.watermark_after,
        }


def _drop_stale_forecast(
    con: duckdb.DuckDBPyConnection,
    cfg: Config,
    borough: str,
    dates,
) -> None:
    """Удалить устаревший прогноз на те же даты перед вставкой свежего."""
    from src.storage.database import table_exists

    schema = cfg.get("storage.schemas.raw", "raw")
    if not table_exists(con, schema, RAW_TABLE):
        return
    values = [str(d) for d in dates]
    if not values:
        return
    placeholders = ",".join("?" * len(values))
    con.execute(
        f"""
        DELETE FROM "{schema}"."{RAW_TABLE}"
        WHERE observation_kind = 'forecast'
          AND borough = ?
          AND CAST(date AS VARCHAR) IN ({placeholders})
        """,
        [borough, *values],
    )


def load_synthetic(
    con: duckdb.DuckDBPyConnection,
    frame: pd.DataFrame,
    config: Config | None = None,
) -> dict[str, Any]:
    cfg = config or load_config()
    key = ["date", "borough", "observation_kind"]

    with IngestionRun(con, SOURCE, mode="synthetic") as run:
        run.stats.rows_fetched = len(frame)
        inserted, dups = upsert_by_key(
            con, cfg.get("storage.schemas.raw", "raw"), RAW_TABLE, frame, key
        )
        run.stats.rows_inserted = inserted
        run.stats.rows_duplicated = dups

        actual = frame.loc[frame["observation_kind"] == "actual", "date"]
        if not actual.empty:
            wm = max(actual).isoformat()
            set_watermark(con, SOURCE, "date", wm)
            run.watermark_after = wm

        return {
            "run_id": run.run_id,
            "rows_fetched": len(frame),
            "rows_inserted": inserted,
            "watermark": run.watermark_after,
        }
