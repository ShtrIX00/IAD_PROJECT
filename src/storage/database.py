"""Слой хранения на DuckDB.

Три слоя данных плюс служебный:
    raw     — данные как пришли из источника
    staging — очищенные и типизированные
    mart    — витрина признаков
    service — журнал загрузок, реестр моделей, результаты мониторинга

DuckDB выбран потому, что не требует отдельного сервера (воспроизводимость
развёртывания по README), читает и пишет колоночно, и на объёмах этого
проекта работает быстрее, чем pandas в памяти.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pandas as pd

from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------
# DDL служебных таблиц
# --------------------------------------------------------------------------

DDL = """
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS mart;
CREATE SCHEMA IF NOT EXISTS service;

-- Журнал загрузок: по строке на каждый запуск, включая упавшие
CREATE TABLE IF NOT EXISTS service.ingestion_log (
    run_id            VARCHAR PRIMARY KEY,
    source            VARCHAR NOT NULL,
    started_at        TIMESTAMP NOT NULL,
    finished_at       TIMESTAMP,
    status            VARCHAR NOT NULL,       -- running | success | failed | skipped
    mode              VARCHAR,                -- api | synthetic
    watermark_before  VARCHAR,
    watermark_after   VARCHAR,
    rows_fetched      BIGINT DEFAULT 0,
    rows_inserted     BIGINT DEFAULT 0,
    rows_duplicated   BIGINT DEFAULT 0,
    requests_made     INTEGER DEFAULT 0,
    retries_made      INTEGER DEFAULT 0,
    duration_seconds  DOUBLE,
    error_message     VARCHAR,
    params            VARCHAR
);

-- Водяные знаки для инкрементальной загрузки
CREATE TABLE IF NOT EXISTS service.watermarks (
    source      VARCHAR PRIMARY KEY,
    column_name VARCHAR NOT NULL,
    value       VARCHAR,
    updated_at  TIMESTAMP NOT NULL
);

-- Результаты проверок качества данных
CREATE TABLE IF NOT EXISTS service.data_quality_checks (
    checked_at   TIMESTAMP NOT NULL,
    run_id       VARCHAR,
    layer        VARCHAR NOT NULL,
    table_name   VARCHAR NOT NULL,
    check_name   VARCHAR NOT NULL,
    passed       BOOLEAN NOT NULL,
    observed     VARCHAR,
    threshold    VARCHAR,
    details      VARCHAR
);

-- Реестр версий моделей: что обучено, что в эксплуатации, что откатили
CREATE TABLE IF NOT EXISTS service.model_registry (
    model_id         VARCHAR PRIMARY KEY,
    created_at       TIMESTAMP NOT NULL,
    model_name       VARCHAR NOT NULL,
    model_class      VARCHAR NOT NULL,
    stage            VARCHAR NOT NULL,       -- candidate | production | archived | rolled_back
    train_start      DATE,
    train_end        DATE,
    n_features       INTEGER,
    feature_list     VARCHAR,
    params           VARCHAR,
    cv_mae           DOUBLE,
    cv_rmse          DOUBLE,
    cv_mape          DOUBLE,
    cv_smape         DOUBLE,
    holdout_mae      DOUBLE,
    holdout_rmse     DOUBLE,
    holdout_mape     DOUBLE,
    baseline_mae     DOUBLE,
    improvement_pct  DOUBLE,
    data_version     VARCHAR,
    artifact_path    VARCHAR,
    seed             INTEGER,
    notes            VARCHAR
);

-- Журнал экспериментов
CREATE TABLE IF NOT EXISTS service.experiments (
    experiment_id  VARCHAR PRIMARY KEY,
    created_at     TIMESTAMP NOT NULL,
    model_name     VARCHAR,
    params         VARCHAR,
    data_version   VARCHAR,
    cv_mae         DOUBLE,
    cv_rmse        DOUBLE,
    cv_mape        DOUBLE,
    seed           INTEGER,
    duration_sec   DOUBLE
);

-- Прогнозы, сохранённые для последующего сравнения с фактом
-- Горизонт входит в ключ: для одной целевой даты существует до семи
-- прогнозов, сделанных в разные дни. Без него прогноз на завтра затирал бы
-- прогноз на ту же дату, сделанный неделю назад, и сравнить качество
-- по горизонтам стало бы невозможно.
CREATE TABLE IF NOT EXISTS mart.predictions (
    predicted_for    DATE NOT NULL,
    complaint_group  VARCHAR NOT NULL,
    borough          VARCHAR NOT NULL,
    horizon          INTEGER NOT NULL,
    model_id         VARCHAR NOT NULL,
    model_name       VARCHAR NOT NULL,
    y_pred           DOUBLE,
    generated_at     TIMESTAMP NOT NULL,
    PRIMARY KEY (predicted_for, complaint_group, borough, horizon, model_id)
);

-- Результаты детектора дрейфа
CREATE TABLE IF NOT EXISTS service.drift_log (
    checked_at     TIMESTAMP NOT NULL,
    feature        VARCHAR NOT NULL,
    psi            DOUBLE,
    ks_statistic   DOUBLE,
    ks_pvalue      DOUBLE,
    severity       VARCHAR,                  -- ok | warning | alert
    reference_from DATE,
    reference_to   DATE,
    current_from   DATE,
    current_to     DATE
);

-- Качество модели на поступающих фактических данных
CREATE TABLE IF NOT EXISTS service.quality_log (
    evaluated_at     TIMESTAMP NOT NULL,
    model_id         VARCHAR,
    window_from      DATE,
    window_to        DATE,
    n_observations   INTEGER,
    live_mae         DOUBLE,
    live_rmse        DOUBLE,
    live_mape        DOUBLE,
    reference_mae    DOUBLE,
    degradation_pct  DOUBLE,
    retrain_triggered BOOLEAN,
    trigger_reason   VARCHAR
);
"""


def connect(config: Config | None = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    cfg = config or load_config()
    path: Path = cfg.database_path
    con = duckdb.connect(str(path), read_only=read_only)
    if not read_only:
        con.execute(DDL)
    return con


@contextlib.contextmanager
def session(config: Config | None = None, read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    con = connect(config, read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def init_database(config: Config | None = None) -> Path:
    cfg = config or load_config()
    with session(cfg) as con:
        con.execute(DDL)
    log.info("База инициализирована: %s", cfg.database_path)
    return cfg.database_path


# --------------------------------------------------------------------------
# Вспомогательные операции
# --------------------------------------------------------------------------

def table_exists(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> bool:
    row = con.execute(
        """
        SELECT count(*) FROM information_schema.tables
        WHERE table_schema = ? AND table_name = ?
        """,
        [schema, table],
    ).fetchone()
    return bool(row and row[0])


def row_count(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> int:
    if not table_exists(con, schema, table):
        return 0
    row = con.execute(f'SELECT count(*) FROM "{schema}"."{table}"').fetchone()
    return int(row[0]) if row else 0


def replace_table(
    con: duckdb.DuckDBPyConnection,
    schema: str,
    table: str,
    frame: pd.DataFrame,
) -> int:
    """Полная перезапись таблицы. Идемпотентна по построению."""
    con.register("_tmp_frame", frame)
    con.execute(f'CREATE OR REPLACE TABLE "{schema}"."{table}" AS SELECT * FROM _tmp_frame')
    con.unregister("_tmp_frame")
    return len(frame)


def upsert_by_key(
    con: duckdb.DuckDBPyConnection,
    schema: str,
    table: str,
    frame: pd.DataFrame,
    key_columns: list[str],
) -> tuple[int, int]:
    """Идемпотентная вставка: записи с уже существующим ключом не дублируются.

    Возвращает (вставлено, отброшено_как_дубликаты).

    Это и обеспечивает идемпотентность: повторный запуск загрузки
    за тот же период не меняет содержимое таблицы.
    """
    if frame.empty:
        return 0, 0

    # Дедупликация внутри самой пачки
    before = len(frame)
    frame = frame.drop_duplicates(subset=key_columns, keep="last")
    intra_batch_dups = before - len(frame)

    con.register("_tmp_upsert", frame)

    if not table_exists(con, schema, table):
        con.execute(f'CREATE TABLE "{schema}"."{table}" AS SELECT * FROM _tmp_upsert')
        inserted = len(frame)
        con.unregister("_tmp_upsert")
        return inserted, intra_batch_dups

    join_cond = " AND ".join(f't."{c}" = s."{c}"' for c in key_columns)
    existing = con.execute(
        f"""
        SELECT count(*) FROM _tmp_upsert s
        WHERE EXISTS (SELECT 1 FROM "{schema}"."{table}" t WHERE {join_cond})
        """
    ).fetchone()[0]

    con.execute(
        f"""
        INSERT INTO "{schema}"."{table}"
        SELECT s.* FROM _tmp_upsert s
        WHERE NOT EXISTS (SELECT 1 FROM "{schema}"."{table}" t WHERE {join_cond})
        """
    )
    con.unregister("_tmp_upsert")

    inserted = len(frame) - int(existing)
    return inserted, intra_batch_dups + int(existing)


def read_sql(con: duckdb.DuckDBPyConnection, query: str, params: list | None = None) -> pd.DataFrame:
    return con.execute(query, params or []).fetch_df()
