"""Сборка витрины признаков и её сохранение в mart-слой."""

from __future__ import annotations

import pickle
from datetime import date, timedelta
from typing import Any

import duckdb
import pandas as pd

from src.features.build import (
    FeatureArtifacts,
    build_feature_matrix,
    drop_warmup_rows,
)
from src.features.leakage import run_all_checks
from src.storage.database import read_sql, replace_table
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

MART_TABLE = "feature_matrix"
ARTIFACTS_FILE = "feature_artifacts.pkl"


def load_staging(
    con: duckdb.DuckDBPyConnection, config: Config | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = config or load_config()
    stg = cfg.get("storage.schemas.staging", "staging")

    panel = read_sql(con, f'SELECT * FROM "{stg}"."daily_counts"')
    weather = read_sql(con, f'SELECT * FROM "{stg}"."weather_clean"')
    requests = read_sql(
        con,
        f'SELECT unique_key, event_date, complaint_group, borough, descriptor '
        f'FROM "{stg}"."requests_clean"',
    )
    return panel, weather, requests


def save_artifacts(artifacts: FeatureArtifacts, config: Config | None = None) -> None:
    cfg = config or load_config()
    path = cfg.artifacts_dir / ARTIFACTS_FILE
    with path.open("wb") as fh:
        pickle.dump(artifacts, fh)
    log.info("Преобразователи признаков сохранены: %s", path)


def load_artifacts(config: Config | None = None) -> FeatureArtifacts | None:
    cfg = config or load_config()
    path = cfg.artifacts_dir / ARTIFACTS_FILE
    if not path.exists():
        return None
    with path.open("rb") as fh:
        return pickle.load(fh)


def build_mart(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    run_leakage_checks: bool = True,
) -> dict[str, Any]:
    """Полная пересборка витрины признаков.

    Витрина пересобирается целиком, а не инкрементально: оконные признаки
    зависят от соседних дней, и частичное обновление оставило бы на стыке
    некорректные значения. На объёмах проекта пересборка занимает секунды.
    """
    cfg = config or load_config()
    panel, weather, requests = load_staging(con, cfg)

    horizon = int(cfg.get("target.horizon_days", 7))
    horizons = list(range(1, horizon + 1))

    matrix, artifacts = build_feature_matrix(
        panel, weather, cfg,
        horizons=horizons, requests=requests, fit_artifacts=True,
    )
    matrix = drop_warmup_rows(matrix, cfg)

    report = None
    if run_leakage_checks:
        report = run_all_checks(
            con, panel, weather, requests, matrix, artifacts.feature_names, cfg
        )
        if not report.passed:
            log.error(
                "Проверка на утечку НЕ пройдена. Витрина сохранена, но обучать "
                "модель на ней нельзя до устранения причины."
            )

    mart = cfg.get("storage.schemas.mart", "mart")
    replace_table(con, mart, MART_TABLE, matrix)
    save_artifacts(artifacts, cfg)

    train_rows = int(matrix["y"].notna().sum())
    return {
        "rows": len(matrix),
        "train_rows": train_rows,
        "features": len(artifacts.feature_names),
        "horizons": horizons,
        "date_min": str(matrix["date"].min().date()) if not matrix.empty else None,
        "date_max": str(matrix["date"].max().date()) if not matrix.empty else None,
        "leakage_passed": None if report is None else report.passed,
        "leakage_summary": None if report is None else report.summary(),
    }


def build_inference_matrix(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    origin: date | None = None,
) -> pd.DataFrame:
    """Матрица признаков для будущих дат — ровно тем же кодом, что и обучающая.

    origin — момент прогноза. По умолчанию последний день, за который есть
    фактические данные об обращениях.
    """
    cfg = config or load_config()
    panel, weather, requests = load_staging(con, cfg)

    panel["date"] = pd.to_datetime(panel["date"])
    if origin is None:
        origin_ts = panel["date"].max()
    else:
        origin_ts = pd.Timestamp(origin)

    horizon = int(cfg.get("target.horizon_days", 7))
    target_dates = [origin_ts + pd.Timedelta(days=h) for h in range(1, horizon + 1)]

    artifacts = load_artifacts(cfg)
    if artifacts is None:
        raise RuntimeError(
            "Не найдены сохранённые преобразователи признаков. "
            "Сначала выполните сборку витрины: make features"
        )

    matrix, _ = build_feature_matrix(
        panel, weather, cfg,
        horizons=list(range(1, horizon + 1)),
        requests=requests,
        artifacts=artifacts, fit_artifacts=False,
        target_dates=target_dates,
    )

    # Оставляем только строки, где горизонт согласован с моментом прогноза:
    # для даты origin+3 нужна строка с horizon=3, остальные дубликаты
    matrix = matrix[matrix["origin_date"] == origin_ts].copy()
    log.info(
        "Матрица для прогноза: %d строк, момент прогноза %s, даты %s..%s",
        len(matrix), origin_ts.date(),
        matrix["date"].min().date() if not matrix.empty else "-",
        matrix["date"].max().date() if not matrix.empty else "-",
    )
    return matrix
