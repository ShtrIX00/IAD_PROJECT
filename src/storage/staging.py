"""Слой staging: очистка, типизация, контроль качества.

Задачи слоя:
  * приведение данных к единому виду;
  * обработка пропусков и аномальных наблюдений;
  * контроль качества поступающих и обработанных данных.

Все проверки качества пишутся в service.data_quality_checks, поэтому
их результат виден на дашборде.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import duckdb
import pandas as pd

from src.storage.database import read_sql, replace_table, table_exists
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

REQUESTS_TABLE = "requests_clean"
WEATHER_TABLE = "weather_clean"
DAILY_TABLE = "daily_counts"

# Границы Нью-Йорка: координаты вне них считаются аномалией
NYC_BBOX = {"lat_min": 40.45, "lat_max": 40.95, "lon_min": -74.30, "lon_max": -73.68}


# --------------------------------------------------------------------------
# Контроль качества
# --------------------------------------------------------------------------

def record_check(
    con: duckdb.DuckDBPyConnection,
    layer: str,
    table: str,
    check_name: str,
    passed: bool,
    observed: Any,
    threshold: Any = None,
    details: str | None = None,
    run_id: str | None = None,
) -> None:
    con.execute(
        """
        INSERT INTO service.data_quality_checks
            (checked_at, run_id, layer, table_name, check_name, passed,
             observed, threshold, details)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [datetime.now(), run_id, layer, table, check_name, bool(passed),
         str(observed), None if threshold is None else str(threshold), details],
    )
    marker = "OK " if passed else "FAIL"
    log.info("[качество][%s] %-32s %s (наблюдалось: %s)", marker, check_name, table, observed)


# --------------------------------------------------------------------------
# Обращения
# --------------------------------------------------------------------------

def _map_complaint_group(series: pd.Series, config: Config) -> pd.Series:
    """Свёртка 200+ сырых категорий в несколько укрупнённых групп.

    Сопоставление задано в config.yaml и выполняется по префиксу, потому что
    в реальных данных встречаются варианты вроде 'Noise - Residential'
    и 'NOISE - RESIDENTIAL' с разным регистром и пробелами.
    """
    normalized = series.fillna("").astype(str).str.strip().str.upper()
    result = pd.Series("other", index=series.index, dtype="object")

    for group, meta in config.complaint_groups.items():
        patterns = [p.strip().upper() for p in meta.get("match", [])]
        if not patterns:
            continue
        mask = pd.Series(False, index=series.index)
        for pattern in patterns:
            mask |= normalized.str.startswith(pattern)
        result = result.mask(mask & (result == "other"), group)

    return result


def build_requests_clean(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    run_id: str | None = None,
) -> int:
    cfg = config or load_config()
    raw_schema = cfg.get("storage.schemas.raw", "raw")
    stg_schema = cfg.get("storage.schemas.staging", "staging")

    if not table_exists(con, raw_schema, "nyc311_requests"):
        raise RuntimeError("Нет таблицы raw.nyc311_requests — сначала запустите загрузку данных")

    frame = read_sql(con, f'SELECT * FROM "{raw_schema}"."nyc311_requests"')
    initial = len(frame)
    log.info("staging: прочитано %d сырых обращений", initial)

    # --- типизация --------------------------------------------------------
    frame["created_date"] = pd.to_datetime(frame["created_date"], errors="coerce")
    frame["closed_date"] = pd.to_datetime(frame["closed_date"], errors="coerce")
    frame["borough"] = frame["borough"].astype(str).str.strip().str.upper()
    frame["complaint_type"] = frame["complaint_type"].astype(str).str.strip()
    frame["descriptor"] = frame["descriptor"].fillna("").astype(str).str.strip()

    # --- обработка пропусков и аномалий -----------------------------------
    missing_created = int(frame["created_date"].isna().sum())
    frame = frame[frame["created_date"].notna()].copy()
    record_check(con, "staging", REQUESTS_TABLE, "created_date_not_null",
                 missing_created == 0, missing_created, 0,
                 "Записи без даты создания отбрасываются: прогноз по ним построить нельзя",
                 run_id)

    # Записи из будущего — признак сбоя источника
    future = int((frame["created_date"] > pd.Timestamp.now() + pd.Timedelta(days=1)).sum())
    frame = frame[frame["created_date"] <= pd.Timestamp.now() + pd.Timedelta(days=1)].copy()
    record_check(con, "staging", REQUESTS_TABLE, "no_future_dates", future == 0, future, 0,
                 "Обращения с датой создания в будущем", run_id)

    # Закрытие раньше создания — нарушение жизненного цикла
    bad_cycle = int((frame["closed_date"].notna() &
                     (frame["closed_date"] < frame["created_date"])).sum())
    frame.loc[frame["closed_date"] < frame["created_date"], "closed_date"] = pd.NaT
    record_check(con, "staging", REQUESTS_TABLE, "closed_after_created",
                 bad_cycle == 0, bad_cycle, 0,
                 "Дата закрытия раньше даты создания, значение обнуляется", run_id)

    # Районы вне справочника (в реальных данных встречается 'Unspecified')
    known = set(cfg.boroughs)
    unknown_borough = int((~frame["borough"].isin(known)).sum())
    frame = frame[frame["borough"].isin(known)].copy()
    record_check(con, "staging", REQUESTS_TABLE, "known_borough",
                 unknown_borough / max(initial, 1) < 0.10,
                 f"{unknown_borough} ({unknown_borough / max(initial, 1):.1%})", "< 10%",
                 "Обращения с районом Unspecified исключаются из прогноза", run_id)

    # Координаты вне границ города
    coords = frame[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
    out_of_bbox = (
        coords["latitude"].notna()
        & ~coords["latitude"].between(NYC_BBOX["lat_min"], NYC_BBOX["lat_max"])
    ) | (
        coords["longitude"].notna()
        & ~coords["longitude"].between(NYC_BBOX["lon_min"], NYC_BBOX["lon_max"])
    )
    n_out = int(out_of_bbox.sum())
    frame.loc[out_of_bbox, ["latitude", "longitude"]] = pd.NA
    record_check(con, "staging", REQUESTS_TABLE, "coordinates_in_bbox",
                 n_out / max(len(frame), 1) < 0.05, n_out, "< 5%",
                 "Координаты вне границ Нью-Йорка обнуляются", run_id)

    # Дубликаты по ключу
    dups = int(frame.duplicated(subset=["unique_key"]).sum())
    frame = frame.drop_duplicates(subset=["unique_key"], keep="last")
    record_check(con, "staging", REQUESTS_TABLE, "unique_key_is_unique",
                 dups == 0, dups, 0, "Дубликаты по unique_key", run_id)

    # --- производные поля --------------------------------------------------
    frame["complaint_group"] = _map_complaint_group(frame["complaint_type"], cfg)
    frame["event_date"] = frame["created_date"].dt.date
    frame["created_hour"] = frame["created_date"].dt.hour
    # Время обработки — аналитическое поле, а не признак: оно известно только
    # после закрытия заявки, поэтому в витрину признаков не попадает.
    frame["resolution_hours"] = (
        (frame["closed_date"] - frame["created_date"]).dt.total_seconds() / 3600.0
    )

    other_share = float((frame["complaint_group"] == "other").mean())
    record_check(con, "staging", REQUESTS_TABLE, "complaint_group_coverage",
                 other_share < 0.80, f"{other_share:.1%} в группе other", "< 80%",
                 "Доля обращений вне целевых групп", run_id)

    frame = frame[frame["complaint_group"] != "other"].copy()

    columns = [
        "unique_key", "created_date", "event_date", "created_hour", "closed_date",
        "agency", "agency_name", "complaint_type", "complaint_group", "descriptor",
        "status", "resolution_description", "resolution_hours",
        "borough", "incident_zip", "latitude", "longitude",
        "open_data_channel_type", "community_board",
    ]
    frame = frame[[c for c in columns if c in frame.columns]]

    replace_table(con, stg_schema, REQUESTS_TABLE, frame)
    log.info("staging.%s: записано %d строк (из %d сырых)", REQUESTS_TABLE, len(frame), initial)
    return len(frame)


# --------------------------------------------------------------------------
# Погода
# --------------------------------------------------------------------------

def build_weather_clean(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    run_id: str | None = None,
) -> int:
    cfg = config or load_config()
    raw_schema = cfg.get("storage.schemas.raw", "raw")
    stg_schema = cfg.get("storage.schemas.staging", "staging")

    if not table_exists(con, raw_schema, "weather_daily"):
        raise RuntimeError("Нет таблицы raw.weather_daily — сначала запустите загрузку погоды")

    frame = read_sql(con, f'SELECT * FROM "{raw_schema}"."weather_daily"')
    frame["date"] = pd.to_datetime(frame["date"]).dt.date

    numeric_cols = [
        "temp_max", "temp_min", "temp_mean", "feels_like_min",
        "precipitation_sum", "rain_sum", "snowfall_sum", "wind_max", "wind_gust_max",
    ]
    for col in numeric_cols:
        if col not in frame.columns:
            frame[col] = pd.NA
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    # Факт имеет приоритет над прогнозом на ту же дату
    frame["_priority"] = (frame["observation_kind"] == "actual").astype(int)
    frame = (
        frame.sort_values(["borough", "date", "_priority"])
        .drop_duplicates(subset=["borough", "date"], keep="last")
        .drop(columns=["_priority"])
    )

    # Пропуски в погоде заполняем интерполяцией внутри района: редкие дыры
    # в метеоряде не повод выбрасывать весь день.
    before_na = int(frame[numeric_cols].isna().sum().sum())
    frame = frame.sort_values(["borough", "date"])
    frame[numeric_cols] = (
        frame.groupby("borough")[numeric_cols]
        .transform(lambda s: s.interpolate(limit_direction="both"))
    )
    after_na = int(frame[numeric_cols].isna().sum().sum())
    record_check(con, "staging", WEATHER_TABLE, "weather_gaps_filled",
                 after_na == 0, f"{before_na} -> {after_na}", 0,
                 "Пропуски заполнены линейной интерполяцией внутри района", run_id)

    # Физические границы
    impossible = int((~frame["temp_mean"].between(-40, 50)).sum())
    frame = frame[frame["temp_mean"].between(-40, 50) | frame["temp_mean"].isna()]
    record_check(con, "staging", WEATHER_TABLE, "temperature_in_physical_range",
                 impossible == 0, impossible, 0, "Температура вне диапазона -40..+50", run_id)

    negative_precip = int((frame["precipitation_sum"] < 0).sum())
    frame.loc[frame["precipitation_sum"] < 0, "precipitation_sum"] = 0
    record_check(con, "staging", WEATHER_TABLE, "precipitation_non_negative",
                 negative_precip == 0, negative_precip, 0, "Отрицательные осадки", run_id)

    keep = ["date", "borough", "observation_kind", *numeric_cols]
    frame = frame[keep]
    replace_table(con, stg_schema, WEATHER_TABLE, frame)
    log.info("staging.%s: записано %d строк", WEATHER_TABLE, len(frame))
    return len(frame)


# --------------------------------------------------------------------------
# Суточная панель: целевая переменная
# --------------------------------------------------------------------------

def build_daily_counts(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    run_id: str | None = None,
) -> int:
    """Агрегация обращений до «сутки × группа × район».

    Главная тонкость: панель должна быть ПОЛНОЙ. Если в какой-то день по
    какой-то паре не было ни одного обращения, нужна строка с нулём, а не
    отсутствие строки. Иначе лаговые признаки будут считаться по
    несуществующему календарю и поедут на всю витрину.
    """
    cfg = config or load_config()
    stg = cfg.get("storage.schemas.staging", "staging")

    counts = read_sql(con, f"""
        SELECT event_date AS date,
               complaint_group,
               borough,
               count(*)                                   AS y,
               count(DISTINCT descriptor)                 AS n_distinct_descriptors,
               avg(created_hour)                          AS avg_created_hour,
               sum(CASE WHEN created_hour BETWEEN 22 AND 23
                         OR created_hour BETWEEN 0 AND 5 THEN 1 ELSE 0 END) AS n_night,
               sum(CASE WHEN open_data_channel_type = 'PHONE'  THEN 1 ELSE 0 END) AS n_phone,
               sum(CASE WHEN open_data_channel_type = 'ONLINE' THEN 1 ELSE 0 END) AS n_online,
               sum(CASE WHEN open_data_channel_type = 'MOBILE' THEN 1 ELSE 0 END) AS n_mobile,
               avg(latitude)                              AS mean_lat,
               avg(longitude)                             AS mean_lon,
               stddev_samp(latitude)                      AS spread_lat,
               stddev_samp(longitude)                     AS spread_lon
        FROM "{stg}"."{REQUESTS_TABLE}"
        GROUP BY 1, 2, 3
    """)

    if counts.empty:
        raise RuntimeError("staging.requests_clean пуста — нечего агрегировать")

    counts["date"] = pd.to_datetime(counts["date"]).dt.date

    # Полная сетка дат × групп × районов
    all_dates = pd.date_range(min(counts["date"]), max(counts["date"]), freq="D").date
    grid = pd.MultiIndex.from_product(
        [all_dates, sorted(counts["complaint_group"].unique()), sorted(counts["borough"].unique())],
        names=["date", "complaint_group", "borough"],
    ).to_frame(index=False)

    panel = grid.merge(counts, on=["date", "complaint_group", "borough"], how="left")
    filled = int(panel["y"].isna().sum())
    panel["y"] = panel["y"].fillna(0).astype(int)
    for col in ("n_distinct_descriptors", "n_night", "n_phone", "n_online", "n_mobile"):
        panel[col] = panel[col].fillna(0).astype(int)

    record_check(con, "staging", DAILY_TABLE, "panel_is_complete", True,
                 f"{len(panel)} строк, дозаполнено нулями {filled}", None,
                 "Полная сетка дата × группа × район без пропущенных дней", run_id)

    expected = len(all_dates) * counts["complaint_group"].nunique() * counts["borough"].nunique()
    record_check(con, "staging", DAILY_TABLE, "panel_size_matches_grid",
                 len(panel) == expected, len(panel), expected, None, run_id)

    replace_table(con, stg, DAILY_TABLE, panel)
    log.info("staging.%s: панель %d строк за %d дней", DAILY_TABLE, len(panel), len(all_dates))
    return len(panel)


def run_staging(con: duckdb.DuckDBPyConnection, config: Config | None = None) -> dict[str, int]:
    cfg = config or load_config()
    return {
        "requests_clean": build_requests_clean(con, cfg),
        "weather_clean": build_weather_clean(con, cfg),
        "daily_counts": build_daily_counts(con, cfg),
    }
