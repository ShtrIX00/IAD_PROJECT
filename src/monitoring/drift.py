"""Обнаружение изменения распределений входных данных.

Два независимых по природе метода:

  PSI (Population Stability Index) — сравнивает доли наблюдений по корзинам
  эталонного распределения. Общепринятые пороги: до 0.1 сдвига нет,
  0.1–0.25 умеренный, выше 0.25 существенный. Метод устойчив к выбросам,
  но зависит от разбиения на корзины.

  Критерий Колмогорова — Смирнова — сравнивает функции распределения
  целиком, без корзин. Чувствительнее PSI, но на больших выборках
  отвергает гипотезу о совпадении при любом практически незначимом
  отличии, поэтому используется как дополнение, а не как основной сигнал.

Расхождение двух методов само по себе информативно: PSI без KS обычно
означает сдвиг в хвостах, KS без PSI — мелкий, но систематический сдвиг.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

EPSILON = 1e-6


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """PSI между эталонным и текущим распределениями."""
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) < 20 or len(current) < 20:
        return float("nan")

    # Границы корзин по квантилям эталона: так корзины заполнены равномерно
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(reference, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_share = np.clip(ref_counts / max(ref_counts.sum(), 1), EPSILON, None)
    cur_share = np.clip(cur_counts / max(cur_counts.sum(), 1), EPSILON, None)

    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def ks_test(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) < 20 or len(current) < 20:
        return float("nan"), float("nan")
    statistic, pvalue = stats.ks_2samp(reference, current)
    return float(statistic), float(pvalue)


def classify(psi: float, ks_pvalue: float, config: Config) -> str:
    psi_alert = float(config.get("monitoring.drift.psi_alert", 0.25))
    psi_warning = float(config.get("monitoring.drift.psi_warning", 0.10))
    ks_alert = float(config.get("monitoring.drift.ks_pvalue_alert", 0.01))

    if not np.isnan(psi) and psi >= psi_alert:
        return "alert"
    if not np.isnan(psi) and psi >= psi_warning:
        return "warning"
    if not np.isnan(ks_pvalue) and ks_pvalue < ks_alert:
        return "warning"
    return "ok"


def monitored_features(feature_names: list[str], config: Config) -> list[str]:
    """Отсеять признаки, по которым дрейф отслеживать бессмысленно.

    Детерминированные календарные признаки известны заранее на любую дату.
    Их распределение в ноябре всегда отличается от летнего, но это ход
    календаря, а не изменение данных. Если их не исключить, детектор
    каждую осень рапортует о катастрофе, и доверие к нему исчезает.
    """
    excluded = set(config.get("monitoring.drift.exclude_features", []) or [])
    kept = [f for f in feature_names if f not in excluded and not f.startswith(("grp_", "bor_"))]
    skipped = len(feature_names) - len(kept)
    if skipped:
        log.info("Из мониторинга дрейфа исключено %d детерминированных признаков", skipped)
    return kept


def _seasonal_reference_mask(
    dates: pd.Series,
    current_from: pd.Timestamp,
    current_to: pd.Timestamp,
    window_days: int,
    years_back: int,
) -> pd.Series:
    """Маска наблюдений того же календарного периода прошлых лет."""
    mask = pd.Series(False, index=dates.index)
    for year in range(1, years_back + 1):
        shift = pd.DateOffset(years=year)
        start = current_from - shift - pd.Timedelta(days=window_days)
        end = current_to - shift + pd.Timedelta(days=window_days)
        mask |= (dates >= start) & (dates <= end)
    return mask


def detect(
    con: duckdb.DuckDBPyConnection,
    matrix: pd.DataFrame,
    feature_names: list[str],
    config: Config | None = None,
    persist: bool = True,
) -> pd.DataFrame:
    """Сравнить свежее окно данных с эталонным и записать результат.

    Режим seasonal (по умолчанию): эталон — тот же календарный период
    прошлых лет. Отвечает на вопрос «этот ноябрь не такой, как предыдущие
    ноябри?», и именно это интересно на сезонных данных.

    Режим rolling: эталон — предшествующие reference_window_days. Проще,
    но на сезонных рядах даёт постоянные ложные срабатывания. Оставлен
    как опция для сравнения: разница между режимами наглядно показывает,
    почему выбор эталона важнее выбора статистического критерия.

    Если истории на сезонный эталон не хватает, система честно
    откатывается к скользящему и пишет об этом в журнал.
    """
    cfg = config or load_config()
    mode = cfg.get("monitoring.drift.reference_mode", "seasonal")
    ref_days = int(cfg.get("monitoring.drift.reference_window_days", 180))
    cur_days = int(cfg.get("monitoring.drift.current_window_days", 28))
    seasonal_window = int(cfg.get("monitoring.drift.seasonal_window_days", 21))
    years_back = int(cfg.get("monitoring.drift.seasonal_years_back", 3))

    matrix = matrix.copy()
    matrix["date"] = pd.to_datetime(matrix["date"])
    last = matrix["date"].max()
    first = matrix["date"].min()

    current_from = last - pd.Timedelta(days=cur_days - 1)
    current = matrix[matrix["date"] >= current_from]

    if mode == "seasonal" and (current_from - pd.DateOffset(years=1)) >= first:
        reference_mask = _seasonal_reference_mask(
            matrix["date"], current_from, last, seasonal_window, years_back
        )
        reference = matrix[reference_mask]
        reference_from = reference["date"].min() if not reference.empty else first
        reference_to = reference["date"].max() if not reference.empty else first
        used_mode = "seasonal"
    else:
        if mode == "seasonal":
            log.warning(
                "Истории меньше года, сезонный эталон недоступен — "
                "используется скользящий. Срабатывания на сезонных признаках ожидаемы."
            )
        reference_to = current_from - pd.Timedelta(days=1)
        reference_from = reference_to - pd.Timedelta(days=ref_days - 1)
        reference = matrix[(matrix["date"] >= reference_from) & (matrix["date"] <= reference_to)]
        used_mode = "rolling"

    if reference.empty or current.empty:
        log.warning("Недостаточно истории для проверки дрейфа")
        return pd.DataFrame()

    tracked = monitored_features(feature_names, cfg)

    # Одна метка времени на весь запуск. Если брать datetime.now() внутри
    # цикла, у каждого признака окажется своя метка, и выборка «последняя
    # проверка» вернёт одну строку вместо всех.
    checked_at = datetime.now()

    rows = []
    for feature in tracked:
        if feature not in matrix.columns:
            continue
        ref_values = pd.to_numeric(reference[feature], errors="coerce").to_numpy(dtype=float)
        cur_values = pd.to_numeric(current[feature], errors="coerce").to_numpy(dtype=float)

        psi = population_stability_index(ref_values, cur_values)
        ks_stat, ks_p = ks_test(ref_values, cur_values)
        severity = classify(psi, ks_p, cfg)

        rows.append({
            "checked_at": checked_at,
            "feature": feature,
            "psi": psi,
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_p,
            "severity": severity,
            "reference_from": reference_from.date(),
            "reference_to": reference_to.date(),
            "current_from": current_from.date(),
            "current_to": last.date(),
        })

    table = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)

    if persist and not table.empty:
        con.register("_drift_tmp", table)
        con.execute("INSERT INTO service.drift_log SELECT * FROM _drift_tmp")
        con.unregister("_drift_tmp")

    alerts = int((table["severity"] == "alert").sum())
    warnings_count = int((table["severity"] == "warning").sum())
    log.info(
        "Дрейф (%s эталон): %s..%s против текущего окна %s..%s. "
        "Тревог %d, предупреждений %d из %d отслеживаемых признаков",
        used_mode, reference_from.date(), reference_to.date(),
        current_from.date(), last.date(), alerts, warnings_count, len(table),
    )
    if alerts:
        log.warning("Признаки с существенным дрейфом: %s",
                    ", ".join(table[table["severity"] == "alert"].head(5)["feature"]))

    return table


def detect_by_segment(
    con: duckdb.DuckDBPyConnection,
    matrix: pd.DataFrame,
    feature_names: list[str],
    config: Config | None = None,
    segment_column: str = "complaint_group",
    persist: bool = True,
) -> pd.DataFrame:
    """Проверить дрейф отдельно по каждому сегменту.

    Зачем это нужно. Объединённое по всем категориям распределение
    маскирует локальные сдвиги: всплеск обращений по отоплению затрагивает
    шестую часть строк, и на общем распределении лагов он почти не виден.
    Детектор, работающий только на объединённых данных, пропустит аварию
    в одной службе — ровно тот случай, ради которого мониторинг и нужен.

    Посегментная проверка отвечает на вопрос «где именно изменилось»,
    а это и есть то, что нужно диспетчеру.
    """
    cfg = config or load_config()

    if segment_column not in matrix.columns:
        log.warning("Нет колонки сегмента '%s', посегментный дрейф пропущен", segment_column)
        return pd.DataFrame()

    # Фильтруем признаки один раз: иначе detect() напишет в журнал
    # одно и то же сообщение по разу на каждый сегмент.
    tracked = monitored_features(feature_names, cfg)

    frames = []
    for segment, chunk in matrix.groupby(segment_column, observed=True):
        table = detect(con, chunk, tracked, cfg, persist=False)
        if table.empty:
            continue
        table.insert(1, "segment", segment)
        frames.append(table)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)

    if persist:
        # В общий журнал пишем без колонки сегмента, чтобы не ломать схему,
        # а посегментный срез сохраняем в отдельную таблицу mart-слоя.
        from src.storage.database import replace_table

        replace_table(con, cfg.get("storage.schemas.mart", "mart"),
                      "drift_by_segment", result)

    worst = (
        result.assign(is_alert=result["severity"].eq("alert"))
        .groupby("segment")["is_alert"].mean()
        .sort_values(ascending=False)
    )
    log.info(
        "Посегментный дрейф: худший сегмент '%s' — %.0f%% признаков с тревогой",
        worst.index[0], worst.iloc[0] * 100,
    )
    for segment, share in worst.items():
        if share > 0:
            log.info("    %-20s %5.1f%% признаков с существенным дрейфом",
                     segment, share * 100)
    return result


def drift_share(table: pd.DataFrame) -> float:
    """Доля признаков с существенным дрейфом — вход для правила переобучения."""
    if table.empty:
        return 0.0
    return float((table["severity"] == "alert").mean())


def worst_segment_share(table: pd.DataFrame) -> tuple[str | None, float]:
    """Сегмент с наибольшей долей признаков в тревоге.

    Правило переобучения смотрит именно на худший сегмент, а не на среднее:
    поломка в одной категории — достаточная причина переобучить модель,
    даже если остальные пять в порядке.
    """
    if table.empty or "segment" not in table.columns:
        return None, 0.0
    shares = (
        table.assign(is_alert=table["severity"].eq("alert"))
        .groupby("segment")["is_alert"].mean()
        .sort_values(ascending=False)
    )
    return str(shares.index[0]), float(shares.iloc[0])
