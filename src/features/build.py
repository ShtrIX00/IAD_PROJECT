"""Витрина признаков: единый код для обучения и для прогноза.

Признаки при обучении и при построении прогноза в эксплуатации считаются
одним кодом: функция build_feature_matrix одна, режим обучения и режим
инференса отличаются только тем, известна ли целевая переменная. Любое
расхождение между обучением и эксплуатацией этим исключено.

КЛЮЧЕВАЯ КОНСТРУКЦИЯ: признаки привязаны к МОМЕНТУ ПРОГНОЗА, а не к дате,
на которую строится прогноз.

    origin = target_date - horizon

Для строки (target_date = T, horizon = h) все признаки, зависящие от истории
обращений, берутся на дату origin = T - h и раньше. Поэтому модель физически
не может увидеть ни одного наблюдения, которого не существовало в момент,
когда прогноз делается. Утечка исключена конструкцией, а не проверкой
постфактум — проверка в src/features/leakage.py лишь подтверждает это.

Погода на целевую дату берётся из ПРОГНОЗА погоды (observation_kind =
'forecast'), а не из фактических наблюдений: в момент построения прогноза
фактической погоды на завтра ещё нет.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.features.calendar import build_calendar_features
from src.features.text import DescriptorVectorizer, aggregate_descriptors
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

KEY_COLUMNS = ["date", "complaint_group", "borough"]
META_COLUMNS = ["date", "complaint_group", "borough", "horizon", "origin_date", "y"]

# Служебные колонки, которые не подаются в модель. Горизонт в их число
# не входит: он и ключ строки, и признак — модель должна знать, на сколько
# дней вперёд строится прогноз, иначе прогноз на завтра и на неделю
# для неё неразличимы.
NON_FEATURE_COLUMNS = ["date", "complaint_group", "borough", "origin_date", "y"]


@dataclass
class FeatureArtifacts:
    """Всё, что нужно сохранить, чтобы признаки на инференсе считались так же."""

    feature_names: list[str] = field(default_factory=list)
    vectorizer: DescriptorVectorizer | None = None
    group_categories: list[str] = field(default_factory=list)
    borough_categories: list[str] = field(default_factory=list)
    target_encoding: dict[str, float] = field(default_factory=dict)


# ===========================================================================
# Блок признаков момента прогноза (origin features)
# ===========================================================================

def _build_origin_block(
    panel: pd.DataFrame,
    config: Config,
    vectorizer: DescriptorVectorizer | None,
    text_docs: pd.DataFrame | None,
) -> pd.DataFrame:
    """Признаки, известные на дату origin.

    На выходе таблица, в которой строка с датой D содержит всё, что система
    знает о паре «группа × район» по состоянию на конец дня D включительно.
    Дальше этот блок присоединяется к целевой строке по origin_date.
    """
    lags = list(config.get("features.lags", [1, 7, 14, 28]))
    windows = list(config.get("features.rolling_windows", [7, 28]))

    # Порядок строк критичен: сортируем по ключу группы, затем по дате.
    # Иначе groupby.rolling вернёт значения в порядке групп, а присваивание
    # через .to_numpy() молча сдвинет их относительно строк кадра. Эта ошибка
    # не ломает обучение, но делает признаки некорректными — её ловит
    # проверка временной согласованности в src/features/leakage.py.
    frame = (
        panel.sort_values(["complaint_group", "borough", "date"])
        .reset_index(drop=True)
        .copy()
    )
    g = frame.groupby(["complaint_group", "borough"], observed=True)["y"]

    # Колонки накапливаем в словаре и собираем одним concat: поколоночное
    # присваивание на 130 признаках фрагментирует кадр и заметно тормозит.
    cols: dict[str, np.ndarray] = {}

    def _aligned(series: pd.Series) -> np.ndarray:
        """Привести результат groupby-операции к порядку строк frame."""
        if isinstance(series.index, pd.MultiIndex):
            series = series.reset_index(level=list(range(series.index.nlevels - 1)), drop=True)
        return series.reindex(frame.index).to_numpy()

    # --- лаговые признаки -------------------------------------------------
    # lag_1 — значение в сам день origin, lag_k — за (k-1) дней до него
    for lag in lags:
        cols[f"lag_{lag}"] = _aligned(g.shift(lag - 1))

    # --- оконные признаки --------------------------------------------------
    for window in windows:
        roll = g.rolling(window, min_periods=max(2, window // 3))
        cols[f"roll_mean_{window}"] = _aligned(roll.mean())
        cols[f"roll_median_{window}"] = _aligned(roll.median())
        cols[f"roll_std_{window}"] = _aligned(roll.std())
        cols[f"roll_max_{window}"] = _aligned(roll.max())
        cols[f"roll_min_{window}"] = _aligned(roll.min())

    # Тренд за последние две недели: наклон линейной аппроксимации
    cols["trend_14"] = _aligned(
        g.rolling(14, min_periods=7).apply(
            lambda s: np.polyfit(np.arange(len(s)), s, 1)[0] if len(s) >= 7 else np.nan,
            raw=True,
        )
    )

    # --- производные от лагов ---------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        def _safe_div(a: str, b: str) -> np.ndarray:
            num, den = cols[a].astype(float), cols[b].astype(float)
            return np.where(np.abs(den) < 1e-9, np.nan, num / np.where(den == 0, np.nan, den))

        if "roll_mean_7" in cols and "roll_mean_28" in cols:
            cols["ratio_7_28"] = _safe_div("roll_mean_7", "roll_mean_28")
        if "lag_1" in cols and "roll_mean_7" in cols:
            cols["ratio_last_to_week"] = _safe_div("lag_1", "roll_mean_7")
        if "lag_1" in cols and "lag_7" in cols:
            cols["diff_1_7"] = cols["lag_1"].astype(float) - cols["lag_7"].astype(float)
        if "lag_7" in cols and "lag_14" in cols:
            cols["diff_7_14"] = cols["lag_7"].astype(float) - cols["lag_14"].astype(float)

    # --- признаки журнала событий -----------------------------------------
    # Это тоже слабоструктурированный источник: не текст, а структура
    # потока событий — каналы подачи, ночная активность, география.
    event_cols = [
        "n_distinct_descriptors", "avg_created_hour", "n_night",
        "n_phone", "n_online", "n_mobile", "spread_lat", "spread_lon",
    ]
    present = [c for c in event_cols if c in frame.columns]
    if present:
        gg = frame.groupby(["complaint_group", "borough"], observed=True)[present]
        smoothed = gg.rolling(7, min_periods=2).mean()
        for col in present:
            cols[f"evt_{col}"] = frame[col].to_numpy()
            cols[f"evt_{col}_roll7"] = _aligned(smoothed[col])

        with np.errstate(divide="ignore", invalid="ignore"):
            denom = frame["y"].astype(float).replace(0, np.nan).to_numpy()
            cols["evt_night_share"] = frame["n_night"].to_numpy() / denom
            cols["evt_phone_share"] = frame["n_phone"].to_numpy() / denom

    out = pd.concat(
        [frame[KEY_COLUMNS], pd.DataFrame(cols, index=frame.index)], axis=1
    )

    # --- текстовые признаки -----------------------------------------------
    if vectorizer is not None and vectorizer.fitted and text_docs is not None:
        vectors = vectorizer.transform(text_docs["document"])
        text_frame = pd.concat(
            [text_docs[KEY_COLUMNS].reset_index(drop=True), vectors.reset_index(drop=True)],
            axis=1,
        )
        out = out.merge(text_frame, on=KEY_COLUMNS, how="left")
        out = out.sort_values(["complaint_group", "borough", "date"]).reset_index(drop=True)

        # Сглаживание текстовых компонент: словарь одного дня слишком шумный
        text_cols = vectorizer.component_names
        smoothed_text = out.groupby(
            ["complaint_group", "borough"], observed=True
        )[text_cols].rolling(7, min_periods=1).mean()
        smoothed_cols = {
            f"{col}_roll7": smoothed_text[col]
            .reset_index(level=[0, 1], drop=True)
            .reindex(out.index)
            .to_numpy()
            for col in text_cols
        }
        out = pd.concat([out, pd.DataFrame(smoothed_cols, index=out.index)], axis=1)

    # Переименование: явно помечаем, что блок относится к моменту прогноза
    out = out.rename(columns={"date": "origin_date"})
    return out


# ===========================================================================
# Погодные признаки целевой даты
# ===========================================================================

def _build_weather_block(weather: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Погода на целевую дату и её производные.

    Работают не уровни, а ПЕРЕХОДЫ: обращения по отоплению вызывает не
    «минус пять», а «упало на двенадцать за сутки» и «третий день подряд
    ниже нуля». Поэтому помимо сырых значений считаются дельты,
    накопленные осадки и длины серий.
    """
    lags = list(config.get("features.weather_lags", [1, 2]))

    w = weather.sort_values(["borough", "date"]).reset_index(drop=True).copy()
    numeric = ["temp_max", "temp_min", "temp_mean", "feels_like_min",
               "precipitation_sum", "rain_sum", "snowfall_sum", "wind_max", "wind_gust_max"]
    numeric = [c for c in numeric if c in w.columns]

    gb = w.groupby("borough", observed=True)

    def _aligned(series: pd.Series) -> np.ndarray:
        if isinstance(series.index, pd.MultiIndex):
            series = series.reset_index(level=list(range(series.index.nlevels - 1)), drop=True)
        return series.reindex(w.index).to_numpy()

    # Дельты к предыдущим дням
    for lag in lags:
        w[f"temp_delta_{lag}d"] = w["temp_mean"].to_numpy() - _aligned(gb["temp_mean"].shift(lag))
        w[f"precip_lag_{lag}"] = _aligned(gb["precipitation_sum"].shift(lag))
        w[f"snow_lag_{lag}"] = _aligned(gb["snowfall_sum"].shift(lag))

    # Накопленные осадки
    w["precip_sum_48h"] = _aligned(gb["precipitation_sum"].rolling(2, min_periods=1).sum())
    w["precip_sum_72h"] = _aligned(gb["precipitation_sum"].rolling(3, min_periods=1).sum())
    w["snow_sum_72h"] = _aligned(gb["snowfall_sum"].rolling(3, min_periods=1).sum())

    # Средняя температура за неделю: инерция здания важнее сегодняшнего дня
    w["temp_mean_7d"] = _aligned(gb["temp_mean"].rolling(7, min_periods=2).mean())

    # Градусо-дни отопления и охлаждения — стандартная мера в энергетике,
    # здесь работает как мера «насколько некомфортно в квартире»
    w["heating_degree_days"] = np.maximum(18.0 - w["temp_mean"], 0.0)
    w["cooling_degree_days"] = np.maximum(w["temp_mean"] - 22.0, 0.0)

    # Серии холодных дней
    cold = (w["temp_mean"] < 0).astype(int)
    w["cold_streak"] = (
        cold.groupby([w["borough"], (cold != cold.groupby(w["borough"]).shift()).cumsum()])
        .cumsum().to_numpy()
    ) * cold.to_numpy()

    # Цикл замерзания-оттаивания: главный механизм появления ям
    w["freeze_thaw"] = ((w["temp_min"] < 0) & (w["temp_max"] > 2)).astype(int)
    w["freeze_thaw_7d"] = _aligned(
        w.groupby("borough", observed=True)["freeze_thaw"].rolling(7, min_periods=1).sum()
    )

    # Резкое похолодание — триггер всплеска по отоплению
    w["is_cold_snap"] = ((w["temp_delta_1d"] < -6) & (w["temp_mean"] < 10)).astype(int)
    w["is_heavy_rain"] = (w["precipitation_sum"] > 15).astype(int)
    w["is_snow_day"] = (w["snowfall_sum"] > 1).astype(int)
    w["is_heatwave"] = (w["temp_max"] > 30).astype(int)

    keep = ["date", "borough", *numeric, *[c for c in w.columns if c.startswith((
        "temp_delta", "precip_", "snow_", "temp_mean_7d", "heating_degree",
        "cooling_degree", "cold_streak", "freeze_thaw", "is_"))]]
    keep = list(dict.fromkeys(keep))
    return w[keep]


# ===========================================================================
# Сборка полной матрицы
# ===========================================================================

def build_feature_matrix(
    panel: pd.DataFrame,
    weather: pd.DataFrame,
    config: Config | None = None,
    horizons: list[int] | None = None,
    requests: pd.DataFrame | None = None,
    artifacts: FeatureArtifacts | None = None,
    fit_artifacts: bool = False,
    target_dates: list | None = None,
) -> tuple[pd.DataFrame, FeatureArtifacts]:
    """Построить матрицу признаков.

    Параметры
    ---------
    panel
        Суточная панель staging.daily_counts: date, complaint_group, borough, y
        и агрегаты журнала событий.
    weather
        staging.weather_clean, включая прогнозные дни.
    horizons
        Горизонты прогноза. Для каждой целевой даты создаётся по строке
        на каждый горизонт, и момент прогноза отодвигается назад на h дней.
    requests
        staging.requests_clean — нужны для векторизации текста.
    artifacts
        Уже обученные преобразователи. При fit_artifacts=False используются
        как есть, что и обеспечивает одинаковый расчёт признаков
        на обучении и в эксплуатации.
    target_dates
        Если задано, матрица строится только для этих целевых дат
        (режим инференса).
    """
    cfg = config or load_config()
    horizons = horizons or list(range(1, int(cfg.get("target.horizon_days", 7)) + 1))
    artifacts = artifacts or FeatureArtifacts()

    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    weather = weather.copy()
    weather["date"] = pd.to_datetime(weather["date"])

    # --- текстовая модель --------------------------------------------------
    text_docs = None
    if cfg.get("features.text.enabled", True) and requests is not None and not requests.empty:
        req = requests.copy()
        req["event_date"] = pd.to_datetime(req["event_date"])
        text_docs = aggregate_descriptors(req)
        text_docs["date"] = pd.to_datetime(text_docs["date"])

        if fit_artifacts or artifacts.vectorizer is None:
            vec = DescriptorVectorizer(
                max_features=int(cfg.get("features.text.max_features", 300)),
                n_components=int(cfg.get("features.text.n_components", 12)),
                min_df=int(cfg.get("features.text.min_df", 5)),
                random_state=cfg.seed,
            )
            vec.fit(text_docs["document"])
            artifacts.vectorizer = vec

    # --- блоки -------------------------------------------------------------
    origin_block = _build_origin_block(panel, cfg, artifacts.vectorizer, text_docs)
    weather_block = _build_weather_block(weather, cfg)

    # --- каркас целевых строк ---------------------------------------------
    if target_dates is not None:
        wanted = pd.to_datetime(pd.Series(list(target_dates))).unique()
        base_dates = pd.DatetimeIndex(wanted)
    else:
        base_dates = pd.DatetimeIndex(sorted(panel["date"].unique()))

    groups = sorted(panel["complaint_group"].unique())
    boroughs = sorted(panel["borough"].unique())

    skeleton = pd.MultiIndex.from_product(
        [base_dates, groups, boroughs, horizons],
        names=["date", "complaint_group", "borough", "horizon"],
    ).to_frame(index=False)
    skeleton["origin_date"] = skeleton["date"] - pd.to_timedelta(skeleton["horizon"], unit="D")

    # Факт целевой переменной (на инференсе его просто нет)
    skeleton = skeleton.merge(
        panel[[*KEY_COLUMNS, "y"]], on=KEY_COLUMNS, how="left"
    )

    # --- присоединение блоков ---------------------------------------------
    matrix = skeleton.merge(
        origin_block, on=["origin_date", "complaint_group", "borough"], how="left"
    )
    matrix = matrix.merge(
        weather_block.rename(columns={"date": "date"}), on=["date", "borough"], how="left"
    )

    # Погода в момент прогноза: фактическая, в отличие от прогнозной на цель
    origin_weather = weather_block[["date", "borough", "temp_mean", "precipitation_sum", "snowfall_sum"]].rename(
        columns={
            "date": "origin_date",
            "temp_mean": "origin_temp_mean",
            "precipitation_sum": "origin_precip",
            "snowfall_sum": "origin_snow",
        }
    )
    matrix = matrix.merge(origin_weather, on=["origin_date", "borough"], how="left")
    matrix["temp_change_since_origin"] = matrix["temp_mean"] - matrix["origin_temp_mean"]

    # --- календарь ---------------------------------------------------------
    cal = build_calendar_features(matrix["date"])
    matrix = pd.concat([matrix.reset_index(drop=True), cal.reset_index(drop=True)], axis=1)

    # --- категориальные признаки -------------------------------------------
    # Почему one-hot:
    # complaint_group и borough — номинальные признаки малой мощности
    # (6 и 5 значений). One-hot даёт 11 колонок, не создаёт ложного порядка
    # и не требует целевого кодирования, которое на временных рядах само
    # по себе источник утечки. Дополнительно сохраняется целочисленный код
    # для моделей с нативной поддержкой категорий (LightGBM).
    if fit_artifacts or not artifacts.group_categories:
        artifacts.group_categories = groups
        artifacts.borough_categories = boroughs

    encoded: dict[str, np.ndarray] = {}
    for value in artifacts.group_categories:
        encoded[f"grp_{value}"] = (matrix["complaint_group"] == value).astype(int).to_numpy()
    for value in artifacts.borough_categories:
        safe = value.replace(" ", "_").lower()
        encoded[f"bor_{safe}"] = (matrix["borough"] == value).astype(int).to_numpy()

    encoded["group_code"] = matrix["complaint_group"].map(
        {v: i for i, v in enumerate(artifacts.group_categories)}
    ).fillna(-1).astype(int).to_numpy()
    encoded["borough_code"] = matrix["borough"].map(
        {v: i for i, v in enumerate(artifacts.borough_categories)}
    ).fillna(-1).astype(int).to_numpy()

    matrix = pd.concat([matrix, pd.DataFrame(encoded, index=matrix.index)], axis=1)
    matrix["horizon"] = matrix["horizon"].astype(int)

    # --- список признаков ---------------------------------------------------
    excluded = set(NON_FEATURE_COLUMNS)
    feature_names = [
        c for c in matrix.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(matrix[c])
    ]

    if fit_artifacts or not artifacts.feature_names:
        artifacts.feature_names = feature_names
    else:
        # На инференсе состав и порядок колонок обязаны совпадать с обучением
        for col in artifacts.feature_names:
            if col not in matrix.columns:
                matrix[col] = np.nan
        feature_names = artifacts.feature_names

    ordered = list(dict.fromkeys([*META_COLUMNS, *feature_names]))
    matrix = matrix[[c for c in ordered if c in matrix.columns]]

    log.info(
        "Витрина признаков: %d строк, %d признаков, горизонты %s",
        len(matrix), len(feature_names), horizons,
    )
    return matrix, artifacts


def drop_warmup_rows(matrix: pd.DataFrame, config: Config | None = None) -> pd.DataFrame:
    """Отбросить начальные строки, где лаги ещё не заполнены.

    Самый длинный лаг плюс самое длинное окно определяют период разгона.
    Строки из него содержат пропуски в ключевых признаках и только мешают
    обучению.
    """
    cfg = config or load_config()
    max_lag = max(cfg.get("features.lags", [28]))
    max_window = max(cfg.get("features.rolling_windows", [28]))
    warmup = max_lag + max_window

    if matrix.empty:
        return matrix

    start = matrix["date"].min() + pd.Timedelta(days=warmup)
    trimmed = matrix[matrix["date"] >= start].copy()
    log.info("Период разгона %d дней отброшен: осталось %d строк из %d",
             warmup, len(trimmed), len(matrix))
    return trimmed
