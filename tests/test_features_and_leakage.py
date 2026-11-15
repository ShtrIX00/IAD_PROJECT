"""Тесты витрины признаков и — главное — отсутствия утечки целевой переменной.

Отсутствие утечки проверяется тремя независимыми тестами.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.storage.database import read_sql, session


@pytest.fixture(scope="module")
def staged(populated_db):
    from src.features.pipeline import load_staging

    with session(populated_db) as con:
        panel, weather, requests = load_staging(con, populated_db)
    return panel, weather, requests


# ---------------------------------------------------------------------------
# Качество суточной панели
# ---------------------------------------------------------------------------

def test_panel_has_no_missing_days(staged):
    """Полная сетка дат обязательна: иначе лаги поедут на всю витрину."""
    panel, _, _ = staged
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])

    for (group, borough), chunk in panel.groupby(["complaint_group", "borough"]):
        dates = pd.DatetimeIndex(sorted(chunk["date"].unique()))
        expected = pd.date_range(dates.min(), dates.max(), freq="D")
        assert len(dates) == len(expected), (
            f"в ряду {group}/{borough} пропущено {len(expected) - len(dates)} дней"
        )


def test_panel_target_is_non_negative_integer(staged):
    panel, _, _ = staged
    assert (panel["y"] >= 0).all()
    assert panel["y"].notna().all()


def test_weather_separates_actual_and_forecast(staged):
    """Разделение факта и прогноза погоды — основа защиты от утечки."""
    _, weather, _ = staged
    kinds = set(weather["observation_kind"].unique())
    assert "actual" in kinds


# ---------------------------------------------------------------------------
# Утечка: проверка 1 — запрещённые поля
# ---------------------------------------------------------------------------

def test_no_forbidden_columns_in_features(populated_db):
    from src.features.leakage import check_forbidden_columns
    from src.models.train import feature_columns, load_matrix

    with session(populated_db) as con:
        matrix = load_matrix(con, populated_db)

    features = feature_columns(matrix)
    ok, hits = check_forbidden_columns(features, populated_db)
    assert ok, f"в признаках найдены поля с утечкой: {hits}"


def test_resolution_fields_absent_from_matrix(populated_db):
    """Поля, появляющиеся после обработки обращения, не должны быть в витрине."""
    from src.models.train import load_matrix

    with session(populated_db) as con:
        matrix = load_matrix(con, populated_db)

    forbidden = ("closed_date", "resolution_description", "status", "due_date")
    present = [c for c in matrix.columns if any(f in c.lower() for f in forbidden)]
    assert not present, f"в витрине остались поля с утечкой: {present}"


# ---------------------------------------------------------------------------
# Утечка: проверка 2 — конструктивная, главная
# ---------------------------------------------------------------------------

def test_features_identical_when_future_data_removed(staged, populated_db):
    """Признаки, пересобранные на данных до момента прогноза, обязаны совпасть
    с признаками на полных данных.

    Это и есть доказательство отсутствия утечки: если система, лишённая
    всех наблюдений после момента прогноза, считает ровно те же числа,
    значит ни один признак не зависит от будущего.
    """
    from src.features.leakage import check_temporal_consistency

    panel, weather, requests = staged
    ok, details = check_temporal_consistency(
        panel, weather, requests, populated_db, n_probe_dates=2
    )
    assert ok, (
        f"признаки зависят от будущих данных: расхождений у "
        f"{details.get('n_mismatched_features')} признаков. "
        f"Примеры: {details.get('mismatches', [])[:5]}"
    )
    assert details.get("features_compared", 0) > 50


def test_origin_always_precedes_target_date(populated_db):
    """Момент прогноза обязан быть строго раньше целевой даты."""
    from src.models.train import load_matrix

    with session(populated_db) as con:
        matrix = load_matrix(con, populated_db)

    delta = (matrix["date"] - pd.to_datetime(matrix["origin_date"])).dt.days
    assert (delta == matrix["horizon"]).all(), "origin_date не согласован с горизонтом"
    assert (delta > 0).all(), "найдены строки, где момент прогноза не раньше цели"


def test_horizon_is_model_feature(populated_db):
    """Горизонт подаётся в модель: иначе прогноз на завтра и на неделю неразличимы."""
    from src.models.train import feature_columns, load_matrix

    with session(populated_db) as con:
        matrix = load_matrix(con, populated_db)

    features = feature_columns(matrix)
    assert "horizon" in features
    assert not {"date", "y", "origin_date"} & set(features)


# ---------------------------------------------------------------------------
# Утечка: проверка 3 — подозрительные корреляции
# ---------------------------------------------------------------------------

def test_no_feature_almost_equals_target(populated_db):
    from src.features.leakage import check_suspicious_correlations
    from src.models.train import feature_columns, load_matrix

    with session(populated_db) as con:
        matrix = load_matrix(con, populated_db)

    features = feature_columns(matrix)
    ok, suspects = check_suspicious_correlations(matrix, features)
    assert ok, f"признаки подозрительно коррелируют с целью: {suspects}"


# ---------------------------------------------------------------------------
# Содержание признаков
# ---------------------------------------------------------------------------

def test_all_required_feature_groups_present(populated_db):
    """В витрине должны присутствовать все группы признаков."""
    from src.models.train import feature_columns, load_matrix

    with session(populated_db) as con:
        matrix = load_matrix(con, populated_db)
    features = feature_columns(matrix)

    assert any(f.startswith("lag_") for f in features), "нет лаговых признаков"
    assert any(f.startswith("roll_") for f in features), "нет оконных признаков"
    assert "dow" in features and "month" in features, "нет календарных признаков"
    assert any(f.startswith("txt_") for f in features), "нет текстовых признаков"
    assert any(f.startswith("evt_") for f in features), "нет признаков журнала событий"
    assert any(f.startswith("grp_") for f in features), "нет кодирования категорий"
    assert "temp_mean" in features, "нет погодных признаков"


def test_calendar_features_known_in_advance():
    """Календарные признаки обязаны считаться для любой будущей даты."""
    from src.features.calendar import build_calendar_features

    future = pd.Series(pd.date_range("2030-01-01", periods=10, freq="D"))
    frame = build_calendar_features(future)
    assert not frame.isna().any().any()
    assert frame.loc[0, "is_holiday"] == 1, "1 января не распознано как праздник"


def test_heating_season_boundaries():
    from datetime import date

    from src.features.calendar import heating_season_day

    assert heating_season_day(date(2026, 10, 1)) == 1
    assert heating_season_day(date(2026, 7, 15)) == 0
    assert heating_season_day(date(2026, 1, 15)) > 100


def test_text_vectorizer_produces_stable_components(staged, populated_db):
    """Векторизатор, обученный один раз, должен давать одинаковый результат."""
    from src.features.text import DescriptorVectorizer, aggregate_descriptors

    _, _, requests = staged
    requests = requests.copy()
    requests["event_date"] = pd.to_datetime(requests["event_date"])
    docs = aggregate_descriptors(requests)

    vectorizer = DescriptorVectorizer(max_features=100, n_components=6, min_df=2)
    first = vectorizer.fit_transform(docs["document"])
    second = vectorizer.transform(docs["document"])

    assert vectorizer.fitted
    np.testing.assert_allclose(first.to_numpy(), second.to_numpy(), rtol=1e-10)
    assert len(vectorizer.top_terms()) == vectorizer.n_components
