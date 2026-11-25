"""Тесты модельного ядра, валидации, мониторинга и управления версиями.

Покрывают модельное ядро, мониторинг и управление версиями моделей.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.storage.database import session


# ===========================================================================
# Схема валидации
# ===========================================================================

def test_train_always_precedes_test():
    """Обучающая часть обязана быть строго раньше проверочной."""
    from src.models.validation import assert_no_temporal_overlap, make_expanding_folds

    dates = pd.Series(pd.date_range("2024-01-01", periods=600, freq="D"))
    folds = make_expanding_folds(dates, n_splits=5, test_size_days=28, holdout_days=56)

    assert len(folds) == 5
    assert_no_temporal_overlap(folds)
    for fold in folds:
        assert fold.train_end < fold.test_start


def test_folds_expand_over_time():
    from src.models.validation import make_expanding_folds

    dates = pd.Series(pd.date_range("2024-01-01", periods=600, freq="D"))
    folds = make_expanding_folds(dates, n_splits=4, test_size_days=28)

    lengths = [(f.train_end - f.train_start).days for f in folds]
    assert lengths == sorted(lengths), "окно обучения не расширяется"


def test_holdout_excluded_from_all_folds():
    """Отложенная выборка не должна попасть ни в один фолд."""
    from src.models.validation import make_expanding_folds

    dates = pd.Series(pd.date_range("2024-01-01", periods=600, freq="D"))
    holdout_days = 56
    folds = make_expanding_folds(dates, n_splits=5, test_size_days=28,
                                 holdout_days=holdout_days)
    boundary = dates.max() - pd.Timedelta(days=holdout_days)
    for fold in folds:
        assert fold.test_end <= boundary


def test_gap_separates_train_and_test():
    from src.models.validation import make_expanding_folds

    dates = pd.Series(pd.date_range("2024-01-01", periods=400, freq="D"))
    folds = make_expanding_folds(dates, n_splits=3, test_size_days=28, gap_days=7)
    for fold in folds:
        assert (fold.test_start - fold.train_end).days == 8


def test_split_holdout_returns_disjoint_parts():
    from src.models.validation import split_holdout

    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=300, freq="D")})
    development, holdout = split_holdout(frame, 56)
    assert development["date"].max() < holdout["date"].min()
    assert len(development) + len(holdout) == len(frame)


# ===========================================================================
# Метрики
# ===========================================================================

def test_metrics_on_perfect_prediction():
    from src.models.metrics import compute_all

    y = np.array([10.0, 20.0, 30.0])
    result = compute_all(y, y)
    assert result["MAE"] == 0
    assert result["RMSE"] == 0
    assert result["MAPE"] == 0


def test_mape_skips_zero_actuals():
    """Нули в факте не должны превращать MAPE в бесконечность."""
    from src.models.metrics import mape

    y_true = np.array([0.0, 10.0, 20.0])
    y_pred = np.array([5.0, 11.0, 18.0])
    value = mape(y_true, y_pred)
    assert np.isfinite(value)
    assert 0 < value < 100


def test_bias_sign_is_interpretable():
    from src.models.metrics import bias

    # Модель систематически занижает => положительный сдвиг
    assert bias(np.array([10.0, 10.0]), np.array([8.0, 8.0])) == pytest.approx(2.0)


def test_brigade_translation(config):
    """Ошибка прогноза должна переводиться в смены бригад."""
    from src.models.metrics import to_brigades

    frame = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01"] * 4),
        "horizon": [1, 1, 1, 1],
        "complaint_group": ["heating"] * 4,
        "y": [120.0, 120.0, 120.0, 120.0],
        "y_pred": [132.0, 108.0, 120.0, 144.0],
    })
    result = to_brigades(frame, config)

    assert result["brigade_mae"] > 0
    assert result["wasted_shifts_per_day"] > 0
    assert result["missing_shifts_per_day"] > 0


def test_improvement_over_baseline():
    from src.models.metrics import improvement_over_baseline

    assert improvement_over_baseline(8.0, 10.0) == pytest.approx(20.0)
    assert improvement_over_baseline(12.0, 10.0) == pytest.approx(-20.0)


# ===========================================================================
# Базовая модель
# ===========================================================================

def test_seasonal_naive_reproduces_week_ago_value():
    """Базовая модель обязана возвращать значение того же дня недели."""
    from src.models.estimators import SeasonalNaive

    frame = pd.DataFrame({
        "horizon": [1, 1, 1],
        "lag_7": [42.0, 17.0, 90.0],
        "roll_mean_7": [50.0, 50.0, 50.0],
        "y": [40.0, 20.0, 88.0],
    })
    model = SeasonalNaive({"season_length": 7}).fit(frame, ["lag_7"])
    np.testing.assert_allclose(model.predict(frame), [42.0, 17.0, 90.0])


def test_predictions_are_non_negative(populated_db):
    """Число обращений не может быть отрицательным ни у одной модели."""
    from src.models.estimators import RidgeModel
    from src.models.train import feature_columns, load_matrix

    with session(populated_db) as con:
        matrix = load_matrix(con, populated_db)
    features = feature_columns(matrix)
    train = matrix[matrix["y"].notna()].head(8000)

    model = RidgeModel({"alpha": 1.0}).fit(train, features)
    predictions = model.predict(train)
    assert (predictions >= 0).all()


def test_registry_lists_three_model_classes(config):
    """Не менее трёх моделей: одна базовая, остальные разных классов."""
    from src.models.estimators import build_models

    models = build_models(config)
    classes = {m.model_class for m in models.values()}

    assert len(models) >= 3
    assert "baseline" in classes
    assert len(classes - {"baseline"}) >= 2, "модели не относятся к разным классам"


# ===========================================================================
# Дрейф
# ===========================================================================

def test_psi_is_zero_for_identical_distributions():
    from src.monitoring.drift import population_stability_index

    rng = np.random.default_rng(0)
    sample = rng.normal(0, 1, 5000)
    assert population_stability_index(sample, sample) == pytest.approx(0.0, abs=1e-9)


def test_psi_detects_shifted_distribution():
    from src.monitoring.drift import population_stability_index

    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 5000)
    shifted = rng.normal(2.5, 1, 5000)
    assert population_stability_index(reference, shifted) > 0.25


def test_ks_test_detects_shift():
    from src.monitoring.drift import ks_test

    rng = np.random.default_rng(1)
    _, p_same = ks_test(rng.normal(0, 1, 2000), rng.normal(0, 1, 2000))
    _, p_shifted = ks_test(rng.normal(0, 1, 2000), rng.normal(1.5, 1, 2000))

    assert p_same > 0.01
    assert p_shifted < 0.01


def test_calendar_features_excluded_from_drift(config):
    """Детерминированный календарь не должен отслеживаться как дрейф."""
    from src.monitoring.drift import monitored_features

    features = ["month", "day_of_year", "temp_mean", "lag_7", "grp_heating", "dow"]
    tracked = monitored_features(features, config)

    assert "temp_mean" in tracked
    assert "lag_7" in tracked
    assert "month" not in tracked
    assert "dow" not in tracked
    assert "grp_heating" not in tracked


def test_drift_severity_thresholds(config):
    from src.monitoring.drift import classify

    assert classify(0.03, 0.5, config) == "ok"
    assert classify(0.15, 0.5, config) == "warning"
    assert classify(0.40, 0.5, config) == "alert"


# ===========================================================================
# Реестр версий: вывод в эксплуатацию и откат
# ===========================================================================

@pytest.fixture
def registry_db(config):
    from src.models import registry as R
    from src.storage.database import init_database

    init_database(config)
    with session(config) as con:
        con.execute("DELETE FROM service.model_registry")
        yield con, R


def _make_version(R, name: str, cv_mae: float, holdout_mae: float | None = 1.0):
    return R.ModelVersion(
        model_id=R.new_model_id(name),
        model_name=name,
        model_class="gradient_boosting",
        cv_metrics={"MAE": cv_mae},
        holdout_metrics={"MAE": holdout_mae} if holdout_mae is not None else {},
        feature_list=["a", "b"],
    )


def test_first_version_goes_to_production(registry_db, config):
    con, R = registry_db
    version = _make_version(R, "lightgbm", 10.0)
    R.register(con, version)

    result = R.promote(con, version.model_id, config)
    assert result["promoted"]
    assert R.get_production(con)["model_id"] == version.model_id


def test_better_version_replaces_current(registry_db, config):
    con, R = registry_db
    first = _make_version(R, "lightgbm", 10.0)
    R.register(con, first)
    R.promote(con, first.model_id, config)

    second = _make_version(R, "lightgbm", 8.0)   # на 20% лучше
    R.register(con, second)
    result = R.promote(con, second.model_id, config)

    assert result["promoted"]
    assert R.get_production(con)["model_id"] == second.model_id
    stage = con.execute(
        "SELECT stage FROM service.model_registry WHERE model_id = ?", [first.model_id]
    ).fetchone()[0]
    assert stage == "archived", "предыдущая версия должна архивироваться, а не удаляться"


def test_marginally_better_version_is_not_promoted(registry_db, config):
    """Прирост меньше порога не повод менять версию в эксплуатации."""
    con, R = registry_db
    first = _make_version(R, "lightgbm", 10.0)
    R.register(con, first)
    R.promote(con, first.model_id, config)

    second = _make_version(R, "lightgbm", 9.95)  # прирост 0.5% < порога 2%
    R.register(con, second)
    result = R.promote(con, second.model_id, config)

    assert not result["promoted"]
    assert R.get_production(con)["model_id"] == first.model_id


def test_version_without_holdout_is_not_promoted(registry_db, config):
    con, R = registry_db
    version = _make_version(R, "lightgbm", 5.0, holdout_mae=None)
    R.register(con, version)
    result = R.promote(con, version.model_id, config)
    assert not result["promoted"]
    assert "отложенной" in result["reason"]


def test_rollback_restores_previous_version(registry_db, config):
    con, R = registry_db
    first = _make_version(R, "lightgbm", 10.0)
    R.register(con, first)
    R.promote(con, first.model_id, config)

    second = _make_version(R, "lightgbm", 7.0)
    R.register(con, second)
    R.promote(con, second.model_id, config)

    result = R.rollback(con, reason="качество упало", config=config)

    assert result["rolled_back"]
    assert R.get_production(con)["model_id"] == first.model_id
    stage = con.execute(
        "SELECT stage FROM service.model_registry WHERE model_id = ?", [second.model_id]
    ).fetchone()[0]
    assert stage == "rolled_back"


def test_rollback_without_archive_is_refused(registry_db, config):
    con, R = registry_db
    only = _make_version(R, "lightgbm", 10.0)
    R.register(con, only)
    R.promote(con, only.model_id, config)

    result = R.rollback(con, reason="проверка", config=config)
    assert not result["rolled_back"]
    assert R.get_production(con)["model_id"] == only.model_id


# ===========================================================================
# Правило переобучения
# ===========================================================================

def test_retrain_triggered_by_model_age(config):
    """Старая модель должна отправляться на переобучение по возрасту."""
    from datetime import datetime, timedelta

    from src.models import registry as R
    from src.monitoring import quality as Q
    from src.storage.database import init_database

    init_database(config)
    with session(config) as con:
        con.execute("DELETE FROM service.model_registry")
        con.execute("DELETE FROM service.quality_log")

        version = _make_version(R, "lightgbm", 10.0)
        version.created_at = datetime.now() - timedelta(days=90)
        R.register(con, version)
        R.set_stage(con, version.model_id, "production")

        result = Q.evaluate(con, config, drift_table=pd.DataFrame())

    assert result["retrain_triggered"]
    assert "возраст" in result["reason"]


def test_retrain_triggered_by_drift(config):
    from src.models import registry as R
    from src.monitoring import quality as Q
    from src.storage.database import init_database

    init_database(config)
    with session(config) as con:
        con.execute("DELETE FROM service.model_registry")
        con.execute("DELETE FROM service.quality_log")

        version = _make_version(R, "lightgbm", 10.0)
        R.register(con, version)
        R.set_stage(con, version.model_id, "production")

        drift = pd.DataFrame({
            "feature": [f"f{i}" for i in range(10)],
            "severity": ["alert"] * 6 + ["ok"] * 4,   # 60% > порога 30%
        })
        result = Q.evaluate(con, config, drift_table=drift)

    assert result["retrain_triggered"]
    assert "дрейф" in result["reason"]


def test_no_retrain_when_everything_is_fine(config):
    from src.models import registry as R
    from src.monitoring import quality as Q
    from src.storage.database import init_database

    init_database(config)
    with session(config) as con:
        con.execute("DELETE FROM service.model_registry")
        con.execute("DELETE FROM service.quality_log")

        version = _make_version(R, "lightgbm", 10.0)
        R.register(con, version)
        R.set_stage(con, version.model_id, "production")

        drift = pd.DataFrame({
            "feature": [f"f{i}" for i in range(10)],
            "severity": ["ok"] * 9 + ["warning"],
        })
        result = Q.evaluate(con, config, drift_table=drift)

    assert not result["retrain_triggered"]
