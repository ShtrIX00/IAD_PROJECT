"""Тесты автоматического подбора, журнала экспериментов и посегментного дрейфа."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.storage.database import session


# ===========================================================================
# Посегментный дрейф
# ===========================================================================

def _segment_frame(alert_segment: str, alert_share: float) -> pd.DataFrame:
    """Синтетический результат посегментной проверки."""
    rows = []
    for segment in ("heating", "noise", "parking"):
        n_alert = int(10 * alert_share) if segment == alert_segment else 0
        for i in range(10):
            rows.append({
                "feature": f"f{i}",
                "segment": segment,
                "psi": 0.4 if i < n_alert else 0.01,
                "severity": "alert" if i < n_alert else "ok",
            })
    return pd.DataFrame(rows)


def test_worst_segment_is_identified():
    from src.monitoring.drift import worst_segment_share

    table = _segment_frame("heating", 0.6)
    segment, share = worst_segment_share(table)

    assert segment == "heating"
    assert share == pytest.approx(0.6)


def test_local_drift_is_invisible_in_pooled_data():
    """Демонстрация причины, по которой нужна посегментная проверка.

    Сдвиг в одной категории из шести размывается на объединённом
    распределении и не достигает порога PSI.
    """
    from src.monitoring.drift import population_stability_index

    rng = np.random.default_rng(0)
    reference = rng.normal(50, 10, 6000)

    # Сдвиг затрагивает только шестую часть наблюдений
    current = reference.copy()
    affected = slice(0, 1000)
    current[affected] = current[affected] * 1.8

    pooled_psi = population_stability_index(reference, current)
    segment_psi = population_stability_index(
        reference[affected], current[affected]
    )

    assert pooled_psi < 0.25, "на объединённых данных сдвиг не должен достигать порога"
    assert segment_psi > 0.25, "в затронутом сегменте сдвиг обязан быть виден"


def test_segment_drift_triggers_retrain(config):
    """Дрейф в одной категории — достаточная причина для переобучения."""
    from src.models import registry as R
    from src.monitoring import quality as Q
    from src.storage.database import init_database

    init_database(config)
    with session(config) as con:
        con.execute("DELETE FROM service.model_registry")
        con.execute("DELETE FROM service.quality_log")

        version = R.ModelVersion(
            model_id=R.new_model_id("lightgbm"),
            model_name="lightgbm", model_class="gradient_boosting",
            cv_metrics={"MAE": 10.0}, holdout_metrics={"MAE": 11.0},
            feature_list=["a"],
        )
        R.register(con, version)
        R.set_stage(con, version.model_id, "production")

        quiet = pd.DataFrame({
            "feature": [f"f{i}" for i in range(10)],
            "severity": ["ok"] * 10,
        })
        result = Q.evaluate(
            con, config,
            drift_table=quiet,
            segment_drift=_segment_frame("heating", 0.6),
        )

    assert result["retrain_triggered"]
    assert "heating" in result["reason"]


def test_quiet_segments_do_not_trigger_retrain(config):
    from src.models import registry as R
    from src.monitoring import quality as Q
    from src.storage.database import init_database

    init_database(config)
    with session(config) as con:
        con.execute("DELETE FROM service.model_registry")
        con.execute("DELETE FROM service.quality_log")

        version = R.ModelVersion(
            model_id=R.new_model_id("lightgbm"),
            model_name="lightgbm", model_class="gradient_boosting",
            cv_metrics={"MAE": 10.0}, holdout_metrics={"MAE": 11.0},
            feature_list=["a"],
        )
        R.register(con, version)
        R.set_stage(con, version.model_id, "production")

        result = Q.evaluate(
            con, config,
            drift_table=pd.DataFrame({"feature": ["f"], "severity": ["ok"]}),
            segment_drift=_segment_frame("heating", 0.0),
        )

    assert not result["retrain_triggered"]


# ===========================================================================
# Журнал экспериментов и подбор
# ===========================================================================

def test_data_version_changes_with_data(populated_db):
    """Хеш витрины обязан меняться вместе с её содержимым."""
    from src.models.train import data_version, load_matrix

    with session(populated_db) as con:
        matrix = load_matrix(con, populated_db)

    first = data_version(matrix)
    assert first == data_version(matrix), "хеш нестабилен на тех же данных"

    changed = matrix.copy()
    changed.loc[changed.index[0], "y"] = float(changed["y"].iloc[0]) + 1
    assert data_version(changed) != first, "хеш не изменился при изменении данных"


def test_experiment_is_logged_with_data_version(populated_db):
    from src.models.train import log_experiment

    with session(populated_db) as con:
        con.execute("DELETE FROM service.experiments")
        experiment_id = log_experiment(
            con, "lightgbm", {"n_estimators": 100}, "abc123",
            {"MAE": 12.5, "RMSE": 20.0, "MAPE": 30.0}, seed=42, duration=1.5,
        )
        row = con.execute(
            "SELECT * FROM service.experiments WHERE experiment_id = ?", [experiment_id]
        ).fetch_df().iloc[0]

    assert row["data_version"] == "abc123"
    assert row["seed"] == 42
    assert json.loads(row["params"])["n_estimators"] == 100
    assert row["cv_mae"] == pytest.approx(12.5)


def test_random_trial_respects_bounds():
    """Запасной поиск без Optuna должен держаться границ пространства."""
    from src.models.tuning import _RandomTrial

    rng = np.random.default_rng(0)
    for _ in range(50):
        trial = _RandomTrial(rng)
        n = trial.suggest_int("n_estimators", 200, 1200, step=100)
        lr = trial.suggest_float("learning_rate", 0.01, 0.15, log=True)
        leaves = trial.suggest_int("num_leaves", 15, 127, log=True)

        assert 200 <= n <= 1200 and n % 100 == 0
        assert 0.01 <= lr <= 0.15
        assert 15 <= leaves <= 127


def test_frozen_trial_restores_full_param_set():
    """Воспроизведение должно давать полный набор параметров модели."""
    from src.models.tuning import _FrozenTrial, _lightgbm_space

    stored = {
        "n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31,
        "min_child_samples": 30, "subsample": 0.9, "colsample_bytree": 0.8,
        "reg_lambda": 1.0, "reg_alpha": 0.1,
    }
    params = _lightgbm_space(_FrozenTrial(stored))

    # Перебиравшиеся параметры восстановлены как есть
    for key, value in stored.items():
        assert params[key] == value
    # Фиксированные добавлены
    assert params["objective"] == "poisson"


def test_tuning_logs_every_trial(populated_db):
    """Каждое испытание обязано попадать в журнал экспериментов."""
    from src.models.tuning import tune

    with session(populated_db) as con:
        con.execute("DELETE FROM service.experiments")
        result = tune(con, populated_db, model_names=["ridge"], n_trials=3)
        logged = con.execute("SELECT count(*) FROM service.experiments").fetchone()[0]

    assert logged == 3, f"в журнале {logged} записей вместо 3"
    assert result["models"]["ridge"]["n_trials"] == 3
    assert np.isfinite(result["models"]["ridge"]["best_mae"])


def test_holdout_is_excluded_from_tuning(populated_db):
    """Отложенная выборка не должна попадать ни в один фолд подбора."""
    from src.models.train import load_matrix
    from src.models.validation import folds_from_config, split_holdout

    with session(populated_db) as con:
        matrix = load_matrix(con, populated_db)

    holdout_days = int(populated_db.get("validation.holdout_days", 0))
    development, holdout = split_holdout(matrix, holdout_days)
    folds = folds_from_config(development, populated_db)

    if holdout.empty:
        pytest.skip("отложенная выборка не настроена")

    boundary = holdout["date"].min()
    for fold in folds:
        assert fold.test_end < boundary, f"{fold.describe()} заходит в отложенную выборку"


# ===========================================================================
# Ключ таблицы прогнозов
# ===========================================================================

def test_predictions_keep_all_horizons(populated_db):
    """Горизонт входит в ключ: прогнозы на одну дату не затирают друг друга."""
    from datetime import datetime

    from src.models.predict import save_predictions

    frame = pd.DataFrame({
        "date": pd.to_datetime(["2026-06-01"] * 3),
        "complaint_group": ["heating"] * 3,
        "borough": ["BRONX"] * 3,
        "horizon": [1, 3, 7],
        "y_pred": [10.0, 12.0, 15.0],
        "model_id": ["m1"] * 3,
        "model_name": ["lightgbm"] * 3,
        "generated_at": [datetime.now()] * 3,
    })

    with session(populated_db) as con:
        con.execute("DELETE FROM mart.predictions")
        save_predictions(con, frame, populated_db)
        save_predictions(con, frame, populated_db)   # повтор не должен дублировать
        stored = con.execute("SELECT * FROM mart.predictions").fetch_df()

    assert len(stored) == 3, "горизонты затёрли друг друга или задублировались"
    assert set(stored["horizon"]) == {1, 3, 7}
