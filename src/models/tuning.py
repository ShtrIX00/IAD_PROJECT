"""Автоматический подбор гиперпараметров и журнал экспериментов.

Каждая проба записывается в журнал вместе с конфигурацией, версией данных
и метриками, поэтому любой результат воспроизводится по идентификатору.
Итоговая модель проверяется на отложенной выборке, которая в подборе
не участвовала.

Подбор ведётся Optuna (TPE). Если библиотека недоступна, система
автоматически переходит на случайный поиск по той же сетке: подбор
не должен падать из-за отсутствия необязательной зависимости.

Ключевое для корректности: каждая конфигурация оценивается по той же
схеме расширяющегося окна, что и в основном обучении, а отложенная
выборка отрезается ДО начала подбора и в нём не участвует. Иначе
итоговая метрика была бы оптимистично смещена — подбор «подсмотрел» бы
ответ на тех же данных, по которым затем оценивается.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from typing import Any, Callable

import duckdb
import numpy as np
import pandas as pd

from src.models import metrics as M
from src.models.estimators import LightGBMModel, RidgeModel
from src.models.train import (
    cross_validate,
    data_version,
    feature_columns,
    load_matrix,
    select_features,
)
from src.models.validation import assert_no_temporal_overlap, folds_from_config, split_holdout
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


# ===========================================================================
# Пространства поиска
# ===========================================================================

def _lightgbm_space(trial) -> dict[str, Any]:
    return {
        "objective": "poisson",
        "verbose": -1,
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 120),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
    }


def _ridge_space(trial) -> dict[str, Any]:
    return {"alpha": trial.suggest_float("alpha", 1e-3, 100.0, log=True)}


SEARCH_SPACES: dict[str, tuple[type, Callable]] = {
    "lightgbm": (LightGBMModel, _lightgbm_space),
    "ridge": (RidgeModel, _ridge_space),
}


# ===========================================================================
# Запасной вариант без Optuna
# ===========================================================================

class _RandomTrial:
    """Минимальная замена optuna.Trial для случайного поиска.

    Повторяет интерфейс suggest_*, поэтому одно и то же описание
    пространства поиска работает в обоих режимах.
    """

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.params: dict[str, Any] = {}

    def suggest_int(self, name, low, high, step=1, log=False):
        if log:
            value = int(round(float(np.exp(self.rng.uniform(np.log(low), np.log(high))))))
        else:
            n = (high - low) // step
            value = int(low + step * self.rng.integers(0, n + 1))
        self.params[name] = value
        return value

    def suggest_float(self, name, low, high, log=False):
        if log:
            value = float(np.exp(self.rng.uniform(np.log(low), np.log(high))))
        else:
            value = float(self.rng.uniform(low, high))
        self.params[name] = value
        return value

    def suggest_categorical(self, name, choices):
        value = choices[int(self.rng.integers(0, len(choices)))]
        self.params[name] = value
        return value


# ===========================================================================
# Подбор
# ===========================================================================

def tune(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    model_names: list[str] | None = None,
    n_trials: int = 20,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Подобрать гиперпараметры и записать каждую пробу в журнал.

    Возвращает лучшую конфигурацию по каждой модели и сводку по всем
    испытаниям.
    """
    cfg = config or load_config()
    model_names = model_names or ["lightgbm"]

    matrix = load_matrix(con, cfg)
    if matrix.empty:
        raise RuntimeError("Витрина признаков пуста — сначала выполните сборку витрины")

    data_hash = data_version(matrix)

    # Отложенная выборка отрезается ДО подбора и в нём не участвует
    development, holdout = split_holdout(matrix, int(cfg.get("validation.holdout_days", 0)))

    all_features = feature_columns(development)
    feature_names, _ = select_features(development, all_features, cfg)

    folds = folds_from_config(development, cfg)
    assert_no_temporal_overlap(folds)

    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        backend = "optuna"
    except ImportError:
        optuna = None
        backend = "random_search"
        log.warning("Optuna не установлена, используется случайный поиск по той же сетке")

    results: dict[str, Any] = {"backend": backend, "data_version": data_hash, "models": {}}

    for name in model_names:
        if name not in SEARCH_SPACES:
            log.warning("Для модели '%s' пространство поиска не описано", name)
            continue
        model_cls, space = SEARCH_SPACES[name]
        log.info("Подбор гиперпараметров: %s, испытаний %d, движок %s",
                 name, n_trials, backend)

        trials_log: list[dict[str, Any]] = []

        def objective(trial) -> float:
            params = space(trial)
            model = model_cls(params=params, seed=cfg.seed)
            model.name = name
            started = time.perf_counter()
            cv_metrics, _ = cross_validate(model, development, folds, feature_names)
            duration = time.perf_counter() - started

            experiment_id = _log_trial(
                con, name, params, data_hash, cv_metrics, cfg.seed, duration, backend
            )
            trials_log.append({
                "experiment_id": experiment_id,
                "params": params,
                "MAE": cv_metrics["MAE"],
                "MAPE": cv_metrics["MAPE"],
                "seconds": round(duration, 1),
            })
            log.info("  проба %2d: MAE %.3f  (%s)", len(trials_log), cv_metrics["MAE"], experiment_id)
            return cv_metrics["MAE"]

        if optuna is not None:
            study = optuna.create_study(
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=cfg.seed),
                study_name=f"{name}-{data_hash}",
            )
            study.optimize(objective, n_trials=n_trials, timeout=timeout_seconds)
            best_params = space(_FrozenTrial(study.best_params))
            best_value = study.best_value
        else:
            rng = np.random.default_rng(cfg.seed)
            scores = []
            for _ in range(n_trials):
                trial = _RandomTrial(rng)
                scores.append((objective(trial), trial.params))
            best_value, raw_best = min(scores, key=lambda kv: kv[0])
            best_params = space(_FrozenTrial(raw_best))

        results["models"][name] = {
            "best_mae": best_value,
            "best_params": best_params,
            "n_trials": len(trials_log),
            "trials": pd.DataFrame(trials_log).sort_values("MAE").reset_index(drop=True),
        }
        log.info("Лучшая конфигурация %s: MAE %.3f", name, best_value)

    return results


class _FrozenTrial:
    """Подставляет уже найденные значения в то же описание пространства.

    Нужно, чтобы получить полный словарь параметров модели (включая
    фиксированные вроде objective), а не только те, что перебирались.
    """

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params

    def suggest_int(self, name, *args, **kwargs):
        return self.params[name]

    def suggest_float(self, name, *args, **kwargs):
        return self.params[name]

    def suggest_categorical(self, name, *args, **kwargs):
        return self.params[name]


def _log_trial(
    con: duckdb.DuckDBPyConnection,
    model_name: str,
    params: dict[str, Any],
    data_hash: str,
    cv: dict[str, float],
    seed: int,
    duration: float,
    backend: str,
) -> str:
    experiment_id = f"tune-{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"
    con.execute(
        """
        INSERT INTO service.experiments
            (experiment_id, created_at, model_name, params, data_version,
             cv_mae, cv_rmse, cv_mape, seed, duration_sec)
        VALUES (?,?,?,?,?,?,?,?,?,?)
        """,
        [experiment_id, datetime.now(), f"{model_name} [{backend}]",
         json.dumps(params, ensure_ascii=False, default=str), data_hash,
         cv.get("MAE"), cv.get("RMSE"), cv.get("MAPE"), seed, round(duration, 2)],
    )
    return experiment_id


# ===========================================================================
# Воспроизведение эксперимента по идентификатору
# ===========================================================================

def reproduce(
    con: duckdb.DuckDBPyConnection,
    experiment_id: str,
    config: Config | None = None,
) -> dict[str, Any]:
    """Воспроизвести эксперимент из журнала.

    По идентификатору поднимается конфигурация, модель переобучается, и
    система сообщает, совпали ли метрики. Совпадение возможно только при
    условии, что версия данных та же и случайное зерно зафиксировано, —
    поэтому обе величины хранятся в журнале.
    """
    cfg = config or load_config()

    row = con.execute(
        "SELECT * FROM service.experiments WHERE experiment_id = ?", [experiment_id]
    ).fetch_df()
    if row.empty:
        raise ValueError(f"Эксперимент {experiment_id} не найден в журнале")
    record = row.iloc[0]

    params = json.loads(record["params"]) if record["params"] else {}
    model_name = str(record["model_name"]).split(" [")[0]
    stored_version = record["data_version"]

    matrix = load_matrix(con, cfg)
    current_version = data_version(matrix)
    version_matches = current_version == stored_version

    if not version_matches:
        log.warning(
            "Версия данных изменилась: в журнале %s, сейчас %s. "
            "Метрики совпадут только частично — это ожидаемо, "
            "данные с тех пор догрузились.",
            stored_version, current_version,
        )

    development, holdout = split_holdout(matrix, int(cfg.get("validation.holdout_days", 0)))
    all_features = feature_columns(development)
    feature_names, _ = select_features(development, all_features, cfg)
    folds = folds_from_config(development, cfg)

    from src.models.estimators import REGISTRY

    model_cls = SEARCH_SPACES.get(model_name, (REGISTRY.get(model_name), None))[0]
    if model_cls is None:
        raise ValueError(f"Модель '{model_name}' неизвестна")

    model = model_cls(params=params, seed=int(record["seed"]))
    model.name = model_name
    cv_metrics, _ = cross_validate(model, development, folds, feature_names)

    stored_mae = float(record["cv_mae"]) if pd.notna(record["cv_mae"]) else None
    delta = None if stored_mae is None else cv_metrics["MAE"] - stored_mae

    result = {
        "experiment_id": experiment_id,
        "model": model_name,
        "params": params,
        "seed": int(record["seed"]),
        "data_version_stored": stored_version,
        "data_version_now": current_version,
        "data_version_matches": version_matches,
        "mae_stored": stored_mae,
        "mae_reproduced": cv_metrics["MAE"],
        "difference": delta,
        "reproduced_exactly": (
            version_matches and delta is not None and abs(delta) < 1e-6
        ),
    }

    if result["reproduced_exactly"]:
        log.info("Эксперимент %s воспроизведён точно: MAE %.6f", experiment_id, cv_metrics["MAE"])
    else:
        log.info(
            "Эксперимент %s: MAE в журнале %.4f, сейчас %.4f (расхождение %+.4f)",
            experiment_id, stored_mae or float("nan"), cv_metrics["MAE"], delta or float("nan"),
        )
    return result


def read_experiments(con: duckdb.DuckDBPyConnection, limit: int = 100) -> pd.DataFrame:
    return con.execute(
        """
        SELECT experiment_id, created_at, model_name, cv_mae, cv_rmse, cv_mape,
               data_version, seed, duration_sec, params
        FROM service.experiments
        ORDER BY cv_mae ASC NULLS LAST
        LIMIT ?
        """,
        [limit],
    ).fetch_df()
