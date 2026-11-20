"""Обучение, сравнение моделей и отбор признаков.

Сюда же вынесен журнал экспериментов: каждая обученная конфигурация
записывается с параметрами, версией данных и метриками, поэтому любой
результат можно воспроизвести по идентификатору эксперимента.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.features.pipeline import MART_TABLE
from src.models import metrics as M
from src.models import registry as R
from src.models.estimators import ForecastModel, build_models
from src.models.validation import (
    Fold,
    assert_no_temporal_overlap,
    folds_from_config,
    split_holdout,
)
from src.storage.database import read_sql
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def load_matrix(con: duckdb.DuckDBPyConnection, config: Config | None = None) -> pd.DataFrame:
    cfg = config or load_config()
    mart = cfg.get("storage.schemas.mart", "mart")
    matrix = read_sql(con, f'SELECT * FROM "{mart}"."{MART_TABLE}"')
    matrix["date"] = pd.to_datetime(matrix["date"])
    return matrix.sort_values(["date", "complaint_group", "borough", "horizon"]).reset_index(drop=True)


def feature_columns(matrix: pd.DataFrame) -> list[str]:
    from src.features.build import NON_FEATURE_COLUMNS

    excluded = set(NON_FEATURE_COLUMNS)
    return [
        c for c in matrix.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(matrix[c])
    ]


def data_version(matrix: pd.DataFrame) -> str:
    """Короткий хеш содержимого витрины.

    Нужен для журнала экспериментов: без фиксации версии данных метрики
    двух запусков несравнимы, и воспроизвести результат невозможно.
    """
    payload = (
        f"{len(matrix)}|{matrix['date'].min()}|{matrix['date'].max()}|"
        f"{sorted(matrix.columns)}|{float(matrix['y'].sum())}"
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


# ===========================================================================
# Кросс-валидация
# ===========================================================================

def cross_validate(
    model: ForecastModel,
    matrix: pd.DataFrame,
    folds: list[Fold],
    feature_names: list[str],
) -> tuple[dict[str, float], pd.DataFrame]:
    """Оценить модель по всем фолдам расширяющегося окна.

    Возвращает усреднённые метрики и покадровые предсказания — последние
    нужны и для сравнения моделей, и для анализа ошибок на дашборде.
    """
    predictions: list[pd.DataFrame] = []

    for fold in folds:
        train = matrix[(matrix["date"] >= fold.train_start) & (matrix["date"] <= fold.train_end)]
        test = matrix[(matrix["date"] >= fold.test_start) & (matrix["date"] <= fold.test_end)]
        train = train[train["y"].notna()]
        test = test[test["y"].notna()]

        if train.empty or test.empty:
            log.warning("%s: пустая выборка, фолд пропущен", fold.describe())
            continue

        t0 = time.perf_counter()
        model.fit(train, feature_names)
        y_pred = model.predict(test)
        elapsed = time.perf_counter() - t0

        chunk = test[["date", "complaint_group", "borough", "horizon", "y"]].copy()
        chunk["y_pred"] = y_pred
        chunk["fold"] = fold.index
        chunk["model"] = model.name
        predictions.append(chunk)

        fold_metrics = M.compute_all(chunk["y"], chunk["y_pred"])
        log.info(
            "  [%s] фолд %d: MAE %.2f, MAPE %.1f%%, обучение %.1f c",
            model.name, fold.index, fold_metrics["MAE"], fold_metrics["MAPE"], elapsed,
        )

    if not predictions:
        return {k: float("nan") for k in ("MAE", "RMSE", "MAPE", "sMAPE", "bias", "n")}, pd.DataFrame()

    all_predictions = pd.concat(predictions, ignore_index=True)
    overall = M.compute_all(all_predictions["y"], all_predictions["y_pred"])
    return overall, all_predictions


# ===========================================================================
# Отбор признаков
# ===========================================================================

def select_features(
    matrix: pd.DataFrame,
    feature_names: list[str],
    config: Config | None = None,
) -> tuple[list[str], pd.DataFrame]:
    """Отбор признаков по важности на последнем обучающем окне.

    Отбор делается строго на обучающих данных, без участия проверочных —
    иначе сам отбор стал бы формой утечки.
    """
    cfg = config or load_config()
    if not cfg.get("features.selection.enabled", True):
        return feature_names, pd.DataFrame()

    top_k = int(cfg.get("features.selection.top_k", 60))
    method = cfg.get("features.selection.method", "permutation")

    train = matrix[matrix["y"].notna()]
    holdout_days = int(cfg.get("validation.holdout_days", 0))
    test_days = int(cfg.get("validation.test_size_days", 28))
    cutoff = train["date"].max() - pd.Timedelta(days=holdout_days + test_days)
    fit_part = train[train["date"] <= cutoff]
    eval_part = train[(train["date"] > cutoff) &
                      (train["date"] <= cutoff + pd.Timedelta(days=test_days))]

    if fit_part.empty or eval_part.empty:
        log.warning("Недостаточно данных для отбора признаков, берём все")
        return feature_names, pd.DataFrame()

    from src.models.estimators import LightGBMModel

    probe = LightGBMModel(
        params={**(cfg.get("models.lightgbm.params", {}) or {}), "n_estimators": 250},
        seed=cfg.seed,
    )
    probe.fit(fit_part, feature_names)

    if method == "permutation":
        from src.explain.importance import permutation_importance_table
        table = permutation_importance_table(
            probe, eval_part, feature_names, n_repeats=3, seed=cfg.seed
        )
        ranking = table.sort_values("importance_mean", ascending=False)
        score_col = "importance_mean"
    else:
        ranking = probe.native_importance()
        score_col = "importance"

    selected = ranking.head(top_k)["feature"].tolist()
    # Признаки, без которых модель теряет смысл, оставляем всегда
    mandatory = [f for f in ("horizon", "group_code", "borough_code") if f in feature_names]
    selected = list(dict.fromkeys(selected + mandatory))

    log.info(
        "Отбор признаков (%s): оставлено %d из %d. Лучшие пять: %s",
        method, len(selected), len(feature_names),
        ", ".join(ranking.head(5)["feature"].tolist()),
    )
    return selected, ranking.assign(selected=ranking["feature"].isin(selected))


# ===========================================================================
# Журнал экспериментов
# ===========================================================================

def log_experiment(
    con: duckdb.DuckDBPyConnection,
    model_name: str,
    params: dict[str, Any],
    data_hash: str,
    cv: dict[str, float],
    seed: int,
    duration: float,
) -> str:
    experiment_id = f"exp-{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"
    con.execute(
        """
        INSERT INTO service.experiments
            (experiment_id, created_at, model_name, params, data_version,
             cv_mae, cv_rmse, cv_mape, seed, duration_sec)
        VALUES (?,?,?,?,?,?,?,?,?,?)
        """,
        [experiment_id, datetime.now(), model_name,
         json.dumps(params, ensure_ascii=False, default=str), data_hash,
         cv.get("MAE"), cv.get("RMSE"), cv.get("MAPE"), seed, round(duration, 2)],
    )
    return experiment_id


# ===========================================================================
# Основной сценарий обучения
# ===========================================================================

def train_all(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    do_feature_selection: bool = True,
    auto_promote: bool = True,
) -> dict[str, Any]:
    """Обучить все включённые модели, сравнить и вывести лучшую в эксплуатацию."""
    cfg = config or load_config()
    matrix = load_matrix(con, cfg)
    if matrix.empty:
        raise RuntimeError("Витрина признаков пуста — сначала выполните сборку витрины")

    all_features = feature_columns(matrix)
    data_hash = data_version(matrix)
    log.info("Витрина: %d строк, %d признаков, версия данных %s",
             len(matrix), len(all_features), data_hash)

    # Отложенная выборка отрезается ДО всего остального и не участвует
    # ни в отборе признаков, ни в кросс-валидации
    development, holdout = split_holdout(matrix, int(cfg.get("validation.holdout_days", 0)))

    feature_names = all_features
    importance_table = pd.DataFrame()
    if do_feature_selection:
        feature_names, importance_table = select_features(development, all_features, cfg)

    folds = folds_from_config(development, cfg)
    assert_no_temporal_overlap(folds)
    if not folds:
        raise RuntimeError("Не удалось построить ни одного фолда валидации")

    models = build_models(cfg)
    results: dict[str, dict[str, Any]] = {}
    all_predictions: list[pd.DataFrame] = []

    for name, model in models.items():
        log.info("Обучение модели: %s (%s)", name, model.model_class)
        t0 = time.perf_counter()
        cv_metrics, predictions = cross_validate(model, development, folds, feature_names)
        duration = time.perf_counter() - t0

        experiment_id = log_experiment(
            con, name, model.params, data_hash, cv_metrics, cfg.seed, duration
        )

        results[name] = {
            "model": model,
            "cv": cv_metrics,
            "predictions": predictions,
            "experiment_id": experiment_id,
            "duration": duration,
        }
        if not predictions.empty:
            all_predictions.append(predictions)

        log.info(
            "%s: MAE %.3f, RMSE %.3f, MAPE %.1f%%, sMAPE %.1f%% (%.0f c)",
            name, cv_metrics["MAE"], cv_metrics["RMSE"],
            cv_metrics["MAPE"], cv_metrics["sMAPE"], duration,
        )

    # --- сравнение с базовой моделью ---------------------------------------
    baseline_name = next(
        (n for n, m in models.items() if m.model_class == "baseline"), None
    )
    baseline_mae = results[baseline_name]["cv"]["MAE"] if baseline_name else float("nan")

    for name, result in results.items():
        result["improvement_pct"] = M.improvement_over_baseline(
            result["cv"]["MAE"], baseline_mae
        )

    # Лучшая модель — не базовая, с минимальным MAE
    candidates = {n: r for n, r in results.items() if models[n].model_class != "baseline"}
    best_name = min(candidates, key=lambda n: candidates[n]["cv"]["MAE"]) if candidates else baseline_name
    best = results[best_name]

    log.info(
        "Лучшая модель: %s, MAE %.3f против %.3f у базовой (прирост %.1f%%)",
        best_name, best["cv"]["MAE"], baseline_mae, best["improvement_pct"],
    )

    # --- финальное обучение на всей истории и проверка на отложенной -------
    final_model = models[best_name]
    train_part = development[development["y"].notna()]
    final_model.fit(train_part, feature_names)

    holdout_metrics: dict[str, float] = {}
    holdout_predictions = pd.DataFrame()
    if not holdout.empty:
        holdout_eval = holdout[holdout["y"].notna()].copy()
        if not holdout_eval.empty:
            holdout_eval["y_pred"] = final_model.predict(holdout_eval)
            holdout_metrics = M.compute_all(holdout_eval["y"], holdout_eval["y_pred"])
            holdout_predictions = holdout_eval[
                ["date", "complaint_group", "borough", "horizon", "y", "y_pred"]
            ]
            log.info(
                "Отложенная выборка: MAE %.3f, MAPE %.1f%% (%d наблюдений)",
                holdout_metrics["MAE"], holdout_metrics["MAPE"], int(holdout_metrics["n"]),
            )

    # --- перевод метрик в понятную пользователю величину -------------------
    brigade = M.to_brigades(best["predictions"], cfg)
    user_text = M.explain_for_user(best["cv"], brigade)
    log.info(user_text)

    # --- регистрация версии ------------------------------------------------
    model_id = R.new_model_id(best_name)
    artifact_path = R.save_artifact(final_model, model_id, cfg)
    version = R.ModelVersion(
        model_id=model_id,
        model_name=best_name,
        model_class=final_model.model_class,
        stage="candidate",
        train_start=train_part["date"].min().date(),
        train_end=train_part["date"].max().date(),
        feature_list=feature_names,
        params=final_model.params,
        cv_metrics=best["cv"],
        holdout_metrics=holdout_metrics,
        baseline_mae=baseline_mae,
        improvement_pct=best["improvement_pct"],
        data_version=data_hash,
        artifact_path=str(artifact_path),
        seed=cfg.seed,
        notes=user_text,
    )
    R.register(con, version)

    promotion = {"promoted": False, "reason": "автовывод отключён"}
    if auto_promote:
        promotion = R.promote(con, model_id, cfg)

    # --- сохранение сравнения моделей и важности признаков -----------------
    comparison = pd.DataFrame([
        {
            "model": name,
            "class": models[name].model_class,
            "MAE": r["cv"]["MAE"],
            "RMSE": r["cv"]["RMSE"],
            "MAPE": r["cv"]["MAPE"],
            "sMAPE": r["cv"]["sMAPE"],
            "bias": r["cv"]["bias"],
            "improvement_vs_baseline_pct": r["improvement_pct"],
            "train_seconds": round(r["duration"], 1),
            "experiment_id": r["experiment_id"],
            "is_best": name == best_name,
        }
        for name, r in results.items()
    ]).sort_values("MAE").reset_index(drop=True)

    from src.storage.database import replace_table
    mart = cfg.get("storage.schemas.mart", "mart")
    replace_table(con, mart, "model_comparison", comparison)

    if all_predictions:
        cv_frame = pd.concat(all_predictions, ignore_index=True)
        replace_table(con, mart, "cv_predictions", cv_frame)
    if not holdout_predictions.empty:
        replace_table(con, mart, "holdout_predictions", holdout_predictions)
    if not importance_table.empty:
        replace_table(con, mart, "feature_selection", importance_table)

    return {
        "best_model": best_name,
        "model_id": model_id,
        "comparison": comparison,
        "cv_metrics": best["cv"],
        "holdout_metrics": holdout_metrics,
        "baseline_mae": baseline_mae,
        "improvement_pct": best["improvement_pct"],
        "brigade": brigade,
        "user_explanation": user_text,
        "promotion": promotion,
        "n_features": len(feature_names),
        "data_version": data_hash,
    }
