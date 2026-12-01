"""Запуск всех расчётов интерпретируемости и сохранение результатов.

Результаты складываются в mart-слой, чтобы дашборд их просто читал,
а не пересчитывал SHAP при каждом открытии страницы.
"""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from src.explain.importance import (
    ShapExplainer,
    compare_periods_wide,
    importance_by_period,
    native_importance_table,
    partial_dependence,
    permutation_importance_table,
)
from src.models import registry as R
from src.models.train import feature_columns, load_matrix
from src.models.validation import split_holdout
from src.storage.database import replace_table
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def run_explainability(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    cfg = config or load_config()
    if not cfg.get("explainability.enabled", True):
        return {"skipped": "компонент отключён в конфигурации"}

    production = R.get_production(con)
    if model_id is None:
        if production is None:
            raise RuntimeError("Нет модели в эксплуатации — сначала обучите модель")
        model_id = production["model_id"]

    model = R.load_artifact(model_id, cfg)
    feature_names = list(model.feature_names)

    matrix = load_matrix(con, cfg)
    development, holdout = split_holdout(matrix, int(cfg.get("validation.holdout_days", 0)))
    evaluation = holdout if not holdout.empty else development.tail(20000)
    evaluation = evaluation[evaluation["y"].notna()]

    mart = cfg.get("storage.schemas.mart", "mart")
    summary: dict[str, Any] = {"model_id": model_id, "methods": []}

    # --- способ 1 ---------------------------------------------------------
    native = native_importance_table(model)
    if not native.empty:
        replace_table(con, mart, "importance_native", native)
        summary["methods"].append(native["method"].iloc[0])
        log.info("Встроенная важность: топ-3 — %s",
                 ", ".join(native.head(3)["feature"].tolist()))

    # --- способ 2 ---------------------------------------------------------
    permutation = permutation_importance_table(
        model, evaluation, feature_names, n_repeats=5, seed=cfg.seed
    )
    if not permutation.empty:
        replace_table(con, mart, "importance_permutation", permutation)
        summary["methods"].append("permutation")
        log.info("Permutation importance: топ-3 — %s",
                 ", ".join(permutation.head(3)["feature"].tolist()))

    # --- способ 3 ---------------------------------------------------------
    shap_table = pd.DataFrame()
    explainer = ShapExplainer(model, development[development["y"].notna()])
    if explainer.available:
        shap_table = explainer.importance_table(
            evaluation, max_rows=int(cfg.get("explainability.shap_sample_size", 3000))
        )
        if not shap_table.empty:
            replace_table(con, mart, "importance_shap", shap_table)
            summary["methods"].append("shap")
            log.info("SHAP: топ-3 — %s", ", ".join(shap_table.head(3)["feature"].tolist()))

    # --- согласованность способов -----------------------------------------
    # Сведение трёх независимых оценок в одну таблицу: признак, устойчиво
    # занимающий верхние строки у всех способов, заслуживает доверия.
    pieces = []
    for table, label in (
        (native, "model_gain"),
        (permutation, "permutation"),
        (shap_table, "shap"),
    ):
        if table is None or table.empty:
            continue
        col = "importance_norm" if "importance_norm" in table else "importance"
        pieces.append(table[["feature", col]].rename(columns={col: label}))

    if len(pieces) >= 2:
        consensus = pieces[0]
        for piece in pieces[1:]:
            consensus = consensus.merge(piece, on="feature", how="outer")
        consensus = consensus.fillna(0)
        numeric = [c for c in consensus.columns if c != "feature"]
        consensus["mean_rank"] = consensus[numeric].rank(ascending=False).mean(axis=1)
        consensus = consensus.sort_values("mean_rank").reset_index(drop=True)
        replace_table(con, mart, "importance_consensus", consensus)
        summary["top_features"] = consensus.head(10)["feature"].tolist()

    # --- зависимость прогноза от отдельного признака ----------------------
    # Часть признаков из конфигурации могла не пройти отбор. Вместо того
    # чтобы молча строить меньше графиков, добиваем список самыми важными
    # из тех, что в модели остались.
    pdp_features = [
        f for f in cfg.get("explainability.pdp_features", []) if f in feature_names
    ]
    if len(pdp_features) < 5 and not permutation.empty:
        for feature in permutation["feature"]:
            if len(pdp_features) >= 5:
                break
            if feature not in pdp_features and feature in feature_names:
                pdp_features.append(feature)
    pdp_frames = [
        partial_dependence(model, evaluation, feature, seed=cfg.seed)
        for feature in pdp_features
    ]
    pdp_frames = [f for f in pdp_frames if not f.empty]
    if pdp_frames:
        replace_table(con, mart, "partial_dependence", pd.concat(pdp_frames, ignore_index=True))
        summary["pdp_features"] = pdp_features

    # --- сопоставление периодов -------------------------------------------
    periods = cfg.get("explainability.period_comparison", [])
    period_table = importance_by_period(
        model, development, feature_names, periods, n_repeats=3, seed=cfg.seed
    )
    if not period_table.empty:
        replace_table(con, mart, "importance_by_period", period_table)
        wide = compare_periods_wide(period_table)
        if not wide.empty:
            replace_table(con, mart, "importance_period_diff", wide)
            summary["most_unstable_features"] = wide.head(5)["feature"].tolist()

    log.info("Интерпретируемость: способов оценки важности — %d", len(summary["methods"]))
    return summary


def explain_prediction(
    con: duckdb.DuckDBPyConnection,
    target_date: str,
    complaint_group: str,
    borough: str,
    horizon: int = 1,
    config: Config | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Объяснить один конкретный прогноз.

    Для произвольной тройки «дата — группа — район» возвращает прогноз
    и вклад каждого признака в него.
    """
    cfg = config or load_config()
    production = R.get_production(con)
    if model_id is None:
        if production is None:
            raise RuntimeError("Нет модели в эксплуатации")
        model_id = production["model_id"]

    model = R.load_artifact(model_id, cfg)
    matrix = load_matrix(con, cfg)

    row = matrix[
        (matrix["date"] == pd.Timestamp(target_date))
        & (matrix["complaint_group"] == complaint_group)
        & (matrix["borough"] == borough)
        & (matrix["horizon"] == horizon)
    ]
    if row.empty:
        raise ValueError(
            f"В витрине нет строки: {target_date}, {complaint_group}, {borough}, горизонт {horizon}"
        )

    prediction = float(model.predict(row)[0])
    actual = float(row["y"].iloc[0]) if pd.notna(row["y"].iloc[0]) else None

    explainer = ShapExplainer(model, matrix[matrix["y"].notna()].tail(5000))
    contributions = explainer.explain_single(row)

    return {
        "model_id": model_id,
        "date": str(target_date),
        "complaint_group": complaint_group,
        "borough": borough,
        "horizon": horizon,
        "prediction": prediction,
        "actual": actual,
        "contributions": contributions,
        "base_value": float(contributions["base_value"].iloc[0]) if not contributions.empty else None,
    }
