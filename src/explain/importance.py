"""Интерпретируемость моделей.

Модуль решает четыре задачи:
  1. оценка важности признаков тремя независимыми способами;
  2. объяснение отдельного прогноза с указанием вклада каждого признака;
  3. анализ зависимости прогноза от значения отдельного признака;
  4. сопоставление структуры важности признаков между периодами.

Способы оценки важности намеренно разные
по природе:
  * встроенная важность бустинга (gain) — сколько ошибки сняли разбиения
    по признаку при обучении;
  * permutation importance — насколько вырастет ошибка на проверочных
    данных, если значения признака перемешать;
  * средний модуль SHAP — усреднённый вклад признака в отдельные прогнозы.
Первая считается по обучению, вторая и третья — по проверочным данным,
поэтому их совпадение говорит об устойчивости, а расхождение само по себе
содержательно: признак, важный при обучении и бесполезный на проверке,
почти всегда означает переобучение.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models import metrics as M
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


# ===========================================================================
# Способ 1: встроенная важность модели
# ===========================================================================

def native_importance_table(model: Any) -> pd.DataFrame:
    if hasattr(model, "native_importance"):
        table = model.native_importance()
        if not table.empty:
            total = table["importance"].sum()
            table["importance_norm"] = table["importance"] / total if total else 0.0
            table["method"] = "model_gain"
            return table
    # Для линейной модели роль встроенной важности играет модуль коэффициента
    if hasattr(model, "pipeline") and model.pipeline is not None:
        estimator = model.pipeline.named_steps.get("model")
        if estimator is not None and hasattr(estimator, "coef_"):
            coefs = np.abs(np.ravel(estimator.coef_))
            table = pd.DataFrame({"feature": model.feature_names, "importance": coefs})
            total = table["importance"].sum()
            table["importance_norm"] = table["importance"] / total if total else 0.0
            table["method"] = "abs_coefficient"
            return table.sort_values("importance", ascending=False).reset_index(drop=True)
    return pd.DataFrame(columns=["feature", "importance", "importance_norm", "method"])


# ===========================================================================
# Способ 2: permutation importance
# ===========================================================================

def permutation_importance_table(
    model: Any,
    frame: pd.DataFrame,
    feature_names: list[str],
    n_repeats: int = 5,
    seed: int = 42,
    metric: str = "MAE",
    max_rows: int = 40000,
) -> pd.DataFrame:
    """Насколько ухудшится прогноз, если признак испортить.

    Считается на данных, не участвовавших в обучении. Это ключевое отличие
    от встроенной важности: здесь измеряется вклад в реальное качество,
    а не в подгонку обучающей выборки.
    """
    rng = np.random.default_rng(seed)
    work = frame[frame["y"].notna()]
    if len(work) > max_rows:
        work = work.sample(max_rows, random_state=seed)
    if work.empty:
        return pd.DataFrame(columns=["feature", "importance_mean", "importance_std", "method"])

    y_true = work["y"].to_numpy(dtype=float)
    baseline = M.compute_all(y_true, model.predict(work))[metric]

    rows = []
    for feature in feature_names:
        if feature not in work.columns:
            continue
        scores = []
        original = work[feature].to_numpy().copy()
        for _ in range(n_repeats):
            shuffled = work.copy()
            shuffled[feature] = rng.permutation(original)
            scores.append(M.compute_all(y_true, model.predict(shuffled))[metric])
        deltas = np.array(scores) - baseline
        rows.append({
            "feature": feature,
            "importance_mean": float(np.mean(deltas)),
            "importance_std": float(np.std(deltas)),
            "baseline_metric": baseline,
        })

    table = pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    table["method"] = "permutation"
    total = table["importance_mean"].clip(lower=0).sum()
    table["importance_norm"] = table["importance_mean"].clip(lower=0) / total if total else 0.0
    return table


# ===========================================================================
# Способ 3: SHAP
# ===========================================================================

class ShapExplainer:
    """Обёртка над SHAP для древесных моделей.

    Используется и для общей важности (средний модуль вклада), и для
    объяснения отдельного прогноза. Если shap не установлен или модель
    не древесная, объект остаётся неактивным, и система продолжает
    работать на двух других способах, так что важность всегда оценивается
    как минимум двумя независимыми способами.
    """

    def __init__(self, model: Any, background: pd.DataFrame, max_background: int = 2000) -> None:
        self.model = model
        self.feature_names = list(model.feature_names)
        self.explainer = None
        self.available = False

        booster = getattr(model, "model", None)
        if booster is None:
            log.info("SHAP недоступен: модель не древесная")
            return
        try:
            import shap
        except ImportError:
            log.warning("Библиотека shap не установлена, объяснения через SHAP отключены")
            return

        sample = background[self.feature_names]
        if len(sample) > max_background:
            sample = sample.sample(max_background, random_state=42)
        try:
            self.explainer = shap.TreeExplainer(booster)
            self.background = sample
            self.available = True
            log.info("SHAP инициализирован на фоне из %d наблюдений", len(sample))
        except Exception as exc:  # noqa: BLE001
            log.warning("Не удалось инициализировать SHAP: %s", exc)

    def values(self, frame: pd.DataFrame, max_rows: int = 3000) -> np.ndarray | None:
        if not self.available:
            return None
        sample = frame[self.feature_names]
        if len(sample) > max_rows:
            sample = sample.sample(max_rows, random_state=42)
        try:
            return self.explainer.shap_values(sample), sample
        except Exception as exc:  # noqa: BLE001
            log.warning("Расчёт SHAP не удался: %s", exc)
            return None

    def importance_table(self, frame: pd.DataFrame, max_rows: int = 3000) -> pd.DataFrame:
        result = self.values(frame, max_rows)
        if result is None:
            return pd.DataFrame(columns=["feature", "importance_mean", "method"])
        shap_values, _ = result
        mean_abs = np.abs(shap_values).mean(axis=0)
        table = pd.DataFrame({"feature": self.feature_names, "importance_mean": mean_abs})
        table = table.sort_values("importance_mean", ascending=False).reset_index(drop=True)
        table["method"] = "shap"
        total = table["importance_mean"].sum()
        table["importance_norm"] = table["importance_mean"] / total if total else 0.0
        return table

    def explain_single(self, row: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
        """Разложить один прогноз на вклады признаков.

        Отвечает на вопрос «почему именно столько»: для произвольной
        строки видно, какие признаки подняли прогноз, а какие опустили.
        """
        if not self.available:
            return pd.DataFrame()
        features = row[self.feature_names]
        try:
            shap_values = self.explainer.shap_values(features)
            base_value = self.explainer.expected_value
        except Exception as exc:  # noqa: BLE001
            log.warning("SHAP для отдельного наблюдения не посчитан: %s", exc)
            return pd.DataFrame()

        if isinstance(base_value, (list, np.ndarray)):
            base_value = float(np.ravel(base_value)[0])

        contributions = np.ravel(shap_values)[: len(self.feature_names)]
        table = pd.DataFrame({
            "feature": self.feature_names,
            "value": features.iloc[0].to_numpy(),
            "contribution": contributions,
        })
        table["abs_contribution"] = table["contribution"].abs()
        table = table.sort_values("abs_contribution", ascending=False).head(top_n)
        table["base_value"] = base_value
        table["direction"] = np.where(table["contribution"] >= 0, "повышает", "понижает")
        return table.reset_index(drop=True)


# ===========================================================================
# Зависимость прогноза от значения признака
# ===========================================================================

def partial_dependence(
    model: Any,
    frame: pd.DataFrame,
    feature: str,
    grid_size: int = 20,
    max_rows: int = 4000,
    seed: int = 42,
) -> pd.DataFrame:
    """График частичной зависимости (PDP) с индивидуальными кривыми (ICE).

    Признак перебирается по сетке значений, остальные остаются как есть,
    и для каждого значения считается средний прогноз. Так видно форму
    зависимости: например, что обращения по отоплению растут не линейно
    по температуре, а резко ускоряются ниже нуля.
    """
    if feature not in frame.columns:
        return pd.DataFrame()

    work = frame.dropna(subset=[feature])
    if len(work) > max_rows:
        work = work.sample(max_rows, random_state=seed)
    if work.empty:
        return pd.DataFrame()

    values = work[feature].to_numpy(dtype=float)
    unique_values = np.unique(values)
    if len(unique_values) <= grid_size:
        grid = unique_values
    else:
        grid = np.quantile(values, np.linspace(0.02, 0.98, grid_size))
        grid = np.unique(np.round(grid, 4))

    rows = []
    for value in grid:
        probe = work.copy()
        probe[feature] = value
        predictions = model.predict(probe)
        rows.append({
            "feature": feature,
            "value": float(value),
            "mean_prediction": float(np.mean(predictions)),
            "p25": float(np.percentile(predictions, 25)),
            "p75": float(np.percentile(predictions, 75)),
        })
    return pd.DataFrame(rows)


# ===========================================================================
# Сопоставление важности между периодами
# ===========================================================================

def importance_by_period(
    model: Any,
    frame: pd.DataFrame,
    feature_names: list[str],
    periods: list[dict[str, Any]],
    n_repeats: int = 3,
    seed: int = 42,
    top_n: int = 15,
) -> pd.DataFrame:
    """Сравнить структуру важности признаков в разные периоды года.

    Содержательный смысл: зимой прогноз по отоплению держится на
    температуре, летом температура почти ничего не объясняет, и на первый
    план выходят календарь и лаги. Если структура важности резко меняется,
    это аргумент за сезонные модели или за более частое переобучение.
    """
    results = []
    for period in periods:
        name = period.get("name", "период")
        months = period.get("months", [])
        subset = frame[frame["date"].dt.month.isin(months)] if months else frame
        subset = subset[subset["y"].notna()]
        if len(subset) < 200:
            log.warning("Период '%s': мало наблюдений (%d), пропускаем", name, len(subset))
            continue

        table = permutation_importance_table(
            model, subset, feature_names, n_repeats=n_repeats, seed=seed
        )
        table = table.head(top_n).copy()
        table["period"] = name
        table["rank"] = range(1, len(table) + 1)
        results.append(table[["period", "feature", "importance_mean", "importance_norm", "rank"]])

    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True)


def compare_periods_wide(long_table: pd.DataFrame) -> pd.DataFrame:
    """Свести сравнение периодов в таблицу «признак × период» с рангами."""
    if long_table.empty:
        return pd.DataFrame()
    wide = long_table.pivot_table(
        index="feature", columns="period", values="rank", aggfunc="min"
    )
    wide["rank_spread"] = wide.max(axis=1) - wide.min(axis=1)
    return wide.sort_values("rank_spread", ascending=False).reset_index()
