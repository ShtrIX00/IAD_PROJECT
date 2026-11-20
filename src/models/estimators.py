"""Прогнозные модели.

Четыре модели трёх разных классов плюс базовая. Базовая нужна как точка
отсчёта: без неё непонятно, даёт ли сложная модель хоть что-то.

    SeasonalNaive   — базовая: «столько же, сколько в этот день недели
                      неделю назад». Неожиданно сильна на суточных
                      городских рядах, обыграть её — содержательная задача.
    RidgeModel      — линейная регрессия с регуляризацией.
    LightGBMModel   — градиентный бустинг на деревьях, целевая функция
                      Пуассона: целевая переменная счётная и неотрицательная.
    SarimaxModel    — классический статистический временной ряд с
                      экзогенными переменными (погода).

Все модели реализуют один интерфейс fit/predict, поэтому сравниваются
по единой схеме валидации без исключений для отдельных моделей.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.logging_setup import get_logger

log = get_logger(__name__)

GRAIN = ["complaint_group", "borough"]


class ForecastModel(ABC):
    """Общий интерфейс всех моделей системы."""

    name: str = "model"
    model_class: str = "unknown"
    needs_features: bool = True

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.params = dict(params or {})
        self.seed = seed
        self.feature_names: list[str] = []
        self.fitted = False

    @abstractmethod
    def fit(self, train: pd.DataFrame, feature_names: list[str]) -> ForecastModel: ...

    @abstractmethod
    def predict(self, frame: pd.DataFrame) -> np.ndarray: ...

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "class": self.model_class, "params": self.params}


# ===========================================================================
# Базовая модель
# ===========================================================================

class SeasonalNaive(ForecastModel):
    """Сезонно-наивный прогноз.

    Прогноз на дату T равен факту на дату T - 7. Для горизонта h ровно
    это значение уже лежит в признаке lag_k, где k подобрано так, чтобы
    отсчёт шёл от момента прогноза.

    Если точного лага нет (например, горизонт 3, а недельный лаг от момента
    прогноза попадает между днями), берётся ближайшее доступное значение
    того же дня недели, а при его отсутствии — среднее за неделю.
    """

    name = "seasonal_naive"
    model_class = "baseline"
    needs_features = False

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.season = int(self.params.get("season_length", 7))
        self.global_mean_: float = 0.0

    def fit(self, train: pd.DataFrame, feature_names: list[str]) -> SeasonalNaive:
        self.feature_names = feature_names
        self.global_mean_ = float(train["y"].mean()) if not train.empty else 0.0
        self.fitted = True
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        n = len(frame)
        prediction = np.full(n, np.nan)

        horizon = frame["horizon"].to_numpy() if "horizon" in frame else np.ones(n, dtype=int)

        # Для горизонта h момент прогноза отстоит на h дней. Чтобы попасть
        # в тот же день недели, нужен лаг, кратный длине сезона.
        for h in np.unique(horizon):
            mask = horizon == h
            # Сколько дней назад от origin лежит ближайший тот же день недели
            back = int(self.season * int(np.ceil(h / self.season)) - h)
            lag_col = f"lag_{back + 1}"
            if lag_col in frame.columns:
                prediction[mask] = frame.loc[mask, lag_col].to_numpy()
            elif "roll_mean_7" in frame.columns:
                prediction[mask] = frame.loc[mask, "roll_mean_7"].to_numpy()

        if "roll_mean_7" in frame.columns:
            fallback = frame["roll_mean_7"].to_numpy()
            prediction = np.where(np.isnan(prediction), fallback, prediction)
        prediction = np.where(np.isnan(prediction), self.global_mean_, prediction)
        return np.clip(prediction, 0, None)


# ===========================================================================
# Линейная модель
# ===========================================================================

class RidgeModel(ForecastModel):
    """Гребневая регрессия на полном наборе признаков.

    Масштабирование обязательно: признаки различаются на порядки
    (число обращений против синусов годового цикла). Пропуски заполняются
    медианой обучающей выборки — не нулём, потому что ноль для лагов
    означал бы «обращений не было», а это другое утверждение.
    """

    name = "ridge"
    model_class = "linear"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.pipeline: Pipeline | None = None

    def fit(self, train: pd.DataFrame, feature_names: list[str]) -> RidgeModel:
        self.feature_names = feature_names
        self.pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=float(self.params.get("alpha", 1.0)), random_state=self.seed)),
        ])
        X = train[feature_names].to_numpy(dtype=float)
        y = train["y"].to_numpy(dtype=float)
        self.pipeline.fit(X, y)
        self.fitted = True
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Модель не обучена")
        X = frame[self.feature_names].to_numpy(dtype=float)
        return np.clip(self.pipeline.predict(X), 0, None)


# ===========================================================================
# Градиентный бустинг
# ===========================================================================

class LightGBMModel(ForecastModel):
    """LightGBM с пуассоновской целевой функцией.

    Выбор objective=poisson не косметический: целевая переменная — счёт
    событий, она неотрицательна, а её дисперсия растёт вместе со средним.
    Квадратичная ошибка в такой ситуации систематически переоценивает
    редкие пары «группа × район» и недооценивает частые.
    """

    name = "lightgbm"
    model_class = "gradient_boosting"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model = None

    def fit(self, train: pd.DataFrame, feature_names: list[str]) -> LightGBMModel:
        import lightgbm as lgb

        self.feature_names = feature_names
        params = {**self.params}
        params.setdefault("objective", "poisson")
        params.setdefault("verbose", -1)
        params["random_state"] = self.seed
        params["n_jobs"] = params.get("n_jobs", -1)

        self.model = lgb.LGBMRegressor(**params)
        X = train[feature_names]
        y = train["y"].to_numpy(dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X, y)
        self.fitted = True
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Модель не обучена")
        return np.clip(self.model.predict(frame[self.feature_names]), 0, None)

    def native_importance(self) -> pd.DataFrame:
        """Встроенная важность признаков — первый из двух независимых способов."""
        if self.model is None:
            return pd.DataFrame()
        return (
            pd.DataFrame({
                "feature": self.feature_names,
                "importance": self.model.booster_.feature_importance(importance_type="gain"),
            })
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )


# ===========================================================================
# Статистическая модель временного ряда
# ===========================================================================

class SarimaxModel(ForecastModel):
    """SARIMAX с недельной сезонностью и погодой как экзогенной переменной.

    Обучается отдельная модель на каждую пару «группа × район»: это разные
    процессы с разной динамикой, общая модель для них бессмысленна.
    Класс принципиально иной, чем у бустинга: здесь структура ряда задаётся
    явно, а не выучивается из признаков.
    """

    name = "sarimax"
    model_class = "statistical"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.order = tuple(self.params.get("order", (2, 0, 1)))
        self.seasonal_order = tuple(self.params.get("seasonal_order", (1, 0, 1, 7)))
        self.exog_names = list(self.params.get("exog", []))
        self.models_: dict[tuple[str, str], Any] = {}
        self.fallback_: dict[tuple[str, str], float] = {}

    def fit(self, train: pd.DataFrame, feature_names: list[str]) -> SarimaxModel:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        self.feature_names = feature_names
        exog = [c for c in self.exog_names if c in train.columns]

        # Обучаемся на горизонте 1: ряд один и тот же, дублировать его
        # по всем горизонтам смысла нет
        base = train[train["horizon"] == train["horizon"].min()] if "horizon" in train else train

        for key, chunk in base.groupby(GRAIN, observed=True):
            series = chunk.sort_values("date")
            y = series["y"].to_numpy(dtype=float)
            self.fallback_[key] = float(np.mean(y)) if len(y) else 0.0
            if len(y) < 60:
                continue
            X = series[exog].ffill().bfill().to_numpy(dtype=float) if exog else None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = SARIMAX(
                        y, exog=X,
                        order=self.order, seasonal_order=self.seasonal_order,
                        enforce_stationarity=False, enforce_invertibility=False,
                    ).fit(disp=False, maxiter=60)
                self.models_[key] = (model, exog, len(y))
            except Exception as exc:  # noqa: BLE001 — модель может не сойтись
                log.warning("SARIMAX не сошёлся для %s: %s", key, exc)

        self.fitted = True
        log.info("SARIMAX: обучено %d моделей из %d рядов", len(self.models_), base.groupby(GRAIN, observed=True).ngroups)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        prediction = np.full(len(frame), np.nan)

        for key, chunk in frame.groupby(GRAIN, observed=True):
            idx = chunk.index
            positions = frame.index.get_indexer(idx)

            if key not in self.models_:
                prediction[positions] = self.fallback_.get(key, 0.0)
                continue

            model, exog, _ = self.models_[key]
            ordered = chunk.sort_values(["date", "horizon"])
            steps = len(ordered)
            X = ordered[exog].ffill().bfill().to_numpy(dtype=float) if exog else None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    forecast = model.forecast(steps=steps, exog=X)
                values = np.asarray(forecast, dtype=float)
            except Exception:  # noqa: BLE001
                values = np.full(steps, self.fallback_.get(key, 0.0))

            ordered_positions = frame.index.get_indexer(ordered.index)
            prediction[ordered_positions] = values

        prediction = np.where(np.isnan(prediction), 0.0, prediction)
        return np.clip(prediction, 0, None)


# ===========================================================================
# Фабрика
# ===========================================================================

REGISTRY: dict[str, type[ForecastModel]] = {
    "baseline_seasonal_naive": SeasonalNaive,
    "ridge": RidgeModel,
    "lightgbm": LightGBMModel,
    "sarimax": SarimaxModel,
}


def build_models(config, enabled_only: bool = True) -> dict[str, ForecastModel]:
    """Создать модели по описанию из config.yaml."""
    specs = config.get("models", {}) or {}
    models: dict[str, ForecastModel] = {}

    for key, spec in specs.items():
        if enabled_only and not spec.get("enabled", True):
            continue
        cls = REGISTRY.get(key)
        if cls is None:
            log.warning("Модель '%s' описана в конфиге, но не реализована", key)
            continue
        instance = cls(params=spec.get("params", {}), seed=config.seed)
        instance.name = key
        models[key] = instance

    if not models:
        raise RuntimeError("В конфигурации не включена ни одна модель")
    return models
