"""Метрики качества и их перевод в понятную пользователю величину.

Пользователь системы — диспетчер, распределяющий бригады, и MAE в
обращениях ему ничего не говорит. Поэтому ошибка
прогноза переводится в число бригад: сколько смен отправлено впустую
или сколько не хватило. Нормы обслуживания (сколько обращений закрывает
одна бригада за смену) заданы в config.yaml -> target.complaint_groups.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import Config, load_config

EPSILON = 1e-9


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE по наблюдениям с ненулевым фактом.

    Нули в целевой переменной здесь неизбежны (в редких парах «группа ×
    район» бывают дни без обращений), а деление на ноль делает MAPE
    бесконечной. Поэтому нули исключаются, и рядом всегда приводится sMAPE,
    у которой этой проблемы нет.
    """
    mask = np.abs(y_true) > EPSILON
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denom > EPSILON
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Систематический сдвиг: положительный — модель занижает прогноз."""
    return float(np.mean(y_true - y_pred))


def compute_all(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {k: float("nan") for k in ("MAE", "RMSE", "MAPE", "sMAPE", "bias", "n")}
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "bias": bias(y_true, y_pred),
        "n": float(len(y_true)),
    }


# ---------------------------------------------------------------------------
# Перевод в бригады
# ---------------------------------------------------------------------------

def to_brigades(
    frame: pd.DataFrame,
    config: Config | None = None,
    y_col: str = "y",
    pred_col: str = "y_pred",
) -> dict[str, float]:
    """Перевести ошибку прогноза в число смен бригад.

    Считаются три величины:
      * brigade_mae — средняя по модулю ошибка планирования, в бригадах
          за сутки по одной паре «группа × район»;
      * wasted_shifts_per_day — переоценка: бригады выехали, работы нет;
      * missing_shifts_per_day — недооценка: работы больше, чем бригад,
          то есть срыв нормативных сроков.
    Разделение важно для пользователя: эти две ошибки стоят по-разному.
    """
    cfg = config or load_config()
    columns = [y_col, pred_col, "complaint_group", "date"]
    if "horizon" in frame.columns:
        columns.append("horizon")
    work = frame[columns].dropna(subset=[y_col, pred_col]).copy()
    if work.empty:
        return {"brigade_mae": float("nan"),
                "wasted_shifts_per_day": float("nan"),
                "missing_shifts_per_day": float("nan")}

    work["brigade_size"] = work["complaint_group"].map(
        lambda g: cfg.brigade_size(g)
    ).astype(float)
    work["brigade_error"] = (work[pred_col] - work[y_col]) / work["brigade_size"]

    # Нормируем на число «плановых дней»: в один день диспетчер пользуется
    # прогнозом одного горизонта, поэтому горизонты нельзя складывать.
    n_horizons = work["horizon"].nunique() if "horizon" in work.columns else 1
    planning_days = max(work["date"].nunique() * n_horizons, 1)

    over = work.loc[work["brigade_error"] > 0, "brigade_error"].sum()
    under = (-work.loc[work["brigade_error"] < 0, "brigade_error"]).sum()

    return {
        "brigade_mae": float(work["brigade_error"].abs().mean()),
        "wasted_shifts_per_day": float(over / planning_days),
        "missing_shifts_per_day": float(under / planning_days),
    }


def explain_for_user(
    metrics: dict[str, float],
    brigade: dict[str, float],
    group_title: str | None = None,
) -> str:
    """Понятная пользователю формулировка качества — для дашборда и консоли."""
    scope = f" по группе «{group_title}»" if group_title else ""
    return (
        f"Средняя ошибка прогноза{scope} составляет {metrics['MAE']:.1f} обращения в сутки "
        f"(MAPE {metrics['MAPE']:.1f}%). В пересчёте на ресурсы это "
        f"{brigade['brigade_mae']:.2f} бригады на пару «группа — район» за сутки: "
        f"в среднем за день {brigade['wasted_shifts_per_day']:.1f} смены планируются с запасом "
        f"и {brigade['missing_shifts_per_day']:.1f} смены не хватает."
    )


def improvement_over_baseline(model_metric: float, baseline_metric: float) -> float:
    """Прирост качества над базовой моделью, в процентах."""
    if baseline_metric is None or baseline_metric <= EPSILON or np.isnan(baseline_metric):
        return float("nan")
    return float((baseline_metric - model_metric) / baseline_metric * 100)
