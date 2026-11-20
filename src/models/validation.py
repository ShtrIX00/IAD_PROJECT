"""Схема валидации с учётом временного порядка наблюдений.

Разбиение на обучающую и проверочную части учитывает временной порядок
наблюдений, случайное зерно зафиксировано в конфигурации.

Реализовано расширяющееся окно (expanding window). Случайное перемешивание
здесь недопустимо: оно позволило бы модели обучаться на будущем и
предсказывать прошлое, и оценка качества стала бы фикцией.

Дополнительно поддерживается зазор (gap) между обучением и проверкой —
он нужен, когда признаки строятся по окну, захватывающему несколько дней:
без зазора последние дни обучения и первые дни проверки делили бы общее
окно, и это была бы форма утечки.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class Fold:
    index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def describe(self) -> str:
        return (
            f"фолд {self.index}: обучение {self.train_start.date()}..{self.train_end.date()}, "
            f"проверка {self.test_start.date()}..{self.test_end.date()}"
        )


def make_expanding_folds(
    dates: pd.Series,
    n_splits: int = 5,
    test_size_days: int = 28,
    gap_days: int = 0,
    holdout_days: int = 0,
) -> list[Fold]:
    """Построить фолды расширяющегося окна.

    holdout_days отрезается с конца и не участвует ни в одном фолде:
    это отложенная выборка для финальной проверки модели, отобранной
    по результатам кросс-валидации.
    """
    unique = pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))
    if len(unique) == 0:
        return []

    last_available = unique.max() - pd.Timedelta(days=holdout_days)
    first = unique.min()

    folds: list[Fold] = []
    for i in range(n_splits):
        # Фолды идут от самого позднего к самому раннему, затем разворачиваются
        offset = (n_splits - 1 - i) * test_size_days
        test_end = last_available - pd.Timedelta(days=offset)
        test_start = test_end - pd.Timedelta(days=test_size_days - 1)
        train_end = test_start - pd.Timedelta(days=gap_days + 1)

        if train_end <= first:
            log.warning("Фолд %d пропущен: не хватает истории для обучения", i + 1)
            continue

        folds.append(Fold(
            index=len(folds) + 1,
            train_start=first,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
        ))

    for fold in folds:
        log.info("  %s", fold.describe())
    return folds


def split_holdout(
    matrix: pd.DataFrame, holdout_days: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Отрезать отложенную выборку с конца истории."""
    if holdout_days <= 0 or matrix.empty:
        return matrix, matrix.iloc[0:0]
    cutoff = matrix["date"].max() - pd.Timedelta(days=holdout_days)
    development = matrix[matrix["date"] <= cutoff].copy()
    holdout = matrix[matrix["date"] > cutoff].copy()
    log.info(
        "Отложенная выборка: %d строк с %s по %s (в подборе не участвует)",
        len(holdout),
        holdout["date"].min().date() if not holdout.empty else "-",
        holdout["date"].max().date() if not holdout.empty else "-",
    )
    return development, holdout


def folds_from_config(matrix: pd.DataFrame, config: Config | None = None) -> list[Fold]:
    cfg = config or load_config()
    return make_expanding_folds(
        matrix["date"],
        n_splits=int(cfg.get("validation.n_splits", 5)),
        test_size_days=int(cfg.get("validation.test_size_days", 28)),
        gap_days=int(cfg.get("validation.gap_days", 0)),
        holdout_days=int(cfg.get("validation.holdout_days", 0)),
    )


def assert_no_temporal_overlap(folds: list[Fold]) -> None:
    """Проверить, что обучение всегда строго раньше проверки.

    Простая, но важная страховка: при правке параметров валидации легко
    получить пересечение периодов и не заметить этого.
    """
    for fold in folds:
        if fold.train_end >= fold.test_start:
            raise AssertionError(
                f"{fold.describe()}: обучающая часть пересекается с проверочной"
            )
