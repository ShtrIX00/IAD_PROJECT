"""Календарные признаки.

Праздники США считаются по правилам, без обращения к внешним библиотекам:
календарь должен работать и на исторических, и на будущих датах, не завися
от обновления справочника.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-й указанный день недели месяца (n=-1 — последний)."""
    if n > 0:
        d = date(year, month, 1)
        shift = (weekday - d.weekday()) % 7
        return d + timedelta(days=shift + 7 * (n - 1))
    last_day = (date(year, month % 12 + 1, 1) - timedelta(days=1)) if month < 12 else date(year, 12, 31)
    shift = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=shift)


@lru_cache(maxsize=64)
def us_holidays(year: int) -> frozenset[date]:
    """Федеральные праздники США плюс даты с заметным всплеском обращений."""
    holidays = {
        date(year, 1, 1),                        # New Year's Day
        _nth_weekday(year, 1, 0, 3),             # MLK Day
        _nth_weekday(year, 2, 0, 3),             # Presidents' Day
        _nth_weekday(year, 5, 0, -1),            # Memorial Day
        date(year, 6, 19),                       # Juneteenth
        date(year, 7, 4),                        # Independence Day
        _nth_weekday(year, 9, 0, 1),             # Labor Day
        _nth_weekday(year, 10, 0, 2),            # Columbus Day
        date(year, 11, 11),                      # Veterans Day
        _nth_weekday(year, 11, 3, 4),            # Thanksgiving
        date(year, 12, 25),                      # Christmas
        date(year, 12, 31),                      # New Year's Eve
        date(year, 10, 31),                      # Halloween: всплеск по шуму
    }
    return frozenset(holidays)


def _is_holiday(d: date) -> bool:
    return d in us_holidays(d.year)


def heating_season_day(d: date) -> int:
    """Номер дня в отопительном сезоне Нью-Йорка.

    Сезон закреплён законодательно: 1 октября — 31 мая. Вне сезона — 0.
    Это сильный признак для группы heating: обязанность топить возникает
    по календарю, а не по погоде.
    """
    if d.month >= 10:
        start = date(d.year, 10, 1)
    elif d.month <= 5:
        start = date(d.year - 1, 10, 1)
    else:
        return 0
    return (d - start).days + 1


def build_calendar_features(dates: pd.Series) -> pd.DataFrame:
    """Календарные признаки для набора дат.

    Все они известны заранее на любую будущую дату, поэтому безопасны
    для построения прогноза.
    """
    ts = pd.to_datetime(dates)
    py_dates = [d.date() for d in ts]

    frame = pd.DataFrame(index=dates.index)
    frame["dow"] = ts.dt.dayofweek.to_numpy()
    frame["day_of_month"] = ts.dt.day.to_numpy()
    frame["month"] = ts.dt.month.to_numpy()
    frame["week_of_year"] = ts.dt.isocalendar().week.astype(int).to_numpy()
    frame["day_of_year"] = ts.dt.dayofyear.to_numpy()
    frame["is_weekend"] = (frame["dow"] >= 5).astype(int)
    frame["is_month_start"] = ts.dt.is_month_start.astype(int).to_numpy()
    frame["is_month_end"] = ts.dt.is_month_end.astype(int).to_numpy()

    is_hol = np.array([_is_holiday(d) for d in py_dates], dtype=int)
    frame["is_holiday"] = is_hol
    frame["is_day_before_holiday"] = np.array(
        [_is_holiday(d + timedelta(days=1)) for d in py_dates], dtype=int
    )
    frame["is_day_after_holiday"] = np.array(
        [_is_holiday(d - timedelta(days=1)) for d in py_dates], dtype=int
    )

    frame["heating_season_day"] = np.array([heating_season_day(d) for d in py_dates], dtype=int)
    frame["in_heating_season"] = (frame["heating_season_day"] > 0).astype(int)

    # Гармоники годового цикла: дают модели гладкую сезонность вместо
    # ступенек по номеру месяца
    doy = frame["day_of_year"].to_numpy()
    for k in (1, 2):
        frame[f"year_sin_{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        frame[f"year_cos_{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    dow_arr = frame["dow"].to_numpy()
    frame["week_sin"] = np.sin(2 * np.pi * dow_arr / 7)
    frame["week_cos"] = np.cos(2 * np.pi * dow_arr / 7)

    return frame
