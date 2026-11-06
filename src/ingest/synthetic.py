"""Генератор синтетических данных.

Нужен для двух сценариев:
  1. Полный прогон системы без доступа к сети — тесты, демонстрация.
  2. Управляемое внесение сдвига распределения, чтобы показать срабатывание
     детектора дрейфа и правила переобучения.

Методичка (п.5) допускает синтетические данные наравне с открытыми.

Генератор воспроизводит структуру, которая есть в реальных данных 311:
  * годовая сезонность (отопление зимой, шум летом);
  * недельная сезонность (шум в выходные, строительные жалобы в будни);
  * реакция на погоду с лагом (похолодание -> отопление на следующий день);
  * праздничные всплески;
  * свободный текст в descriptor;
  * жизненный цикл заявки с closed_date и resolution_description,
    то есть поля, которые нельзя использовать как признаки.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

# Шаблоны текстов, по одному набору на группу: нужны, чтобы векторизация
# текста работала на осмысленном материале, а не на случайном шуме.
DESCRIPTOR_TEMPLATES = {
    "heating": [
        "ENTIRE BUILDING", "APARTMENT ONLY", "NO HOT WATER",
        "RADIATOR COLD ALL DAY", "BOILER NOT WORKING", "INADEQUATE HEAT",
    ],
    "noise": [
        "LOUD MUSIC/PARTY", "BANGING/POUNDING", "CAR/TRUCK HORN",
        "CONSTRUCTION AFTER HOURS", "BARKING DOG", "LOUD TALKING",
    ],
    "street_condition": [
        "POTHOLE", "CRACKED PAVEMENT", "STREET LIGHT OUT",
        "FAILED STREET REPAIR", "MANHOLE COVER LOOSE", "BLOCKED SIDEWALK",
    ],
    "water_leak": [
        "LEAK FROM CEILING", "WATER MAIN BREAK", "SLOW LEAK IN BASEMENT",
        "CATCH BASIN CLOGGED", "SEWER BACKUP", "PIPE BURST",
    ],
    "sanitation": [
        "GARBAGE NOT COLLECTED", "RODENT SIGHTING", "DIRTY SIDEWALK",
        "OVERFLOWING LITTER BASKET", "MOLD IN APARTMENT", "ILLEGAL DUMPING",
    ],
    "parking": [
        "BLOCKED HYDRANT", "DOUBLE PARKED", "ABANDONED VEHICLE",
        "PARKED ON SIDEWALK", "NO PARKING ZONE", "EXPIRED PLATES",
    ],
}

RESOLUTIONS = [
    "The Department of Housing Preservation and Development inspected the condition.",
    "The Police Department responded and took action to fix the condition.",
    "The Department of Transportation completed the repair.",
    "This service request was closed because the condition was not found.",
]

COMPLAINT_TYPE_BY_GROUP = {
    "heating": "HEAT/HOT WATER",
    "noise": "NOISE - RESIDENTIAL",
    "street_condition": "STREET CONDITION",
    "water_leak": "WATER SYSTEM",
    "sanitation": "UNSANITARY CONDITION",
    "parking": "ILLEGAL PARKING",
}

AGENCY_BY_GROUP = {
    "heating": ("HPD", "Department of Housing Preservation and Development"),
    "noise": ("NYPD", "New York City Police Department"),
    "street_condition": ("DOT", "Department of Transportation"),
    "water_leak": ("DEP", "Department of Environmental Protection"),
    "sanitation": ("DSNY", "Department of Sanitation"),
    "parking": ("NYPD", "New York City Police Department"),
}

# Относительный масштаб потока обращений по районам
BOROUGH_SCALE = {
    "BRONX": 1.00,
    "BROOKLYN": 1.35,
    "MANHATTAN": 0.95,
    "QUEENS": 1.10,
    "STATEN ISLAND": 0.35,
}

BOROUGH_CENTER = {
    "BRONX": (40.8448, -73.8648),
    "BROOKLYN": (40.6782, -73.9442),
    "MANHATTAN": (40.7831, -73.9712),
    "QUEENS": (40.7282, -73.7949),
    "STATEN ISLAND": (40.5795, -74.1502),
}

US_HOLIDAYS_MMDD = {(1, 1), (7, 4), (12, 25), (12, 31), (11, 11), (2, 14)}


# --------------------------------------------------------------------------
# Погода
# --------------------------------------------------------------------------

def generate_weather(
    start: date,
    end: date,
    boroughs: list[str],
    rng: np.random.Generator,
    forecast_days: int = 7,
) -> pd.DataFrame:
    """Суточная погода с годовым ходом температуры и осадками."""
    days = pd.date_range(start, end, freq="D")
    rows = []

    # Общий для города погодный «фон», чтобы районы коррелировали между собой
    n = len(days)
    doy = np.array([d.timetuple().tm_yday for d in days])
    seasonal = 13.0 - 14.0 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    # Красный шум: погода имеет память
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.75 * noise[i - 1] + rng.normal(0, 3.0)
    city_temp = seasonal + noise

    for borough in boroughs:
        offset = {"MANHATTAN": 0.8, "BRONX": -0.4, "STATEN ISLAND": -0.6}.get(borough, 0.0)
        temp_mean = city_temp + offset + rng.normal(0, 0.6, n)
        swing = rng.uniform(4.0, 9.0, n)
        temp_max = temp_mean + swing / 2
        temp_min = temp_mean - swing / 2
        wind = np.clip(rng.gamma(2.0, 6.0, n), 0, 90)
        feels_like = temp_min - 0.25 * np.sqrt(np.maximum(wind, 0))

        wet = rng.random(n) < 0.32
        precipitation = np.where(wet, rng.gamma(1.6, 5.0, n), 0.0)
        snow = np.where(temp_mean < 1.0, precipitation * rng.uniform(0.5, 0.9, n), 0.0)
        rain = precipitation - snow

        rows.append(pd.DataFrame({
            "date": [d.date() for d in days],
            "borough": borough,
            "temp_max": np.round(temp_max, 1),
            "temp_min": np.round(temp_min, 1),
            "temp_mean": np.round(temp_mean, 1),
            "feels_like_min": np.round(feels_like, 1),
            "precipitation_sum": np.round(precipitation, 1),
            "rain_sum": np.round(rain, 1),
            "snowfall_sum": np.round(snow, 1),
            "wind_max": np.round(wind, 1),
            "wind_gust_max": np.round(wind * rng.uniform(1.2, 1.7, n), 1),
        }))

    frame = pd.concat(rows, ignore_index=True)
    today = date.today()
    frame["observation_kind"] = np.where(
        frame["date"].map(lambda d: d <= today), "actual", "forecast"
    )
    frame["_ingested_at"] = datetime.now()
    return frame


# --------------------------------------------------------------------------
# Обращения
# --------------------------------------------------------------------------

def _intensity(
    group: str,
    day: pd.Timestamp,
    borough: str,
    weather_row: pd.Series,
    prev_weather: pd.Series | None,
) -> float:
    """Ожидаемое число обращений за сутки.

    Структура намеренно повторяет то, что видно в реальных данных:
    базовый уровень, годовая и недельная сезонность, погодный отклик с лагом,
    праздничный эффект.
    """
    doy = day.timetuple().tm_yday
    dow = day.dayofweek
    temp = float(weather_row["temp_mean"])
    prev_temp = float(prev_weather["temp_mean"]) if prev_weather is not None else temp
    delta = temp - prev_temp
    precip = float(weather_row["precipitation_sum"])
    snow = float(weather_row["snowfall_sum"])

    base = {
        "heating": 42.0, "noise": 95.0, "street_condition": 28.0,
        "water_leak": 18.0, "sanitation": 48.0, "parking": 70.0,
    }[group]

    factor = 1.0

    if group == "heating":
        # Отопительный сезон: 1 октября — 31 мая
        in_season = day.month >= 10 or day.month <= 5
        factor *= 2.4 if in_season else 0.12
        # Чем холоднее, тем больше жалоб; резкое похолодание даёт скачок
        factor *= np.exp(-0.085 * (temp - 6.0))
        if delta < -5:
            factor *= 1.0 + 0.11 * abs(delta)
        factor *= 1.0 - 0.12 * (dow >= 5)

    elif group == "noise":
        factor *= 1.0 + 0.55 * np.sin(2 * np.pi * (doy - 110) / 365.25)
        factor *= {0: 0.85, 1: 0.84, 2: 0.86, 3: 0.95, 4: 1.30, 5: 1.55, 6: 1.15}[dow]
        factor *= 1.0 + 0.020 * max(temp - 18.0, 0.0)   # жара гонит людей на улицу
        factor *= 1.0 - 0.015 * min(precip, 20.0)        # дождь, наоборот, разгоняет

    elif group == "street_condition":
        # Ямы появляются после циклов замерзания-оттаивания
        freeze_thaw = (float(weather_row["temp_min"]) < 0) and (float(weather_row["temp_max"]) > 2)
        factor *= 1.35 if freeze_thaw else 1.0
        factor *= 1.0 + 0.03 * snow
        factor *= 1.0 - 0.30 * (dow >= 5)

    elif group == "water_leak":
        factor *= 1.0 + 0.045 * min(precip, 40.0)
        factor *= 1.0 + 0.5 * (temp < -3)                # разрывы труб в мороз
        factor *= 1.0 - 0.15 * (dow >= 5)

    elif group == "sanitation":
        factor *= 1.0 + 0.30 * np.sin(2 * np.pi * (doy - 120) / 365.25)
        factor *= {0: 1.25, 1: 1.05, 2: 1.0, 3: 1.0, 4: 1.05, 5: 0.75, 6: 0.70}[dow]
        factor *= 1.0 + 0.012 * max(temp - 20.0, 0.0)

    elif group == "parking":
        factor *= {0: 1.1, 1: 1.1, 2: 1.1, 3: 1.1, 4: 1.15, 5: 0.80, 6: 0.70}[dow]
        factor *= 1.0 + 0.04 * snow                      # снег съедает парковочные места

    if (day.month, day.day) in US_HOLIDAYS_MMDD:
        factor *= 1.9 if group == "noise" else 0.65

    return max(base * factor * BOROUGH_SCALE[borough], 0.2)


def generate_requests(
    weather: pd.DataFrame,
    config: Config,
    rng: np.random.Generator,
    drift: dict | None = None,
) -> pd.DataFrame:
    """Генерация журнала обращений на основе сгенерированной погоды."""
    groups = list(config.complaint_groups.keys())
    boroughs = config.boroughs

    weather_idx = weather.set_index(["borough", "date"]).sort_index()
    all_days = sorted(weather["date"].unique())
    today = date.today()
    # Обращения генерируем только по фактическим дням, не по прогнозным
    days = [d for d in all_days if d <= today]

    drift_start = None
    if drift and drift.get("enabled"):
        drift_start = today - timedelta(days=int(drift.get("start_days_ago", 45)))

    # --- шаг 1: число событий по каждой клетке «день × район × группа» ----
    cells: list[tuple] = []
    for borough in boroughs:
        prev_row = None
        for d in days:
            try:
                wrow = weather_idx.loc[(borough, d)]
            except KeyError:
                continue
            ts = pd.Timestamp(d)
            for group in groups:
                lam = _intensity(group, ts, borough, wrow, prev_row)
                if drift_start and d >= drift_start and group == drift.get("group"):
                    lam *= float(drift.get("multiplier", 1.0))
                cells.append((d, borough, group, lam))
            prev_row = wrow

    cell_frame = pd.DataFrame(cells, columns=["date", "borough", "group", "lam"])
    # Смесь Пуассона и гаммы: разброс шире чисто пуассоновского,
    # как в реальных счётных данных
    overdispersion = rng.gamma(12.0, 1 / 12.0, len(cell_frame))
    cell_frame["n"] = rng.poisson(cell_frame["lam"].to_numpy() * overdispersion)
    cell_frame = cell_frame[cell_frame["n"] > 0]

    total = int(cell_frame["n"].sum())
    if total == 0:
        return pd.DataFrame()

    # --- шаг 2: разворачивание в отдельные обращения, векторно -------------
    repeat = cell_frame["n"].to_numpy()
    dates = np.repeat(cell_frame["date"].to_numpy(), repeat)
    boroughs_arr = np.repeat(cell_frame["borough"].to_numpy(), repeat)
    groups_arr = np.repeat(cell_frame["group"].to_numpy(), repeat)

    # Час подачи: у шума ночной профиль, у остальных дневной
    noise_profile = np.array([6, 5, 4, 2, 1, 1, 1, 2, 2, 2, 2, 2,
                              2, 2, 2, 3, 4, 5, 7, 9, 11, 12, 10, 8], dtype=float)
    noise_profile /= noise_profile.sum()
    is_noise = groups_arr == "noise"
    hours = np.clip(rng.normal(13, 3.5, total), 0, 23).astype(int)
    if is_noise.any():
        hours[is_noise] = rng.choice(24, size=int(is_noise.sum()), p=noise_profile)

    minutes = rng.integers(0, 60, total)
    seconds = rng.integers(0, 60, total)
    created = (
        pd.to_datetime(pd.Series(dates))
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(minutes, unit="m")
        + pd.to_timedelta(seconds, unit="s")
    ).to_numpy()

    # Время обработки заявки — постфактумная информация
    ttr_hours = rng.gamma(2.0, 20.0, total)
    closed = created + pd.to_timedelta(ttr_hours, unit="h").to_numpy()
    now = np.datetime64(datetime.now())
    is_closed = closed < now

    # Тексты описаний: по шаблонам своей группы
    descriptors = np.empty(total, dtype=object)
    for group in groups:
        mask = groups_arr == group
        if mask.any():
            templates = np.array(DESCRIPTOR_TEMPLATES[group], dtype=object)
            descriptors[mask] = rng.choice(templates, size=int(mask.sum()))

    resolutions = np.where(
        is_closed, rng.choice(np.array(RESOLUTIONS, dtype=object), size=total), None
    )

    lat0 = np.array([BOROUGH_CENTER[b][0] for b in boroughs_arr])
    lon0 = np.array([BOROUGH_CENTER[b][1] for b in boroughs_arr])

    frame = pd.DataFrame({
        "unique_key": [f"S{i:09d}" for i in range(1, total + 1)],
        "created_date": created,
        "closed_date": np.where(is_closed, closed, np.datetime64("NaT")),
        "agency": [AGENCY_BY_GROUP[g][0] for g in groups_arr],
        "agency_name": [AGENCY_BY_GROUP[g][1] for g in groups_arr],
        "complaint_type": [COMPLAINT_TYPE_BY_GROUP[g] for g in groups_arr],
        "descriptor": descriptors,
        "status": np.where(is_closed, "Closed", "Open"),
        "resolution_description": resolutions,
        "borough": boroughs_arr,
        "incident_zip": [f"1{z:04d}" for z in rng.integers(0, 10000, total)],
        "incident_address": [f"{n} SYNTHETIC ST" for n in rng.integers(1, 999, total)],
        "latitude": np.round(lat0 + rng.normal(0, 0.03, total), 6),
        "longitude": np.round(lon0 + rng.normal(0, 0.03, total), 6),
        "open_data_channel_type": rng.choice(
            np.array(["PHONE", "ONLINE", "MOBILE", "UNKNOWN"], dtype=object),
            size=total, p=[0.45, 0.33, 0.18, 0.04],
        ),
        "community_board": [f"{c:02d} {b}" for c, b in zip(rng.integers(1, 18, total), boroughs_arr)],
    })
    frame["_ingested_at"] = datetime.now()
    log.info("Сгенерировано %d синтетических обращений за %d дней", len(frame), len(days))
    return frame


def generate_all(
    config: Config | None = None,
    history_days: int | None = None,
    seed: int | None = None,
    inject_drift: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Собрать пару (обращения, погода) одним вызовом."""
    cfg = config or load_config()
    syn_cfg = cfg.source("synthetic")

    days = int(history_days or syn_cfg.get("history_days", 1460))
    rng = np.random.default_rng(int(seed if seed is not None else syn_cfg.get("seed", 42)))

    end = date.today() + timedelta(days=int(cfg.get("target.horizon_days", 7)))
    start = date.today() - timedelta(days=days)

    weather = generate_weather(start, end, cfg.boroughs, rng)

    drift_cfg = dict(syn_cfg.get("inject_drift", {}))
    if inject_drift is not None:
        drift_cfg["enabled"] = bool(inject_drift)

    requests = generate_requests(weather, cfg, rng, drift=drift_cfg)
    return requests, weather
