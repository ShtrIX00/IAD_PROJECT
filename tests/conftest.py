"""Общие фикстуры тестов.

Все тесты работают на синтетических данных во временной базе: они не
обращаются к внешним API и не трогают рабочую базу проекта.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def config(tmp_path_factory):
    from src.utils.config import load_config

    db_path = tmp_path_factory.mktemp("db") / "test.duckdb"
    os.environ["CIVIC311_DB_PATH"] = str(db_path)
    load_config.cache_clear()
    cfg = load_config()
    yield cfg
    load_config.cache_clear()
    os.environ.pop("CIVIC311_DB_PATH", None)


@pytest.fixture(scope="session")
def synthetic_data(config):
    """Небольшой набор синтетических данных — хватает на все проверки."""
    from src.ingest.synthetic import generate_all

    requests, weather = generate_all(config, history_days=420, seed=7)
    return requests, weather


@pytest.fixture(scope="session")
def populated_db(config, synthetic_data):
    """База, прошедшая загрузку, очистку и сборку витрины."""
    from src.features.pipeline import build_mart
    from src.ingest import nyc311
    from src.ingest import weather as weather_src
    from src.storage.database import init_database, session
    from src.storage.staging import run_staging

    requests, weather = synthetic_data
    init_database(config)
    with session(config) as con:
        nyc311.load_synthetic(con, requests, config)
        weather_src.load_synthetic(con, weather, config)
        run_staging(con, config)
        build_mart(con, config, run_leakage_checks=False)
    return config
