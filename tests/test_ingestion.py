"""Тесты слоя сбора данных: идемпотентность, инкрементальность,
устойчивость к сбоям, журнал загрузок.
"""

from __future__ import annotations

import pandas as pd
import pytest
import requests as requests_lib

from src.ingest.http_client import ResilientClient, RetryPolicy, SourceUnavailableError
from src.storage.database import row_count, session


# ---------------------------------------------------------------------------
# Идемпотентность
# ---------------------------------------------------------------------------

def test_repeated_load_does_not_duplicate_rows(config, synthetic_data):
    """Повторная загрузка тех же данных не добавляет ни одной строки."""
    from src.ingest import nyc311
    from src.storage.database import init_database

    requests_frame, _ = synthetic_data
    sample = requests_frame.head(5000)

    init_database(config)
    with session(config) as con:
        con.execute("DROP TABLE IF EXISTS raw.nyc311_requests")

        first = nyc311.load_synthetic(con, sample, config)
        count_after_first = row_count(con, "raw", "nyc311_requests")

        second = nyc311.load_synthetic(con, sample, config)
        count_after_second = row_count(con, "raw", "nyc311_requests")

    assert first["rows_inserted"] == len(sample)
    assert second["rows_inserted"] == 0, "повторная загрузка вставила новые строки"
    assert second["rows_duplicated"] == len(sample)
    assert count_after_first == count_after_second


def test_upsert_merges_new_rows_only(config, synthetic_data):
    from src.ingest import nyc311
    from src.storage.database import init_database

    requests_frame, _ = synthetic_data
    init_database(config)

    with session(config) as con:
        con.execute("DROP TABLE IF EXISTS raw.nyc311_requests")
        nyc311.load_synthetic(con, requests_frame.head(3000), config)
        # Пачка с перекрытием: половина записей уже загружена
        nyc311.load_synthetic(con, requests_frame.iloc[1500:4500], config)
        total = row_count(con, "raw", "nyc311_requests")

    assert total == 4500, f"ожидалось 4500 уникальных записей, получено {total}"


# ---------------------------------------------------------------------------
# Инкрементальность
# ---------------------------------------------------------------------------

def test_watermark_advances_after_load(config, synthetic_data):
    from src.ingest import nyc311
    from src.ingest.run_log import get_watermark
    from src.storage.database import init_database

    requests_frame, _ = synthetic_data
    init_database(config)

    with session(config) as con:
        con.execute("DROP TABLE IF EXISTS raw.nyc311_requests")
        con.execute("DELETE FROM service.watermarks")

        early = requests_frame.sort_values("created_date").head(2000)
        nyc311.load_synthetic(con, early, config)
        watermark_1 = get_watermark(con, "nyc311")

        later = requests_frame.sort_values("created_date").iloc[2000:4000]
        nyc311.load_synthetic(con, later, config)
        watermark_2 = get_watermark(con, "nyc311")

    assert watermark_1 is not None
    assert watermark_2 > watermark_1, "водяной знак не сдвинулся после догрузки"


def test_incremental_where_clause_uses_watermark(config):
    """Запрос к API должен отбирать только записи позже водяного знака."""
    from src.ingest.nyc311 import _build_where

    clause = _build_where("2026-05-01T12:00:00.000", "2019-01-01")
    assert "created_date > '2026-05-01T12:00:00.000'" == clause

    first_run = _build_where(None, "2019-01-01")
    assert "2019-01-01" in first_run


# ---------------------------------------------------------------------------
# Журнал загрузок
# ---------------------------------------------------------------------------

def test_ingestion_log_records_every_run(config, synthetic_data):
    from src.ingest import nyc311
    from src.ingest.run_log import read_log
    from src.storage.database import init_database

    requests_frame, _ = synthetic_data
    init_database(config)

    with session(config) as con:
        con.execute("DELETE FROM service.ingestion_log")
        nyc311.load_synthetic(con, requests_frame.head(1000), config)
        log = read_log(con, limit=10)

    assert len(log) == 1
    row = log.iloc[0]
    assert row["status"] == "success"
    assert row["source"] == "nyc311"
    assert row["mode"] == "synthetic"
    assert row["rows_fetched"] == 1000
    assert pd.notna(row["duration_seconds"])


def test_failed_run_is_logged_with_error(config):
    """Упавший запуск тоже обязан оставить след в журнале."""
    from src.ingest.run_log import IngestionRun
    from src.storage.database import init_database

    init_database(config)
    with session(config) as con:
        con.execute("DELETE FROM service.ingestion_log")

        with pytest.raises(RuntimeError):
            with IngestionRun(con, "nyc311", mode="api"):
                raise RuntimeError("источник недоступен")

        log = con.execute(
            "SELECT status, error_message FROM service.ingestion_log"
        ).fetch_df()

    assert len(log) == 1
    assert log.iloc[0]["status"] == "failed"
    assert "источник недоступен" in log.iloc[0]["error_message"]


# ---------------------------------------------------------------------------
# Устойчивость к сбоям
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, status_code: int, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else []
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests_lib.HTTPError(f"HTTP {self.status_code}")


def test_client_retries_on_rate_limit(monkeypatch):
    """429 должен приводить к повтору, а не к падению."""
    policy = RetryPolicy(max_attempts=4, backoff_seconds=0.001, backoff_multiplier=1.0)
    client = ResilientClient(policy)

    responses = [
        _FakeResponse(429, headers={"Retry-After": "0"}),
        _FakeResponse(503),
        _FakeResponse(200, payload=[{"ok": True}]),
    ]
    monkeypatch.setattr(client.session, "get", lambda *a, **k: responses.pop(0))

    result = client.get_json("https://example.test/data")

    assert result == [{"ok": True}]
    assert client.retries_made == 2
    assert client.requests_made == 3


def test_client_gives_up_after_max_attempts(monkeypatch):
    policy = RetryPolicy(max_attempts=3, backoff_seconds=0.001, backoff_multiplier=1.0)
    client = ResilientClient(policy)
    monkeypatch.setattr(client.session, "get", lambda *a, **k: _FakeResponse(503))

    with pytest.raises(SourceUnavailableError):
        client.get_json("https://example.test/data")

    assert client.requests_made == 3


def test_client_does_not_retry_client_errors(monkeypatch):
    """404 повторять бессмысленно — должен упасть сразу."""
    policy = RetryPolicy(max_attempts=5, backoff_seconds=0.001)
    client = ResilientClient(policy)
    monkeypatch.setattr(client.session, "get", lambda *a, **k: _FakeResponse(404))

    with pytest.raises(SourceUnavailableError):
        client.get_json("https://example.test/missing")

    assert client.requests_made == 1, "клиент повторял запрос на 404"


def test_client_retries_on_timeout(monkeypatch):
    policy = RetryPolicy(max_attempts=3, backoff_seconds=0.001, backoff_multiplier=1.0)
    client = ResilientClient(policy)

    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests_lib.Timeout("таймаут")
        return _FakeResponse(200, payload={"ok": 1})

    monkeypatch.setattr(client.session, "get", flaky)
    assert client.get_json("https://example.test/slow") == {"ok": 1}
    assert client.retries_made == 2


# ---------------------------------------------------------------------------
# Разнородность источников
# ---------------------------------------------------------------------------

def test_two_heterogeneous_sources_configured(config):
    """Два разнородных источника, один из них слабоструктурированный."""
    nyc = config.source("nyc311")
    weather = config.source("weather")

    assert nyc["kind"] != weather["kind"], "источники однотипны по способу получения"
    assert nyc["structured"] is False, "ни один источник не помечен слабоструктурированным"
    assert weather["structured"] is True
