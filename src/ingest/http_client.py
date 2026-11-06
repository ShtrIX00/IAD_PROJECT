"""HTTP-клиент с повторами, экспоненциальной задержкой и учётом rate limit.

Обрабатывает недоступность источника, таймауты и ограничения частоты
запросов, чтобы одиночный сбой сети не ронял весь конвейер.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any

import requests

from src.utils.logging_setup import get_logger

log = get_logger(__name__)


class SourceUnavailableError(RuntimeError):
    """Источник не ответил за отведённое число попыток."""


@dataclass
class RetryPolicy:
    max_attempts: int = 5
    backoff_seconds: float = 2.0
    backoff_multiplier: float = 2.0
    timeout_seconds: float = 60.0
    retry_on_status: tuple[int, ...] = (429, 500, 502, 503, 504)

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> RetryPolicy:
        cfg = cfg or {}
        return cls(
            max_attempts=int(cfg.get("max_attempts", 5)),
            backoff_seconds=float(cfg.get("backoff_seconds", 2.0)),
            backoff_multiplier=float(cfg.get("backoff_multiplier", 2.0)),
            timeout_seconds=float(cfg.get("timeout_seconds", 60.0)),
            retry_on_status=tuple(cfg.get("retry_on_status", (429, 500, 502, 503, 504))),
        )


class ResilientClient:
    """Тонкая обёртка над requests.Session с повторами.

    Счётчики requests_made и retries_made выносятся наружу и попадают
    в журнал загрузок.
    """

    def __init__(self, policy: RetryPolicy, headers: dict[str, str] | None = None) -> None:
        self.policy = policy
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": "civic311-forecast/1.0 (student project)", **(headers or {})}
        )
        self.requests_made = 0
        self.retries_made = 0

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        delay = self.policy.backoff_seconds
        last_error: Exception | None = None

        for attempt in range(1, self.policy.max_attempts + 1):
            try:
                self.requests_made += 1
                response = self.session.get(
                    url, params=params, timeout=self.policy.timeout_seconds
                )

                if response.status_code in self.policy.retry_on_status:
                    # Сервер может сам подсказать, сколько ждать
                    retry_after = response.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                    log.warning(
                        "HTTP %s от %s (попытка %d/%d), ждём %.1f c",
                        response.status_code, url, attempt, self.policy.max_attempts, wait,
                    )
                    last_error = RuntimeError(f"HTTP {response.status_code}")
                    self._sleep(wait)
                    delay *= self.policy.backoff_multiplier
                    self.retries_made += 1
                    continue

                response.raise_for_status()
                return response.json()

            except (requests.Timeout, requests.ConnectionError) as exc:
                log.warning(
                    "Сетевая ошибка %s (попытка %d/%d), ждём %.1f c",
                    type(exc).__name__, attempt, self.policy.max_attempts, delay,
                )
                last_error = exc
                self._sleep(delay)
                delay *= self.policy.backoff_multiplier
                self.retries_made += 1

            except requests.HTTPError as exc:
                # 4xx кроме 429 повторять бессмысленно
                log.error("Неустранимая ошибка HTTP: %s", exc)
                raise SourceUnavailableError(str(exc)) from exc

        raise SourceUnavailableError(
            f"Источник {url} недоступен после {self.policy.max_attempts} попыток: {last_error}"
        )

    @staticmethod
    def _sleep(seconds: float) -> None:
        # Джиттер, чтобы параллельные запуски не били в источник синхронно
        time.sleep(seconds * (0.8 + 0.4 * random.random()))

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> ResilientClient:
        return self

    def __exit__(self, *exc_info) -> bool:
        self.close()
        return False
