"""Единая настройка логирования для всех компонентов системы."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

_CONFIGURED = False


def setup_logging(level: str | None = None, log_file: Path | None = None) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    level_name = (level or os.environ.get("CIVIC311_LOG_LEVEL") or "INFO").upper()
    fmt = "%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(level=level_name, format=fmt, datefmt=datefmt, handlers=handlers)

    # Подавляем шум сторонних библиотек
    for noisy in ("urllib3", "matplotlib", "numexpr", "shap"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)
