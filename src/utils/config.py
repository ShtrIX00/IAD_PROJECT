"""Загрузка конфигурации.

Единая точка чтения config/config.yaml и config/sources.yaml.
Секреты берутся только из переменных окружения и в репозиторий не попадают.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _load_dotenv() -> None:
    """Минимальный разбор .env без внешних зависимостей.

    Переменные, уже заданные в окружении, имеют приоритет над файлом.
    """
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Config:
    """Обёртка над конфигурацией с доступом по точечному пути."""

    main: dict[str, Any]
    sources: dict[str, Any]
    root: Path

    def get(self, dotted_path: str, default: Any = None) -> Any:
        node: Any = self.main
        for part in dotted_path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def source(self, name: str) -> dict[str, Any]:
        if name not in self.sources:
            raise KeyError(f"Источник '{name}' не описан в config/sources.yaml")
        return self.sources[name]

    @property
    def database_path(self) -> Path:
        raw = os.environ.get("CIVIC311_DB_PATH") or self.get("storage.database_path")
        path = Path(raw)
        if not path.is_absolute():
            path = self.root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def artifacts_dir(self) -> Path:
        path = self.root / "artifacts"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def seed(self) -> int:
        return int(os.environ.get("CIVIC311_SEED", self.get("project.random_seed", 42)))

    @property
    def complaint_groups(self) -> dict[str, dict[str, Any]]:
        return self.get("target.complaint_groups", {})

    @property
    def boroughs(self) -> list[str]:
        return list(self.get("target.boroughs", []))

    def brigade_size(self, group: str) -> float:
        """Сколько обращений обслуживает одна бригада за смену.

        Используется для перевода метрики в понятную пользователю
        величину — число смен бригад.
        """
        meta = self.complaint_groups.get(group, {})
        return float(meta.get("brigade_size", 10))

    def group_title(self, group: str) -> str:
        return self.complaint_groups.get(group, {}).get("title", group)


@lru_cache(maxsize=1)
def load_config() -> Config:
    _load_dotenv()
    return Config(
        main=_read_yaml(CONFIG_DIR / "config.yaml"),
        sources=_read_yaml(CONFIG_DIR / "sources.yaml"),
        root=PROJECT_ROOT,
    )
