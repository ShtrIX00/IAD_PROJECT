"""Реестр версий моделей.

Мониторинг качества модели и переобучение опираются на две вещи:
  * реестр версий моделей с фиксацией состава признаков, параметров
    обучения и метрик;
  * правило вывода новой версии в эксплуатацию и возврата к предыдущей.

Обе задачи решаются здесь. Стадии версии:
    candidate   — обучена, но в эксплуатацию не выведена
    production  — текущая эксплуатируемая версия, ровно одна
    archived    — вытеснена более новой версией
    rolled_back — выведена из эксплуатации из-за ухудшения качества
"""

from __future__ import annotations

import json
import pickle
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class ModelVersion:
    model_id: str
    model_name: str
    model_class: str
    stage: str = "candidate"
    created_at: datetime = field(default_factory=datetime.now)
    train_start: Any = None
    train_end: Any = None
    feature_list: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    cv_metrics: dict[str, float] = field(default_factory=dict)
    holdout_metrics: dict[str, float] = field(default_factory=dict)
    baseline_mae: float | None = None
    improvement_pct: float | None = None
    data_version: str | None = None
    artifact_path: str | None = None
    seed: int = 42
    notes: str | None = None


def new_model_id(model_name: str) -> str:
    return f"{model_name}-{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"


def save_artifact(model: Any, model_id: str, config: Config | None = None) -> Path:
    cfg = config or load_config()
    models_dir = cfg.artifacts_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{model_id}.pkl"
    with path.open("wb") as fh:
        pickle.dump(model, fh)
    return path


def load_artifact(model_id: str, config: Config | None = None) -> Any:
    cfg = config or load_config()
    path = cfg.artifacts_dir / "models" / f"{model_id}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Артефакт модели не найден: {path}")
    with path.open("rb") as fh:
        return pickle.load(fh)


def register(con: duckdb.DuckDBPyConnection, version: ModelVersion) -> str:
    con.execute(
        """
        INSERT INTO service.model_registry (
            model_id, created_at, model_name, model_class, stage,
            train_start, train_end, n_features, feature_list, params,
            cv_mae, cv_rmse, cv_mape, cv_smape,
            holdout_mae, holdout_rmse, holdout_mape,
            baseline_mae, improvement_pct, data_version, artifact_path, seed, notes
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        [
            version.model_id, version.created_at, version.model_name, version.model_class,
            version.stage, version.train_start, version.train_end,
            len(version.feature_list),
            json.dumps(version.feature_list, ensure_ascii=False),
            json.dumps(version.params, ensure_ascii=False, default=str),
            version.cv_metrics.get("MAE"), version.cv_metrics.get("RMSE"),
            version.cv_metrics.get("MAPE"), version.cv_metrics.get("sMAPE"),
            version.holdout_metrics.get("MAE"), version.holdout_metrics.get("RMSE"),
            version.holdout_metrics.get("MAPE"),
            version.baseline_mae, version.improvement_pct,
            version.data_version, version.artifact_path, version.seed, version.notes,
        ],
    )
    log.info("Зарегистрирована версия %s (%s), стадия %s",
             version.model_id, version.model_name, version.stage)
    return version.model_id


def get_production(con: duckdb.DuckDBPyConnection) -> pd.Series | None:
    frame = con.execute(
        "SELECT * FROM service.model_registry WHERE stage = 'production' "
        "ORDER BY created_at DESC LIMIT 1"
    ).fetch_df()
    return None if frame.empty else frame.iloc[0]


def list_versions(con: duckdb.DuckDBPyConnection, limit: int = 50) -> pd.DataFrame:
    return con.execute(
        """
        SELECT model_id, created_at, model_name, model_class, stage,
               n_features, cv_mae, cv_mape, holdout_mae, baseline_mae,
               improvement_pct, notes
        FROM service.model_registry
        ORDER BY created_at DESC
        LIMIT ?
        """,
        [limit],
    ).fetch_df()


def set_stage(con: duckdb.DuckDBPyConnection, model_id: str, stage: str, note: str | None = None) -> None:
    con.execute(
        "UPDATE service.model_registry SET stage = ?, "
        "notes = COALESCE(? , notes) WHERE model_id = ?",
        [stage, note, model_id],
    )


# ---------------------------------------------------------------------------
# Правило вывода в эксплуатацию
# ---------------------------------------------------------------------------

def promote(
    con: duckdb.DuckDBPyConnection,
    candidate_id: str,
    config: Config | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Вывести версию-кандидата в эксплуатацию.

    Правило (config.yaml -> monitoring.promotion):
      1. Кандидат должен быть лучше текущей production-версии минимум
         на min_improvement_pct по основной метрике.
      2. Если require_holdout_check включено, у кандидата должна быть
         посчитана метрика на отложенной выборке.
      3. Первая версия в системе выводится в эксплуатацию без сравнения.
    Предыдущая production-версия переводится в archived, а не удаляется:
    к ней нужно уметь вернуться.
    """
    cfg = config or load_config()
    min_improvement = float(cfg.get("monitoring.promotion.min_improvement_pct", 2.0))
    require_holdout = bool(cfg.get("monitoring.promotion.require_holdout_check", True))

    candidate = con.execute(
        "SELECT * FROM service.model_registry WHERE model_id = ?", [candidate_id]
    ).fetch_df()
    if candidate.empty:
        raise ValueError(f"Версия {candidate_id} не найдена в реестре")
    candidate = candidate.iloc[0]

    if require_holdout and pd.isna(candidate["holdout_mae"]) and not force:
        return {"promoted": False, "reason": "не посчитана метрика на отложенной выборке"}

    current = get_production(con)

    if current is None:
        set_stage(con, candidate_id, "production", "первая версия в эксплуатации")
        log.info("Версия %s выведена в эксплуатацию (первая в системе)", candidate_id)
        return {"promoted": True, "reason": "первая версия", "replaced": None}

    current_mae = float(current["cv_mae"]) if pd.notna(current["cv_mae"]) else float("inf")
    candidate_mae = float(candidate["cv_mae"]) if pd.notna(candidate["cv_mae"]) else float("inf")
    improvement = (current_mae - candidate_mae) / current_mae * 100 if current_mae else 0.0

    if improvement < min_improvement and not force:
        set_stage(con, candidate_id, "candidate",
                  f"не выведена: прирост {improvement:.1f}% < порога {min_improvement}%")
        log.info(
            "Версия %s НЕ выведена: прирост %.1f%% меньше порога %.1f%%",
            candidate_id, improvement, min_improvement,
        )
        return {"promoted": False, "reason": f"прирост {improvement:.1f}% ниже порога",
                "improvement_pct": improvement}

    set_stage(con, current["model_id"], "archived", f"вытеснена версией {candidate_id}")
    set_stage(con, candidate_id, "production",
              f"прирост {improvement:.1f}% к версии {current['model_id']}")
    log.info(
        "Версия %s выведена в эксплуатацию, прирост %.1f%%, предыдущая %s архивирована",
        candidate_id, improvement, current["model_id"],
    )
    return {"promoted": True, "reason": f"прирост {improvement:.1f}%",
            "replaced": current["model_id"], "improvement_pct": improvement}


def rollback(
    con: duckdb.DuckDBPyConnection,
    reason: str,
    config: Config | None = None,
) -> dict[str, Any]:
    """Вернуться к предыдущей версии.

    Текущая production-версия помечается rolled_back, в эксплуатацию
    возвращается самая свежая из архивированных. Если архива нет,
    откатываться некуда — система остаётся на текущей версии и пишет
    об этом в журнал.
    """
    current = get_production(con)
    if current is None:
        return {"rolled_back": False, "reason": "нет версии в эксплуатации"}

    previous = con.execute(
        "SELECT * FROM service.model_registry WHERE stage = 'archived' "
        "ORDER BY created_at DESC LIMIT 1"
    ).fetch_df()

    if previous.empty:
        log.warning("Откат невозможен: в реестре нет архивированных версий")
        return {"rolled_back": False, "reason": "нет архивированных версий"}

    previous_id = previous.iloc[0]["model_id"]
    set_stage(con, current["model_id"], "rolled_back", f"откат: {reason}")
    set_stage(con, previous_id, "production", f"возвращена после отката {current['model_id']}")
    log.warning("Выполнен откат: %s -> %s. Причина: %s", current["model_id"], previous_id, reason)
    return {"rolled_back": True, "from": current["model_id"], "to": previous_id, "reason": reason}
