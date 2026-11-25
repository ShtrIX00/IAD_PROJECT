"""Отслеживание качества модели на поступающих фактических данных
и правило запуска переобучения.

Логика эксплуатации такая:
  1. Каждый запуск система сохраняет прогнозы в mart.predictions.
  2. Через несколько дней приходит факт — его можно сопоставить с тем,
     что было предсказано ЗАРАНЕЕ. Это принципиально: качество измеряется
     на настоящих прогнозах, а не на пересчёте задним числом.
  3. Текущее качество сравнивается с валидационным, и если деградация
     превысила порог, запускается переобучение.

Правило переобучения описано явно и задаётся в конфигурации
(monitoring.quality.retrain_rules). Переобучение
запускается, если выполнено ЛЮБОЕ из трёх условий:
    * MAE на факте хуже валидационного более чем на mae_degradation_pct;
    * доля признаков с существенным дрейфом выше drift_features_share;
    * возраст модели в эксплуатации превысил max_model_age_days.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.models import metrics as M
from src.models import registry as R
from src.monitoring import drift as D
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def collect_live_performance(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
) -> pd.DataFrame:
    """Сопоставить сохранённые прогнозы с фактом.

    Соединение идёт по дате, группе и району: берутся только те прогнозы,
    которые были сделаны до того, как факт стал известен.

    На свежей установке таблиц может ещё не быть — мониторинг тогда
    возвращает пустой результат и оценивает модель по остальным условиям,
    а не падает.
    """
    cfg = config or load_config()
    stg = cfg.get("storage.schemas.staging", "staging")
    mart = cfg.get("storage.schemas.mart", "mart")
    window = int(cfg.get("monitoring.quality.rolling_window_days", 28))

    from src.storage.database import table_exists

    for schema, table in ((mart, "predictions"), (stg, "daily_counts")):
        if not table_exists(con, schema, table):
            log.info("Нет таблицы %s.%s — качество на факте пока не измеряется",
                     schema, table)
            return pd.DataFrame()

    frame = con.execute(
        f"""
        SELECT p.predicted_for AS date,
               p.complaint_group,
               p.borough,
               p.horizon,
               p.model_id,
               p.model_name,
               p.y_pred,
               p.generated_at,
               d.y
        FROM "{mart}"."predictions" p
        JOIN "{stg}"."daily_counts" d
          ON d.date = p.predicted_for
         AND d.complaint_group = p.complaint_group
         AND d.borough = p.borough
        WHERE p.predicted_for >= (SELECT max(date) FROM "{stg}"."daily_counts") - INTERVAL '{window} days'
        """
    ).fetch_df()
    return frame


def evaluate(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    drift_table: pd.DataFrame | None = None,
    segment_drift: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Оценить текущее качество и принять решение о переобучении."""
    cfg = config or load_config()
    rules = cfg.get("monitoring.quality.retrain_rules", {}) or {}

    production = R.get_production(con)
    if production is None:
        return {"status": "no_model", "retrain_triggered": False,
                "reason": "в эксплуатации нет модели"}

    live = collect_live_performance(con, cfg)
    reference_mae = float(production["cv_mae"]) if pd.notna(production["cv_mae"]) else None

    reasons: list[str] = []
    live_metrics: dict[str, float] = {}
    degradation = float("nan")

    # --- условие 1: деградация качества на факте --------------------------
    if live.empty:
        log.info("Сопоставленных с фактом прогнозов пока нет — качество не измеряется")
    else:
        live_metrics = M.compute_all(live["y"], live["y_pred"])
        if reference_mae and reference_mae > 0:
            degradation = (live_metrics["MAE"] - reference_mae) / reference_mae * 100
            threshold = float(rules.get("mae_degradation_pct", 20))
            log.info(
                "Качество на факте: MAE %.2f против валидационного %.2f (отклонение %+.1f%%)",
                live_metrics["MAE"], reference_mae, degradation,
            )
            if degradation > threshold:
                reasons.append(
                    f"MAE на факте хуже валидационного на {degradation:.1f}% "
                    f"при пороге {threshold}%"
                )

    # --- условие 2: дрейф входных данных ----------------------------------
    share = 0.0
    if drift_table is not None and not drift_table.empty:
        threshold = float(rules.get("drift_features_share", 0.30))
        share = D.drift_share(drift_table)
        log.info("Доля признаков с существенным дрейфом: %.1f%%", share * 100)
        if share > threshold:
            reasons.append(
                f"существенный дрейф у {share:.0%} признаков при пороге {threshold:.0%}"
            )

    # --- условие 2б: дрейф в отдельном сегменте ---------------------------
    # Поломка в одной категории — достаточная причина для переобучения,
    # даже если в среднем по системе всё спокойно.
    if segment_drift is not None and not segment_drift.empty:
        segment_threshold = float(rules.get("segment_drift_share", 0.25))
        segment, segment_share = D.worst_segment_share(segment_drift)
        log.info("Худший сегмент '%s': %.1f%% признаков с тревогой",
                 segment, segment_share * 100)
        if segment_share > segment_threshold:
            reasons.append(
                f"дрейф в сегменте '{segment}': {segment_share:.0%} признаков "
                f"при пороге {segment_threshold:.0%}"
            )

    # --- условие 3: возраст модели ----------------------------------------
    created = pd.Timestamp(production["created_at"])
    age_days = (pd.Timestamp.now() - created).days
    max_age = int(rules.get("max_model_age_days", 30))
    if age_days > max_age:
        reasons.append(f"возраст модели {age_days} дней при пороге {max_age}")

    retrain = len(reasons) > 0
    reason_text = "; ".join(reasons) if reasons else "все показатели в норме"

    con.execute(
        """
        INSERT INTO service.quality_log
            (evaluated_at, model_id, window_from, window_to, n_observations,
             live_mae, live_rmse, live_mape, reference_mae, degradation_pct,
             retrain_triggered, trigger_reason)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        [
            datetime.now(), production["model_id"],
            live["date"].min() if not live.empty else None,
            live["date"].max() if not live.empty else None,
            int(len(live)),
            live_metrics.get("MAE"), live_metrics.get("RMSE"), live_metrics.get("MAPE"),
            reference_mae, None if np.isnan(degradation) else degradation,
            retrain, reason_text,
        ],
    )

    if retrain:
        log.warning("ПЕРЕОБУЧЕНИЕ ТРЕБУЕТСЯ: %s", reason_text)
    else:
        log.info("Переобучение не требуется: %s", reason_text)

    return {
        "status": "ok",
        "model_id": production["model_id"],
        "model_age_days": age_days,
        "live_metrics": live_metrics,
        "reference_mae": reference_mae,
        "degradation_pct": None if np.isnan(degradation) else degradation,
        "drift_share": share,
        "retrain_triggered": retrain,
        "reason": reason_text,
        "n_matched_predictions": int(len(live)),
    }


def check_rollback(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
) -> dict[str, Any]:
    """Проверить, не нужно ли откатиться к предыдущей версии.

    Откат — не то же самое, что переобучение. Переобучение имеет смысл,
    когда изменились данные. Откат нужен, когда новая версия оказалась
    заметно хуже предыдущей уже в эксплуатации.
    """
    cfg = config or load_config()
    threshold = float(cfg.get("monitoring.promotion.rollback_degradation_pct", 15))

    production = R.get_production(con)
    if production is None:
        return {"rolled_back": False, "reason": "нет модели в эксплуатации"}

    live = collect_live_performance(con, cfg)
    if live.empty or pd.isna(production["cv_mae"]):
        return {"rolled_back": False, "reason": "недостаточно данных для решения"}

    live_metrics = M.compute_all(live["y"], live["y_pred"])
    reference_mae = float(production["cv_mae"])
    degradation = (live_metrics["MAE"] - reference_mae) / reference_mae * 100

    if degradation > threshold:
        return R.rollback(
            con,
            reason=f"качество на факте хуже ожидаемого на {degradation:.1f}%",
            config=cfg,
        )
    return {"rolled_back": False, "reason": f"отклонение {degradation:+.1f}% в пределах нормы"}


def read_quality_log(con: duckdb.DuckDBPyConnection, limit: int = 100) -> pd.DataFrame:
    return con.execute(
        "SELECT * FROM service.quality_log ORDER BY evaluated_at DESC LIMIT ?", [limit]
    ).fetch_df()


def read_drift_log(con: duckdb.DuckDBPyConnection, limit: int = 500) -> pd.DataFrame:
    return con.execute(
        "SELECT * FROM service.drift_log ORDER BY checked_at DESC, psi DESC LIMIT ?", [limit]
    ).fetch_df()
