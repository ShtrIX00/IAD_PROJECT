"""Построение прогноза моделью, находящейся в эксплуатации."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import duckdb
import pandas as pd

from src.features.pipeline import build_inference_matrix
from src.models import registry as R
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def forecast(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    origin: date | None = None,
    model_id: str | None = None,
    persist: bool = True,
) -> pd.DataFrame:
    """Построить прогноз на горизонт из конфигурации.

    Признаки считаются тем же кодом, что и при обучении
    (src/features/build.py), поэтому расхождения между обучением
    и эксплуатацией невозможны по построению.
    """
    cfg = config or load_config()

    if model_id is None:
        production = R.get_production(con)
        if production is None:
            raise RuntimeError(
                "В эксплуатации нет модели. Сначала выполните обучение: make train"
            )
        model_id = production["model_id"]
        model_name = production["model_name"]
    else:
        row = con.execute(
            "SELECT model_name FROM service.model_registry WHERE model_id = ?", [model_id]
        ).fetchone()
        model_name = row[0] if row else "unknown"

    model = R.load_artifact(model_id, cfg)
    matrix = build_inference_matrix(con, cfg, origin=origin)

    if matrix.empty:
        log.warning("Нет строк для прогноза")
        return pd.DataFrame()

    predictions = model.predict(matrix)
    result = matrix[["date", "complaint_group", "borough", "horizon"]].copy()
    result["y_pred"] = predictions
    result["model_id"] = model_id
    result["model_name"] = model_name
    result["generated_at"] = datetime.now()

    # Перевод в бригады: пользователю нужны смены, а не абстрактные числа
    result["brigades_needed"] = result.apply(
        lambda r: r["y_pred"] / cfg.brigade_size(r["complaint_group"]), axis=1
    ).round(2)

    if persist:
        save_predictions(con, result, cfg)

    log.info(
        "Прогноз построен моделью %s (%s): %d строк на %s..%s",
        model_name, model_id, len(result),
        result["date"].min().date(), result["date"].max().date(),
    )
    return result


def save_predictions(
    con: duckdb.DuckDBPyConnection,
    predictions: pd.DataFrame,
    config: Config | None = None,
) -> int:
    """Сохранить прогнозы идемпотентно.

    Повторный запуск за тот же день перезаписывает прогноз той же модели
    на те же даты, а не плодит дубликаты. Сохранённые прогнозы потом
    сравниваются с фактом — на этом держится мониторинг качества.
    """
    cfg = config or load_config()
    mart = cfg.get("storage.schemas.mart", "mart")

    frame = predictions[
        ["date", "complaint_group", "borough", "horizon",
         "model_id", "model_name", "y_pred", "generated_at"]
    ].rename(columns={"date": "predicted_for"}).copy()
    frame["predicted_for"] = pd.to_datetime(frame["predicted_for"]).dt.date
    frame["horizon"] = frame["horizon"].astype(int)

    con.register("_pred_tmp", frame)
    con.execute(f"""
        DELETE FROM "{mart}"."predictions"
        WHERE (predicted_for, complaint_group, borough, horizon, model_id) IN
              (SELECT predicted_for, complaint_group, borough, horizon, model_id
               FROM _pred_tmp)
    """)
    con.execute(f'INSERT INTO "{mart}"."predictions" SELECT * FROM _pred_tmp')
    con.unregister("_pred_tmp")
    return len(frame)


def backfill(
    con: duckdb.DuckDBPyConnection,
    config: Config | None = None,
    days: int = 28,
    horizons: list[int] | None = None,
    model_id: str | None = None,
) -> pd.DataFrame:
    """Восстановить прогнозы за прошедший период моделью из эксплуатации.

    Нужно для мониторинга: чтобы измерить качество на факте, в системе
    должны лежать прогнозы, сделанные ЗАРАНЕЕ. В свежей установке их ещё
    нет, и мониторингу не с чем сравнивать.

    Корректность обеспечивается конструкцией витрины: строка «дата T,
    горизонт h» использует только данные на момент T − h. Поэтому
    восстановленный прогноз совпадает с тем, который система выдала бы
    h дней назад, и сравнение с фактом остаётся честным.

    Восстанавливаются ВСЕ горизонты, а не один. Иначе измеренное на факте
    качество нельзя сравнивать с валидационным: прогноз на седьмой день
    заведомо хуже прогноза на завтра, и сравнение одного горизонта
    со средним по всем дало бы ложную деградацию.
    """
    cfg = config or load_config()
    if horizons is None:
        horizons = list(range(1, int(cfg.get("target.horizon_days", 7)) + 1))

    if model_id is None:
        production = R.get_production(con)
        if production is None:
            raise RuntimeError("В эксплуатации нет модели")
        model_id = production["model_id"]
        model_name = production["model_name"]
    else:
        row = con.execute(
            "SELECT model_name FROM service.model_registry WHERE model_id = ?", [model_id]
        ).fetchone()
        model_name = row[0] if row else "unknown"

    model = R.load_artifact(model_id, cfg)

    from src.models.train import load_matrix

    matrix = load_matrix(con, cfg)
    last = matrix["date"].max()
    window_start = last - pd.Timedelta(days=days - 1)

    subset = matrix[
        (matrix["date"] >= window_start)
        & (matrix["date"] <= last)
        & (matrix["horizon"].isin(horizons))
        & (matrix["y"].notna())
    ].copy()

    if subset.empty:
        log.warning("Нет строк для восстановления прогнозов")
        return pd.DataFrame()

    subset["y_pred"] = model.predict(subset)
    result = subset[["date", "complaint_group", "borough", "horizon", "y", "y_pred"]].copy()
    result["model_id"] = model_id
    result["model_name"] = model_name
    result["generated_at"] = datetime.now()

    save_predictions(con, result, cfg)
    log.info(
        "Восстановлено %d прогнозов за %s..%s (горизонты %s, модель %s)",
        len(result), window_start.date(), last.date(), horizons, model_name,
    )
    return result


def read_latest(con: duckdb.DuckDBPyConnection, config: Config | None = None) -> pd.DataFrame:
    cfg = config or load_config()
    mart = cfg.get("storage.schemas.mart", "mart")
    return con.execute(f"""
        SELECT * FROM "{mart}"."predictions"
        WHERE generated_at = (SELECT max(generated_at) FROM "{mart}"."predictions")
        ORDER BY predicted_for, complaint_group, borough
    """).fetch_df()
