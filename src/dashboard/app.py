"""Дашборд для диспетчерской службы.

Панель предназначена для принятия решения, а не для демонстрации всех
доступных графиков. Каждый элемент отвечает на конкретный вопрос
пользователя; элементы, не отвечающие ни на один вопрос, в панель
не попали.

Вкладки подписаны вопросами диспетчера, а не названиями технологий:

  1. Сколько бригад нужно завтра и в какие районы?
  2. Как прогноз вёл себя раньше — можно ли ему верить?
  3. Почему модель предсказала именно столько?
  4. Не сломалась ли система за ночь?
  5. Какая конфигурация модели лучше и можно ли повторить эксперимент?
  6. Откуда взялись данные и всё ли с ними в порядке?
"""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.storage.database import connect, table_exists  # noqa: E402
from src.utils.config import load_config  # noqa: E402

CFG = load_config()
REFRESH_SECONDS = int(CFG.get("dashboard.refresh_minutes", 60)) * 60

PALETTE = {
    "fact": "#2E5B8A",
    "forecast": "#C77D32",
    "band": "rgba(199,125,50,0.18)",
    "alert": "#B5443C",
    "ok": "#3E7D5A",
    "muted": "#8A8A8A",
}

# Единая палитра категорий: приглушённая, различимая и в печати, и при
# нарушениях цветовосприятия. Яркий радужный набор по умолчанию на панели
# из шести категорий читается плохо.
CATEGORY_COLORS = [
    "#2E5B8A", "#C77D32", "#3E7D5A", "#8A5A83", "#B5443C", "#6B7B8C",
    "#A8894C", "#4F7A8A",
]
px.defaults.color_discrete_sequence = CATEGORY_COLORS

st.set_page_config(
    page_title=CFG.get("dashboard.title", "Прогноз обращений граждан"),
    page_icon="📊",
    layout="wide",
)


# ===========================================================================
# Доступ к данным
# ===========================================================================

@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = connect(CFG, read_only=True)
    try:
        return con.execute(sql, list(params)).fetch_df()
    finally:
        con.close()


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def table_available(schema: str, table: str) -> bool:
    con = connect(CFG, read_only=True)
    try:
        return table_exists(con, schema, table)
    finally:
        con.close()


def group_label(key: str) -> str:
    return CFG.group_title(key)


def need(schema: str, table: str, hint: str) -> bool:
    if table_available(schema, table):
        return True
    st.info(f"Нет данных: `{schema}.{table}`. {hint}")
    return False


# ===========================================================================
# Боковая панель: разрезы и фильтры
# ===========================================================================

st.sidebar.title("Разрезы")

production = query(
    "SELECT * FROM service.model_registry WHERE stage = 'production' "
    "ORDER BY created_at DESC LIMIT 1"
)

groups = CFG.complaint_groups.keys()
selected_groups = st.sidebar.multiselect(
    "Категории обращений",
    options=list(groups),
    default=list(groups),
    format_func=group_label,
)
selected_boroughs = st.sidebar.multiselect(
    "Районы", options=CFG.boroughs, default=CFG.boroughs
)
history_days = st.sidebar.slider(
    "Глубина истории на графиках, дней",
    30, 365, int(CFG.get("dashboard.history_days", 120)), step=10,
)

st.sidebar.divider()
if production.empty:
    st.sidebar.error("Модель в эксплуатации отсутствует")
else:
    row = production.iloc[0]
    st.sidebar.caption("Модель в эксплуатации")
    st.sidebar.write(f"**{row['model_name']}**")
    st.sidebar.caption(f"версия {row['model_id']}")
    st.sidebar.caption(f"обучена {pd.Timestamp(row['created_at']):%d.%m.%Y %H:%M}")
    if pd.notna(row.get("improvement_pct")):
        st.sidebar.metric("Ошибка ниже базовой модели на", f"{row['improvement_pct']:.1f}%")

st.sidebar.caption(f"Автообновление раз в {REFRESH_SECONDS // 60} мин")
if st.sidebar.button("Обновить сейчас"):
    st.cache_data.clear()
    st.rerun()


@st.fragment(run_every=REFRESH_SECONDS)
def auto_refresh() -> None:
    """Перезапуск панели по таймеру, без действий пользователя.

    Фрагмент выполняется при каждом построении страницы и затем раз в
    REFRESH_SECONDS. Если с прошлого обновления прошёл интервал, кэш
    запросов сбрасывается и страница перестраивается целиком, поэтому
    открытая панель сама подхватывает новые данные после ночного прогона.
    """
    now = datetime.now().timestamp()
    last = st.session_state.setdefault("last_refresh", now)
    if now - last >= REFRESH_SECONDS * 0.9:
        st.session_state["last_refresh"] = now
        st.cache_data.clear()
        st.rerun(scope="app")


auto_refresh()


def filter_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame
    if "complaint_group" in out.columns and selected_groups:
        out = out[out["complaint_group"].isin(selected_groups)]
    if "borough" in out.columns and selected_boroughs:
        out = out[out["borough"].isin(selected_boroughs)]
    return out


st.title(CFG.get("dashboard.title", "Прогноз обращений граждан"))

tab_plan, tab_trust, tab_why, tab_health, tab_exp, tab_data = st.tabs([
    "Сколько бригад нужно",
    "Можно ли верить прогнозу",
    "Почему столько",
    "Состояние системы",
    "Эксперименты",
    "Данные",
])


# ===========================================================================
# 1. Сколько бригад нужно завтра
# ===========================================================================

with tab_plan:
    st.subheader("Планирование на ближайшие дни")

    if need("mart", "predictions", "Выполните `make predict`."):
        # На одну целевую дату в таблице может лежать до семи прогнозов,
        # сделанных в разные дни. Для планирования нужен самый свежий —
        # с наименьшим горизонтом. Иначе суммы завысятся в семь раз.
        predictions = query("""
            WITH freshest AS (
                SELECT *,
                       row_number() OVER (
                           PARTITION BY predicted_for, complaint_group, borough
                           ORDER BY horizon
                       ) AS rn
                FROM mart.predictions
                WHERE generated_at = (SELECT max(generated_at) FROM mart.predictions)
            )
            SELECT predicted_for AS date, complaint_group, borough,
                   horizon, y_pred, model_name
            FROM freshest WHERE rn = 1
            ORDER BY predicted_for
        """)

        # Планирование — про будущее. Прошлые даты попадают в таблицу после
        # восстановления прогнозов для мониторинга и здесь не нужны.
        last_actual = query("SELECT max(date) AS d FROM staging.daily_counts")
        if not last_actual.empty and pd.notna(last_actual.iloc[0]["d"]):
            boundary = pd.Timestamp(last_actual.iloc[0]["d"])
            future = predictions[pd.to_datetime(predictions["date"]) > boundary]
            if future.empty:
                st.info(
                    "Прогноза на будущие даты нет — показаны последние "
                    "сохранённые прогнозы. Выполните `make predict`."
                )
            else:
                predictions = future

        predictions = filter_frame(predictions)

        if predictions.empty:
            st.warning("Прогноз пуст при выбранных фильтрах")
        else:
            predictions["brigades"] = predictions.apply(
                lambda r: r["y_pred"] / CFG.brigade_size(r["complaint_group"]), axis=1
            )
            predictions["Категория"] = predictions["complaint_group"].map(group_label)

            horizon_dates = sorted(predictions["date"].unique())
            chosen_date = st.selectbox(
                "Дата планирования",
                options=horizon_dates,
                format_func=lambda d: pd.Timestamp(d).strftime("%d.%m.%Y, %A"),
            )
            day = predictions[predictions["date"] == chosen_date]

            c1, c2, c3 = st.columns(3)
            c1.metric("Ожидается обращений", f"{day['y_pred'].sum():.0f}")
            c2.metric("Потребность в бригадах", f"{day['brigades'].sum():.1f}")
            busiest = day.groupby("borough")["brigades"].sum().idxmax()
            c3.metric("Наибольшая нагрузка", busiest)

            st.markdown("**Сколько бригад направить: категория × район**")
            pivot = day.pivot_table(
                index="Категория", columns="borough", values="brigades", aggfunc="sum"
            ).round(1)
            pivot["Итого"] = pivot.sum(axis=1).round(1)
            st.dataframe(
                pivot.style.background_gradient(cmap="Oranges", axis=None)
                .format("{:.1f}"),
                use_container_width=True,
            )

            st.markdown("**Распределение нагрузки по дням горизонта**")
            by_day = (
                predictions.groupby(["date", "Категория"], as_index=False)["brigades"].sum()
            )
            fig = px.bar(
                by_day, x="date", y="brigades", color="Категория",
                labels={"date": "", "brigades": "Бригад"},
            )
            fig.update_layout(height=340, margin=dict(t=20, b=20), legend_title=None)
            st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# 2. Можно ли верить прогнозу
# ===========================================================================

with tab_trust:
    st.subheader("Как прогноз вёл себя на проверочных данных")
    best = None

    if need("mart", "model_comparison", "Выполните `make train`."):
        comparison = query("SELECT * FROM mart.model_comparison ORDER BY MAE")
        best = comparison[comparison["is_best"]].iloc[0] if not comparison.empty else None
        baseline = comparison[comparison["class"] == "baseline"]

        if best is not None:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Ошибка прогноза, MAE", f"{best['MAE']:.1f}")
            c2.metric("MAPE", f"{best['MAPE']:.1f}%")
            if not baseline.empty:
                c3.metric(
                    "Против базовой модели",
                    f"{baseline.iloc[0]['MAE']:.1f}",
                    delta=f"{best['improvement_vs_baseline_pct']:.1f}% лучше",
                )
            c4.metric("Систематический сдвиг", f"{best['bias']:+.2f}")

            st.caption(
                "MAE — средняя ошибка в обращениях за сутки по паре «категория — район». "
                "Базовая модель предсказывает «столько же, сколько в этот день недели "
                "неделю назад»: превзойти её и есть содержательная задача."
            )

        st.markdown("**Сравнение моделей по единой схеме валидации**")
        view = comparison.rename(columns={
            "model": "Модель", "class": "Класс", "MAE": "MAE", "RMSE": "RMSE",
            "MAPE": "MAPE, %", "sMAPE": "sMAPE, %", "bias": "Сдвиг",
            "improvement_vs_baseline_pct": "Лучше базовой, %",
            "train_seconds": "Обучение, с", "experiment_id": "Эксперимент",
        }).drop(columns=["is_best"])
        st.dataframe(view.round(2), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**Факт против прогноза**")

    if table_available("mart", "cv_predictions") and table_available("staging", "daily_counts"):
        # Факт показывается на всём периоде проверки, а не только за
        # последние history_days: иначе прогноз на фолдах повисает без факта.
        actual = query(f"""
            SELECT date, complaint_group, borough, y
            FROM staging.daily_counts
            WHERE date >= least(
                (SELECT min(date) FROM mart.cv_predictions),
                (SELECT max(date) FROM staging.daily_counts) - {history_days})
        """)
        cv = query("SELECT * FROM mart.cv_predictions")
        actual, cv = filter_frame(actual), filter_frame(cv)

        if not actual.empty:
            agg_actual = actual.groupby("date", as_index=False)["y"].sum()
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=agg_actual["date"], y=agg_actual["y"], name="Факт",
                line=dict(color=PALETTE["fact"], width=2),
            ))
            if not cv.empty:
                # Лучшая модель берётся из сравнения, а не по частоте строк:
                # у всех моделей строк поровну.
                best_name = (
                    best["model"] if best is not None and best["model"] in set(cv["model"])
                    else cv["model"].iloc[0]
                )
                cv_best = cv[cv["model"] == best_name]
                # Для каждой даты в таблице до семи прогнозов — по одному на
                # горизонт. Сначала усредняем по горизонтам внутри пары,
                # затем суммируем по парам, иначе ряд завышается в семь раз.
                agg_cv = (
                    cv_best.groupby(["date", "complaint_group", "borough"], as_index=False)["y_pred"]
                    .mean()
                    .groupby("date", as_index=False)["y_pred"].sum()
                )
                fig.add_trace(go.Scatter(
                    x=agg_cv["date"], y=agg_cv["y_pred"], name="Прогноз (валидация)",
                    line=dict(color=PALETTE["forecast"], width=2, dash="dash"),
                ))
            if table_available("mart", "predictions"):
                future = query("""
                    WITH freshest AS (
                        SELECT *, row_number() OVER (
                            PARTITION BY predicted_for, complaint_group, borough
                            ORDER BY horizon) AS rn
                        FROM mart.predictions
                        WHERE generated_at = (SELECT max(generated_at) FROM mart.predictions)
                    )
                    SELECT predicted_for AS date, complaint_group, borough, y_pred
                    FROM freshest WHERE rn = 1
                """)
                future = filter_frame(future)
                if not future.empty:
                    agg_future = future.groupby("date", as_index=False)["y_pred"].sum()
                    fig.add_trace(go.Scatter(
                        x=agg_future["date"], y=agg_future["y_pred"], name="Прогноз вперёд",
                        line=dict(color=PALETTE["forecast"], width=3),
                        mode="lines+markers",
                    ))
            fig.update_layout(
                height=400, margin=dict(t=20, b=20),
                yaxis_title="Обращений в сутки", xaxis_title="",
                legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Где модель ошибается систематически**")
        if not cv.empty:
            cv["error"] = cv["y_pred"] - cv["y"]
            heat = cv.pivot_table(
                index="complaint_group", columns="borough", values="error", aggfunc="mean"
            ).round(2)
            heat.index = [group_label(i) for i in heat.index]
            fig = px.imshow(
                heat, color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                labels=dict(color="Сдвиг"), text_auto=".1f", aspect="auto",
            )
            fig.update_layout(height=320, margin=dict(t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Положительное значение — модель систематически завышает прогноз "
                "и бригады выезжают впустую. Отрицательное — занижает, работы "
                "окажется больше, чем запланировано."
            )


# ===========================================================================
# 3. Почему модель предсказала именно столько
# ===========================================================================

with tab_why:
    st.subheader("Что влияет на прогноз")

    has_any = any(
        table_available("mart", t)
        for t in ("importance_consensus", "importance_permutation", "importance_native")
    )
    if not has_any:
        st.info("Нет расчётов интерпретируемости. Выполните `make explain`.")
    else:
        left, right = st.columns([3, 2])

        with left:
            st.markdown("**Важность признаков по трём независимым способам**")
            if table_available("mart", "importance_consensus"):
                consensus = query("SELECT * FROM mart.importance_consensus LIMIT 15")
                value_cols = [
                    c for c in consensus.columns if c not in ("feature", "mean_rank")
                ]
                long = consensus.melt(
                    id_vars="feature", value_vars=value_cols,
                    var_name="Способ", value_name="Важность",
                )
                fig = px.bar(
                    long, x="Важность", y="feature", color="Способ",
                    orientation="h", barmode="group",
                    labels={"feature": ""},
                )
                fig.update_layout(height=520, margin=dict(t=20, b=20),
                                  yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, use_container_width=True)
                st.caption(
                    "model_gain считается по обучению, permutation и shap — по данным, "
                    "которых модель не видела. Совпадение верхних строк говорит "
                    "об устойчивости; признак, важный только по gain, — признак "
                    "переобучения."
                )

        with right:
            st.markdown("**Как прогноз зависит от значения признака**")
            if table_available("mart", "partial_dependence"):
                pdp = query("SELECT * FROM mart.partial_dependence")
                if not pdp.empty:
                    feature = st.selectbox("Признак", sorted(pdp["feature"].unique()))
                    subset = pdp[pdp["feature"] == feature].sort_values("value")
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=subset["value"], y=subset["p75"], line=dict(width=0),
                        showlegend=False, hoverinfo="skip",
                    ))
                    fig.add_trace(go.Scatter(
                        x=subset["value"], y=subset["p25"], fill="tonexty",
                        fillcolor=PALETTE["band"], line=dict(width=0),
                        name="25-75 перцентиль",
                    ))
                    fig.add_trace(go.Scatter(
                        x=subset["value"], y=subset["mean_prediction"],
                        line=dict(color=PALETTE["forecast"], width=3),
                        name="Средний прогноз",
                    ))
                    fig.update_layout(height=320, margin=dict(t=20, b=20),
                                      xaxis_title=feature, yaxis_title="Прогноз",
                                      legend=dict(orientation="h", y=1.15))
                    st.plotly_chart(fig, use_container_width=True)

            st.markdown("**Устойчивость важности между сезонами**")
            if table_available("mart", "importance_period_diff"):
                diff = query("SELECT * FROM mart.importance_period_diff LIMIT 10")
                st.dataframe(diff.round(1), use_container_width=True, hide_index=True)
                st.caption(
                    "rank_spread — насколько сильно место признака меняется между "
                    "сезонами. Большой разброс означает, что единая модель на весь "
                    "год компромиссна, и частое переобучение оправдано."
                )

    st.divider()
    st.markdown("**Объяснить конкретный прогноз**")
    st.caption(
        "Выберите дату, категорию и район — система покажет вклад "
        "каждого признака в полученное число."
    )

    if table_available("mart", "feature_matrix") and not production.empty:
        c1, c2, c3, c4 = st.columns(4)
        available_dates = query(
            "SELECT DISTINCT date FROM mart.feature_matrix "
            "WHERE y IS NOT NULL ORDER BY date DESC LIMIT 120"
        )
        with c1:
            pick_date = st.selectbox(
                "Дата", available_dates["date"],
                format_func=lambda d: pd.Timestamp(d).strftime("%d.%m.%Y"),
            )
        with c2:
            pick_group = st.selectbox(
                "Категория", list(CFG.complaint_groups.keys()), format_func=group_label
            )
        with c3:
            pick_borough = st.selectbox("Район", CFG.boroughs)
        with c4:
            pick_horizon = st.number_input(
                "Горизонт, дней", 1, int(CFG.get("target.horizon_days", 7)), 1
            )

        if st.button("Объяснить"):
            from src.explain.pipeline import explain_prediction

            con = connect(CFG, read_only=False)
            try:
                with st.spinner("Считаем вклады признаков..."):
                    result = explain_prediction(
                        con, str(pd.Timestamp(pick_date).date()),
                        pick_group, pick_borough, int(pick_horizon), CFG,
                    )
                m1, m2 = st.columns(2)
                m1.metric("Прогноз модели", f"{result['prediction']:.1f}")
                if result["actual"] is not None:
                    m2.metric(
                        "Факт", f"{result['actual']:.0f}",
                        delta=f"{result['prediction'] - result['actual']:+.1f}",
                    )

                contributions = result["contributions"]
                if contributions is not None and not contributions.empty:
                    fig = px.bar(
                        contributions.sort_values("contribution"),
                        x="contribution", y="feature", orientation="h",
                        color="contribution", color_continuous_scale="RdBu_r",
                        color_continuous_midpoint=0,
                        labels={"contribution": "Вклад", "feature": ""},
                        hover_data=["value"],
                    )
                    fig.update_layout(height=420, margin=dict(t=20, b=20),
                                      coloraxis_showscale=False)
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(
                        "Модель обучена с пуассоновской целевой функцией, поэтому "
                        "вклады складываются в логарифмической шкале: базовое "
                        f"значение {result['base_value']:.2f} плюс сумма вкладов "
                        "даёт логарифм прогноза."
                    )
                else:
                    st.warning("SHAP недоступен для этой модели")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Не удалось построить объяснение: {exc}")
            finally:
                con.close()


# ===========================================================================
# 4. Состояние системы
# ===========================================================================

with tab_health:
    st.subheader("Не сломалось ли что-нибудь")

    quality = query("SELECT * FROM service.quality_log ORDER BY evaluated_at DESC LIMIT 30")
    if quality.empty:
        st.info("Мониторинг ещё не запускался. Выполните `make monitor`.")
    else:
        latest = quality.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Проверка", pd.Timestamp(latest["evaluated_at"]).strftime("%d.%m %H:%M"))
        if pd.notna(latest["live_mae"]):
            c2.metric(
                "MAE на факте", f"{latest['live_mae']:.1f}",
                delta=(f"{latest['degradation_pct']:+.1f}% к валидации"
                       if pd.notna(latest["degradation_pct"]) else None),
                delta_color="inverse",
            )
        else:
            c2.metric("MAE на факте", "нет данных")
        c3.metric("Сопоставлено прогнозов", int(latest["n_observations"]))
        c4.metric(
            "Переобучение",
            "требуется" if latest["retrain_triggered"] else "не требуется",
        )

        if latest["retrain_triggered"]:
            st.error(f"Сработало правило переобучения: {latest['trigger_reason']}")
        else:
            st.success(f"Правила переобучения не сработали: {latest['trigger_reason']}")

        if quality["live_mae"].notna().any():
            fig = px.line(
                quality.sort_values("evaluated_at"),
                x="evaluated_at", y=["live_mae", "reference_mae"],
                labels={"value": "MAE", "evaluated_at": "", "variable": ""},
            )
            fig.update_layout(height=280, margin=dict(t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("**Дрейф распределений входных данных**")
    drift = query("""
        SELECT * FROM service.drift_log
        WHERE checked_at = (SELECT max(checked_at) FROM service.drift_log)
        ORDER BY psi DESC
    """)
    if drift.empty:
        st.info("Проверка дрейфа не запускалась")
    else:
        alerts = int((drift["severity"] == "alert").sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Признаков отслеживается", len(drift))
        c2.metric("Существенный дрейф", alerts)
        c3.metric("Доля", f"{alerts / max(len(drift), 1):.0%}")

        top = drift.head(15)
        fig = px.bar(
            top.sort_values("psi"), x="psi", y="feature", orientation="h",
            color="severity",
            color_discrete_map={"alert": PALETTE["alert"], "warning": PALETTE["forecast"],
                                "ok": PALETTE["ok"]},
            labels={"psi": "PSI", "feature": "", "severity": ""},
        )
        fig.add_vline(x=float(CFG.get("monitoring.drift.psi_alert", 0.25)),
                      line_dash="dash", line_color=PALETTE["alert"])
        fig.update_layout(height=440, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Эталон — тот же календарный период прошлых лет, а не предыдущий месяц: "
            "иначе каждую осень детектор рапортовал бы о дрейфе температуры, "
            "хотя это просто смена сезона."
        )

    st.divider()
    st.markdown("**Где именно изменились данные**")
    st.caption(
        "Объединённое по всем категориям распределение маскирует локальные "
        "сдвиги: всплеск в одной категории — это шестая часть строк, и на "
        "общем распределении он почти не виден. Поэтому дрейф считается "
        "отдельно по каждой категории."
    )
    if table_available("mart", "drift_by_segment"):
        segments = query("SELECT * FROM mart.drift_by_segment")
        if not segments.empty:
            summary = (
                segments.assign(alert=segments["severity"].eq("alert"))
                .groupby("segment")
                .agg(признаков=("feature", "count"),
                     тревог=("alert", "sum"),
                     доля=("alert", "mean"),
                     макс_PSI=("psi", "max"))
                .reset_index()
                .sort_values("доля", ascending=False)
            )
            summary["Категория"] = summary["segment"].map(group_label)
            fig = px.bar(
                summary, x="доля", y="Категория", orientation="h",
                color="доля", color_continuous_scale="Oranges",
                labels={"доля": "Доля признаков с тревогой"},
            )
            fig.add_vline(
                x=float(CFG.get("monitoring.quality.retrain_rules.segment_drift_share", 0.25)),
                line_dash="dash", line_color=PALETTE["alert"],
                annotation_text="порог переобучения",
            )
            fig.update_layout(height=300, margin=dict(t=30, b=20), coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(
                summary[["Категория", "признаков", "тревог", "доля", "макс_PSI"]].round(3),
                use_container_width=True, hide_index=True,
            )
    else:
        st.info("Посегментный дрейф не рассчитывался. Выполните `make monitor`.")

    st.divider()
    st.markdown("**Реестр версий модели**")
    registry = query("""
        SELECT model_id, created_at, model_name, stage, n_features,
               cv_mae, holdout_mae, improvement_pct
        FROM service.model_registry ORDER BY created_at DESC LIMIT 15
    """)
    if not registry.empty:
        st.dataframe(registry.round(3), use_container_width=True, hide_index=True)
        st.caption(
            "Стадии: candidate — обучена, но не в эксплуатации · production — "
            "текущая · archived — вытеснена новой версией · rolled_back — "
            "выведена из-за ухудшения качества."
        )


# ===========================================================================
# 5. Данные
# ===========================================================================

with tab_exp:
    st.subheader("Журнал экспериментов")
    st.caption(
        "Каждая обученная конфигурация записывается с параметрами, версией "
        "данных и метриками. Версия данных — хеш содержимого витрины: без неё "
        "метрики двух запусков несравнимы, потому что между ними могла "
        "догрузиться новая история."
    )

    experiments = query("""
        SELECT experiment_id, created_at, model_name, cv_mae, cv_rmse, cv_mape,
               data_version, seed, duration_sec, params
        FROM service.experiments
        ORDER BY cv_mae ASC NULLS LAST
        LIMIT 200
    """)

    if experiments.empty:
        st.info("Экспериментов пока нет. Выполните `make train` или `make tune`.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Всего экспериментов", len(experiments))
        c2.metric("Лучший MAE", f"{experiments['cv_mae'].min():.3f}")
        c3.metric("Версий данных", experiments["data_version"].nunique())
        c4.metric("Суммарно обучения", f"{experiments['duration_sec'].sum() / 60:.0f} мин")

        st.markdown("**Сравнение экспериментов**")
        fig = px.scatter(
            experiments, x="created_at", y="cv_mae",
            color="model_name", size="duration_sec",
            hover_data=["experiment_id", "cv_mape", "data_version", "seed"],
            labels={"created_at": "", "cv_mae": "MAE (кросс-валидация)",
                    "model_name": "Модель"},
        )
        best = experiments["cv_mae"].min()
        fig.add_hline(y=best, line_dash="dash", line_color=PALETTE["ok"],
                      annotation_text=f"лучший: {best:.3f}")
        fig.update_layout(height=380, margin=dict(t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

        view = experiments.drop(columns=["params"]).rename(columns={
            "experiment_id": "Эксперимент", "created_at": "Когда",
            "model_name": "Модель", "cv_mae": "MAE", "cv_rmse": "RMSE",
            "cv_mape": "MAPE, %", "data_version": "Версия данных",
            "seed": "Зерно", "duration_sec": "Секунд",
        })
        st.dataframe(view.round(3), use_container_width=True, hide_index=True)

        st.markdown("**Конфигурация выбранного эксперимента**")
        st.caption(
            "По идентификатору эксперимента поднимается его конфигурация, "
            "и обучение воспроизводится командой "
            "`python -m src.cli reproduce <идентификатор>`."
        )
        chosen = st.selectbox("Эксперимент", experiments["experiment_id"])
        record = experiments[experiments["experiment_id"] == chosen].iloc[0]
        c1, c2 = st.columns([2, 3])
        with c1:
            st.write({
                "модель": record["model_name"],
                "MAE": round(float(record["cv_mae"]), 4) if pd.notna(record["cv_mae"]) else None,
                "версия данных": record["data_version"],
                "случайное зерно": int(record["seed"]) if pd.notna(record["seed"]) else None,
            })
        with c2:
            st.code(record["params"] or "{}", language="json")


with tab_data:
    st.subheader("Откуда данные и всё ли с ними в порядке")

    runs = query("""
        SELECT source, started_at, status, mode, rows_fetched, rows_inserted,
               rows_duplicated, requests_made, retries_made, duration_seconds,
               error_message
        FROM service.ingestion_log ORDER BY started_at DESC LIMIT 20
    """)
    if runs.empty:
        st.info("Загрузки ещё не выполнялись")
    else:
        last_ok = runs[runs["status"] == "success"]
        c1, c2, c3 = st.columns(3)
        if not last_ok.empty:
            c1.metric(
                "Последняя успешная загрузка",
                pd.Timestamp(last_ok.iloc[0]["started_at"]).strftime("%d.%m %H:%M"),
            )
        c2.metric("Запусков в журнале", len(runs))
        failed = int((runs["status"] == "failed").sum())
        c3.metric("Из них неудачных", failed)

        st.markdown("**Журнал загрузок**")
        st.dataframe(runs, use_container_width=True, hide_index=True)

    st.markdown("**Проверки качества данных**")
    checks = query("""
        SELECT checked_at, layer, table_name, check_name, passed, observed, details
        FROM service.data_quality_checks
        WHERE checked_at = (SELECT max(checked_at) FROM service.data_quality_checks)
           OR checked_at >= (SELECT max(checked_at) FROM service.data_quality_checks)
                             - INTERVAL '10 minutes'
        ORDER BY checked_at DESC
    """)
    if not checks.empty:
        failed_checks = checks[~checks["passed"]]
        if failed_checks.empty:
            st.success(f"Все проверки пройдены ({len(checks)} шт.)")
        else:
            st.error(f"Не пройдено проверок: {len(failed_checks)}")
        st.dataframe(checks, use_container_width=True, hide_index=True)

    st.markdown("**Проверка на утечку целевой переменной**")
    # Три проверки пишутся с разными отметками времени, поэтому берётся
    # последний результат каждой проверки, а не строки с максимальным временем.
    leakage = query("""
        SELECT check_name, passed, observed, details
        FROM service.data_quality_checks
        WHERE check_name LIKE 'leakage_%'
        QUALIFY row_number() OVER (PARTITION BY check_name ORDER BY checked_at DESC) = 1
        ORDER BY check_name
    """)
    if leakage.empty:
        st.info("Проверки на утечку не выполнялись")
    else:
        for _, check in leakage.iterrows():
            icon = "✅" if check["passed"] else "❌"
            st.markdown(f"{icon} **{check['check_name']}** — {check['details']}")
            st.caption(f"Наблюдалось: {check['observed']}")

    st.markdown("**Объём накопленных данных**")
    volumes = query("""
        SELECT 'raw.nyc311_requests' AS таблица, count(*) AS строк FROM raw.nyc311_requests
        UNION ALL SELECT 'raw.weather_daily', count(*) FROM raw.weather_daily
        UNION ALL SELECT 'staging.requests_clean', count(*) FROM staging.requests_clean
        UNION ALL SELECT 'staging.daily_counts', count(*) FROM staging.daily_counts
        UNION ALL SELECT 'mart.feature_matrix', count(*) FROM mart.feature_matrix
    """)
    st.dataframe(volumes, use_container_width=True, hide_index=True)

st.caption(
    f"Данные обновлены: {datetime.now():%d.%m.%Y %H:%M}. "
    f"Источники: NYC Open Data (311 Service Requests), Open-Meteo."
)
