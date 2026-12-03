"""Точка входа системы.

Весь конвейер выполняется одной командой или последовательностью команд,
без ручного копирования файлов между шагами.

Примеры:
    python -m src.cli init
    python -m src.cli ingest --synthetic --history-days 1095
    python -m src.cli ingest                 # боевой режим: реальные API
    python -m src.cli staging
    python -m src.cli features
    python -m src.cli train
    python -m src.cli predict
    python -m src.cli explain
    python -m src.cli monitor
    python -m src.cli run-all --synthetic    # весь конвейер целиком
    python -m src.cli demo-drift             # демонстрация реакции на дрейф
    python -m src.cli explain-one --date 2026-11-20 --group heating --borough BRONX
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime

import pandas as pd

from src.storage.database import init_database, session
from src.utils.config import load_config
from src.utils.logging_setup import get_logger, setup_logging

log = get_logger(__name__)


def _print_block(title: str, payload) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    if isinstance(payload, pd.DataFrame):
        if payload.empty:
            print("(пусто)")
        else:
            print(payload.to_string(index=False, max_rows=40))
    elif isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, pd.DataFrame):
                print(f"\n-- {key} --")
                print(value.to_string(index=False, max_rows=25))
            else:
                print(f"  {key}: {value}")
    else:
        print(payload)


# ===========================================================================
# Команды
# ===========================================================================

def cmd_init(args) -> None:
    path = init_database()
    _print_block("Инициализация", {"база данных": path})


def cmd_ingest(args) -> None:
    cfg = load_config()
    from src.ingest import nyc311, synthetic
    from src.ingest import weather as weather_src

    with session(cfg) as con:
        if args.synthetic:
            log.info("Режим: синтетические данные")
            requests, weather = synthetic.generate_all(
                cfg,
                history_days=args.history_days,
                seed=args.seed,
                inject_drift=args.inject_drift,
            )
            result = {
                "nyc311": nyc311.load_synthetic(con, requests, cfg),
                "weather": weather_src.load_synthetic(con, weather, cfg),
            }
        else:
            log.info("Режим: загрузка из внешних источников")
            result = {
                "nyc311": nyc311.ingest(con, cfg, max_pages=args.max_pages),
                "weather": weather_src.ingest(con, cfg),
            }

        from src.ingest.run_log import read_log
        _print_block("Загрузка данных", result)
        _print_block("Журнал загрузок (последние записи)", read_log(con, limit=10))


def cmd_staging(args) -> None:
    cfg = load_config()
    from src.storage.staging import run_staging

    with session(cfg) as con:
        result = run_staging(con, cfg)
        checks = con.execute("""
            SELECT table_name, check_name, passed, observed
            FROM service.data_quality_checks
            WHERE checked_at >= now() - INTERVAL '5 minutes'
            ORDER BY checked_at
        """).fetch_df()
        _print_block("Очистка и контроль качества", result)
        _print_block("Проверки качества данных", checks)


def cmd_features(args) -> None:
    cfg = load_config()
    from src.features.pipeline import build_mart

    with session(cfg) as con:
        result = build_mart(con, cfg, run_leakage_checks=not args.skip_leakage_checks)
        _print_block("Витрина признаков", result)
        if result.get("leakage_passed") is False:
            sys.exit(2)


def cmd_train(args) -> None:
    cfg = load_config()
    from src.models.train import train_all

    with session(cfg) as con:
        result = train_all(
            con, cfg,
            do_feature_selection=not args.no_feature_selection,
            auto_promote=not args.no_promote,
        )
        _print_block("Сравнение моделей", result["comparison"])
        _print_block("Итог обучения", {
            "лучшая модель": result["best_model"],
            "идентификатор версии": result["model_id"],
            "MAE (кросс-валидация)": round(result["cv_metrics"]["MAE"], 3),
            "MAPE (кросс-валидация)": f"{result['cv_metrics']['MAPE']:.1f}%",
            "MAE базовой модели": round(result["baseline_mae"], 3),
            "прирост над базовой": f"{result['improvement_pct']:.1f}%",
            "MAE на отложенной выборке": (
                round(result["holdout_metrics"]["MAE"], 3)
                if result["holdout_metrics"] else "не считалась"
            ),
            "признаков использовано": result["n_features"],
            "версия данных": result["data_version"],
            "вывод в эксплуатацию": result["promotion"],
        })
        _print_block("Что это значит для пользователя", result["user_explanation"])


def cmd_predict(args) -> None:
    cfg = load_config()
    from src.models.predict import forecast

    origin = date.fromisoformat(args.origin) if args.origin else None
    with session(cfg) as con:
        result = forecast(con, cfg, origin=origin, model_id=args.model_id)
        if result.empty:
            return
        summary = (
            result.groupby(["date", "complaint_group"], as_index=False)
            .agg(прогноз=("y_pred", "sum"), бригад=("brigades_needed", "sum"))
            .round(1)
        )
        _print_block("Прогноз по городу (сумма по районам)", summary)


def cmd_explain(args) -> None:
    cfg = load_config()
    from src.explain.pipeline import run_explainability

    with session(cfg) as con:
        result = run_explainability(con, cfg, model_id=args.model_id)
        _print_block("Интерпретируемость", result)


def cmd_explain_one(args) -> None:
    cfg = load_config()
    from src.explain.pipeline import explain_prediction

    with session(cfg) as con:
        result = explain_prediction(
            con, args.date, args.group, args.borough, args.horizon, cfg, args.model_id
        )
        contributions = result.pop("contributions")
        _print_block("Объяснение прогноза", result)
        if contributions is not None and not contributions.empty:
            view = contributions[["feature", "value", "contribution", "direction"]].copy()
            view["value"] = view["value"].round(3)
            view["contribution"] = view["contribution"].round(4)
            _print_block("Вклад признаков", view)


def cmd_monitor(args) -> None:
    cfg = load_config()
    from src.models.train import feature_columns, load_matrix
    from src.monitoring import drift as D
    from src.monitoring import quality as Q

    with session(cfg) as con:
        matrix = load_matrix(con, cfg)
        features = feature_columns(matrix)

        drift_table = D.detect(con, matrix, features, cfg)
        segment_drift = D.detect_by_segment(con, matrix, features, cfg)

        result = Q.evaluate(con, cfg, drift_table=drift_table, segment_drift=segment_drift)
        _print_block("Мониторинг качества", result)

        if not drift_table.empty:
            top = drift_table.head(12)[["feature", "psi", "ks_pvalue", "severity"]].round(4)
            _print_block("Дрейф признаков (топ по PSI)", top)

        if not segment_drift.empty:
            by_segment = (
                segment_drift.assign(alert=segment_drift["severity"].eq("alert"))
                .groupby("segment")
                .agg(признаков=("feature", "count"),
                     тревог=("alert", "sum"),
                     доля=("alert", "mean"),
                     макс_psi=("psi", "max"))
                .round(3)
                .sort_values("доля", ascending=False)
            )
            _print_block("Дрейф по категориям обращений", by_segment.reset_index())

        if result.get("retrain_triggered") and args.auto_retrain:
            log.warning("Запускается переобучение по правилу мониторинга")
            from src.features.pipeline import build_mart
            from src.models.train import train_all
            build_mart(con, cfg)
            retrain = train_all(con, cfg)
            _print_block("Результат переобучения", {
                "новая версия": retrain["model_id"],
                "MAE": round(retrain["cv_metrics"]["MAE"], 3),
                "вывод в эксплуатацию": retrain["promotion"],
            })


def cmd_rollback(args) -> None:
    cfg = load_config()
    from src.models import registry as R
    from src.monitoring import quality as Q

    with session(cfg) as con:
        if args.force:
            result = R.rollback(con, reason=args.reason or "ручной откат", config=cfg)
        else:
            result = Q.check_rollback(con, cfg)
        _print_block("Откат версии модели", result)
        _print_block("Реестр моделей", R.list_versions(con, limit=10))


def cmd_registry(args) -> None:
    cfg = load_config()
    from src.models import registry as R

    with session(cfg) as con:
        _print_block("Реестр версий моделей", R.list_versions(con, limit=args.limit))
        experiments = con.execute(
            "SELECT experiment_id, created_at, model_name, cv_mae, cv_mape, "
            "data_version, seed, duration_sec FROM service.experiments "
            "ORDER BY created_at DESC LIMIT ?", [args.limit]
        ).fetch_df()
        _print_block("Журнал экспериментов", experiments)


def cmd_run_all(args) -> None:
    """Весь конвейер одной командой."""
    started = datetime.now()
    cmd_ingest(args)
    cmd_staging(args)
    cmd_features(args)
    cmd_train(args)
    cmd_predict(args)
    if not args.skip_explain:
        cmd_explain(args)
    cmd_monitor(args)
    _print_block("Конвейер завершён", {
        "длительность": str(datetime.now() - started).split(".")[0],
    })


def cmd_demo_drift(args) -> None:
    """Демонстрация реакции системы на ухудшение качества.

    В данные вносится управляемый сдвиг, система его обнаруживает,
    фиксирует деградацию качества и запускает переобучение по правилу.
    """
    cfg = load_config()
    from src.features.pipeline import build_mart
    from src.ingest import nyc311, synthetic
    from src.ingest import weather as weather_src
    from src.models.train import feature_columns, load_matrix, train_all
    from src.monitoring import drift as D
    from src.monitoring import quality as Q
    from src.storage.staging import run_staging

    from src.models.predict import backfill

    print("\nШАГ 1. Исходное состояние: модель в эксплуатации, качество в норме")
    with session(cfg) as con:
        matrix = load_matrix(con, cfg)
        features = feature_columns(matrix)
        before = D.detect(con, matrix, features, cfg)
        before_segments = D.detect_by_segment(con, matrix, features, cfg, persist=False)

        # Восстанавливаем прогнозы, которые система выдала бы за последний
        # месяц: без них мониторингу не с чем сравнивать факт
        backfill(con, cfg, days=28)
        baseline_decision = Q.evaluate(
            con, cfg, drift_table=before, segment_drift=before_segments
        )

        worst_before = D.worst_segment_share(before_segments)
        _print_block("До вмешательства", {
            "доля признаков с тревогой": f"{D.drift_share(before):.1%}",
            "худший сегмент": f"{worst_before[0]} ({worst_before[1]:.0%})",
            "MAE на факте": round(baseline_decision["live_metrics"].get("MAE", float("nan")), 2),
            "переобучение требуется": baseline_decision["retrain_triggered"],
        })

    print("\nШАГ 2. В данные вносится сдвиг: всплеск обращений по отоплению в 2.5 раза")
    requests, weather = synthetic.generate_all(
        cfg, history_days=args.history_days, seed=args.seed, inject_drift=True
    )
    with session(cfg) as con:
        # Полная замена сырых данных: прежние записи с теми же ключами
        # иначе остались бы и смазали картину
        con.execute("DROP TABLE IF EXISTS raw.nyc311_requests")
        con.execute("DROP TABLE IF EXISTS raw.weather_daily")
        con.execute("DELETE FROM service.watermarks")
        nyc311.load_synthetic(con, requests, cfg)
        weather_src.load_synthetic(con, weather, cfg)
        run_staging(con, cfg)
        build_mart(con, cfg, run_leakage_checks=False)

    print("\nШАГ 3. Система обнаруживает изменение и принимает решение")
    with session(cfg) as con:
        matrix = load_matrix(con, cfg)
        features = feature_columns(matrix)
        after = D.detect(con, matrix, features, cfg)
        after_segments = D.detect_by_segment(con, matrix, features, cfg)

        # Модель осталась прежней — она обучена ДО сдвига. Смотрим,
        # как её прогнозы расходятся с новым фактом.
        backfill(con, cfg, days=28)
        decision = Q.evaluate(
            con, cfg, drift_table=after, segment_drift=after_segments
        )

        if not after_segments.empty:
            by_segment = (
                after_segments.assign(alert=after_segments["severity"].eq("alert"))
                .groupby("segment")
                .agg(тревог=("alert", "sum"), доля=("alert", "mean"), макс_psi=("psi", "max"))
                .round(3).sort_values("доля", ascending=False)
            )
            _print_block("Дрейф по категориям после вмешательства", by_segment.reset_index())

        _print_block("Решение системы", {
            "MAE на факте до сдвига": round(
                baseline_decision["live_metrics"].get("MAE", float("nan")), 2),
            "MAE на факте после сдвига": round(
                decision["live_metrics"].get("MAE", float("nan")), 2),
            "отклонение от валидационного": (
                f"{decision['degradation_pct']:+.1f}%"
                if decision.get("degradation_pct") is not None else "нет данных"),
            "переобучение требуется": decision["retrain_triggered"],
            "причина": decision["reason"],
        })

        if decision.get("retrain_triggered"):
            print("\nШАГ 4. Переобучение по сработавшему правилу")
            result = train_all(con, cfg)
            promotion = result["promotion"]
            _print_block("Новая версия модели", {
                "версия": result["model_id"],
                "MAE (кросс-валидация)": round(result["cv_metrics"]["MAE"], 3),
                "MAE (отложенная выборка)": (
                    round(result["holdout_metrics"]["MAE"], 3)
                    if result["holdout_metrics"] else "не считалась"),
                "прирост к базовой": f"{result['improvement_pct']:.1f}%",
                "выведена в эксплуатацию": promotion.get("promoted"),
                "решение": promotion.get("reason"),
            })

            print("\nШАГ 5. Что произошло и почему это правильно\n")
            if promotion.get("promoted"):
                print(
                    "  Новая версия заметно лучше прежней и выведена в эксплуатацию.\n"
                    "  Предыдущая переведена в архив — к ней можно вернуться\n"
                    "  командой `make rollback`."
                )
            else:
                print(
                    "  Система обнаружила изменение, переобучилась — и отказалась\n"
                    "  менять версию в эксплуатации. Это не сбой, а работа правила\n"
                    "  вывода.\n\n"
                    "  Причина содержательная: в истории всего полтора месяца нового\n"
                    "  режима против трёх лет старого. Переобучение на такой выборке\n"
                    "  почти не меняет модель, и прирост не дотягивает до порога.\n"
                    "  Менять эксплуатируемую версию на неотличимую — лишний риск\n"
                    "  без выигрыша.\n\n"
                    "  Правильная реакция системы: продолжать работать на прежней\n"
                    "  версии, держать тревогу активной и переобучиться снова, когда\n"
                    "  данных нового режима накопится достаточно. Именно это и\n"
                    "  произойдёт при следующем запуске мониторинга по расписанию."
                )
        else:
            print("\nПравило не сработало: по порогам из конфигурации "
                  "изменение не признано существенным.")


def cmd_tune(args) -> None:
    cfg = load_config()
    from src.models.tuning import tune

    with session(cfg) as con:
        result = tune(
            con, cfg,
            model_names=args.models.split(",") if args.models else ["lightgbm"],
            n_trials=args.trials,
            timeout_seconds=args.timeout,
        )
        for name, info in result["models"].items():
            _print_block(f"Подбор гиперпараметров: {name}", {
                "движок": result["backend"],
                "испытаний": info["n_trials"],
                "лучший MAE": round(info["best_mae"], 4),
                "лучшие параметры": json.dumps(
                    info["best_params"], ensure_ascii=False, indent=2),
            })
            _print_block("Все испытания (лучшие сверху)",
                         info["trials"].head(15)[
                             ["experiment_id", "MAE", "MAPE", "seconds"]].round(3))
        print("\nЧтобы применить найденные параметры, перенесите их "
              "в config/config.yaml и выполните: make train")


def cmd_reproduce(args) -> None:
    cfg = load_config()
    from src.models.tuning import reproduce

    with session(cfg) as con:
        result = reproduce(con, args.experiment_id, cfg)
        params = result.pop("params")
        _print_block("Воспроизведение эксперимента", result)
        _print_block("Конфигурация", json.dumps(params, ensure_ascii=False, indent=2))


def cmd_dashboard(args) -> None:
    import subprocess

    cfg = load_config()
    app = cfg.root / "src" / "dashboard" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app),
           "--server.port", str(args.port), "--server.address", args.host]
    print("Запуск дашборда:", " ".join(cmd))
    subprocess.run(cmd, check=False)


# ===========================================================================
# Разбор аргументов
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="civic311",
        description="Прогнозно-аналитическая система: обращения граждан",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--log-level", default=None, help="DEBUG | INFO | WARNING")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_ingest_args(p):
        p.add_argument("--synthetic", action="store_true",
                       help="сгенерировать синтетические данные вместо обращения к API")
        p.add_argument("--history-days", type=int, default=None,
                       help="глубина синтетической истории в днях")
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--inject-drift", action="store_true",
                       help="внести сдвиг распределения (для демонстрации мониторинга)")
        p.add_argument("--max-pages", type=int, default=None,
                       help="предел страниц за запуск при загрузке из API")

    p = sub.add_parser("init", help="создать схемы и служебные таблицы")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("ingest", help="загрузить данные из источников")
    add_ingest_args(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("staging", help="очистка, типизация, контроль качества")
    p.set_defaults(func=cmd_staging)

    p = sub.add_parser("features", help="собрать витрину признаков")
    p.add_argument("--skip-leakage-checks", action="store_true")
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("train", help="обучить и сравнить модели")
    p.add_argument("--no-feature-selection", action="store_true")
    p.add_argument("--no-promote", action="store_true",
                   help="не выводить лучшую версию в эксплуатацию автоматически")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="построить прогноз")
    p.add_argument("--origin", default=None, help="момент прогноза, YYYY-MM-DD")
    p.add_argument("--model-id", default=None)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("explain", help="рассчитать интерпретируемость")
    p.add_argument("--model-id", default=None)
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("explain-one", help="объяснить один прогноз")
    p.add_argument("--date", required=True)
    p.add_argument("--group", required=True)
    p.add_argument("--borough", required=True)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--model-id", default=None)
    p.set_defaults(func=cmd_explain_one)

    p = sub.add_parser("monitor", help="проверить дрейф и качество модели")
    p.add_argument("--auto-retrain", action="store_true",
                   help="переобучить модель, если сработало правило")
    p.set_defaults(func=cmd_monitor)

    p = sub.add_parser("rollback", help="вернуться к предыдущей версии модели")
    p.add_argument("--force", action="store_true", help="откатить без проверки качества")
    p.add_argument("--reason", default=None)
    p.set_defaults(func=cmd_rollback)

    p = sub.add_parser("registry", help="показать реестр моделей и журнал экспериментов")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_registry)

    p = sub.add_parser("run-all", help="выполнить весь конвейер")
    add_ingest_args(p)
    p.add_argument("--skip-leakage-checks", action="store_true")
    p.add_argument("--skip-explain", action="store_true")
    p.add_argument("--no-feature-selection", action="store_true")
    p.add_argument("--no-promote", action="store_true")
    p.add_argument("--auto-retrain", action="store_true")
    p.add_argument("--origin", default=None)
    p.add_argument("--model-id", default=None)
    p.set_defaults(func=cmd_run_all)

    p = sub.add_parser("demo-drift", help="демонстрация реакции на ухудшение качества")
    p.add_argument("--history-days", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=cmd_demo_drift)

    p = sub.add_parser("tune", help="автоматический подбор гиперпараметров")
    p.add_argument("--models", default="lightgbm",
                   help="через запятую: lightgbm,ridge")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--timeout", type=int, default=None,
                   help="предел времени подбора, секунд")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("reproduce", help="воспроизвести эксперимент из журнала")
    p.add_argument("experiment_id")
    p.set_defaults(func=cmd_reproduce)

    p = sub.add_parser("dashboard", help="запустить дашборд")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--host", default="0.0.0.0")
    p.set_defaults(func=cmd_dashboard)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    try:
        args.func(args)
    except Exception as exc:  # noqa: BLE001
        log.error("Команда завершилась с ошибкой: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
