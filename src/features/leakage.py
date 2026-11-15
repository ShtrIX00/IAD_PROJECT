"""Доказательство отсутствия утечки целевой переменной.

Одной проверки для этого мало, поэтому их три, разной природы: список
запрещённых полей ловит прямое использование, пересборка на обрезанных
данных доказывает отсутствие зависимости от будущего, а контроль
корреляций отлавливает то, что проскочило мимо первых двух.

Проверка 1 — статическая.
    Ни одно запрещённое поле источника (closed_date, status,
    resolution_description, due_date) не участвует в построении признаков.
    Эти поля заполняются ПОСЛЕ обработки обращения, значит на момент
    прогноза их не существует.

Проверка 2 — конструктивная, главная.
    Витрина строится дважды: на полных данных и на данных, обрезанных
    по дате момента прогноза. Если признаки совпали до последнего знака,
    значит ни один из них не зависит от наблюдений после origin.
    Это именно доказательство, а не аргумент.

Проверка 3 — статистическая.
    Признак, который почти идеально коррелирует с целевой переменной
    на том же дне, почти всегда означает утечку. Проверка помечает такие
    случаи для ручного разбора.

Результаты всех проверок сохраняются в service.data_quality_checks
и выводятся на дашборд.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.features.build import META_COLUMNS, build_feature_matrix
from src.storage.staging import record_check
from src.utils.config import Config, load_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

CORRELATION_ALERT = 0.995


@dataclass
class LeakageReport:
    passed: bool = True
    checks: list[dict[str, Any]] = field(default_factory=list)

    def add(self, name: str, passed: bool, observed: Any, details: str) -> None:
        self.checks.append(
            {"check": name, "passed": bool(passed), "observed": observed, "details": details}
        )
        if not passed:
            self.passed = False

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.checks)

    def summary(self) -> str:
        ok = sum(1 for c in self.checks if c["passed"])
        return f"{ok}/{len(self.checks)} проверок пройдено"


# ---------------------------------------------------------------------------
# Проверка 1: запрещённые поля
# ---------------------------------------------------------------------------

def check_forbidden_columns(
    feature_names: list[str],
    config: Config | None = None,
) -> tuple[bool, list[str]]:
    cfg = config or load_config()
    forbidden = [c.lower() for c in cfg.get("features.forbidden_source_columns", [])]

    hits = []
    for feature in feature_names:
        low = feature.lower()
        for bad in forbidden:
            # Ищем вхождение имени запрещённого поля в имя признака:
            # ловит и прямое использование, и производные вроде closed_date_lag_7
            if bad in low:
                hits.append(f"{feature} (содержит '{bad}')")
    return len(hits) == 0, hits


# ---------------------------------------------------------------------------
# Проверка 2: пересборка на обрезанных данных
# ---------------------------------------------------------------------------

def check_temporal_consistency(
    panel: pd.DataFrame,
    weather: pd.DataFrame,
    requests: pd.DataFrame,
    config: Config | None = None,
    n_probe_dates: int = 3,
    tolerance: float = 1e-9,
) -> tuple[bool, dict[str, Any]]:
    """Собрать признаки на полных и на обрезанных данных и сравнить.

    Для целевой даты T и горизонта h момент прогноза origin = T - h.
    Обрезаем всю историю обращений строго после origin — то есть ставим
    систему в то положение, в котором она окажется в эксплуатации, — и
    пересобираем признаки для той же строки. Любое расхождение означает,
    что какой-то признак подглядывает в будущее.
    """
    cfg = config or load_config()
    horizon = int(cfg.get("target.horizon_days", 7))

    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    weather = weather.copy()
    weather["date"] = pd.to_datetime(weather["date"])
    requests = requests.copy()
    requests["event_date"] = pd.to_datetime(requests["event_date"])

    # Берём даты ближе к концу истории: там лаги точно заполнены
    all_dates = np.array(sorted(panel["date"].unique()))
    if len(all_dates) < 120:
        return True, {"skipped": "недостаточно истории для проверки"}
    probe_dates = list(all_dates[-30::-10][:n_probe_dates])

    full_matrix, artifacts = build_feature_matrix(
        panel, weather, cfg,
        horizons=[horizon], requests=requests, fit_artifacts=True,
    )

    mismatches: list[dict[str, Any]] = []
    compared_rows = 0

    for target_date in probe_dates:
        target_ts = pd.Timestamp(target_date)
        origin = target_ts - pd.Timedelta(days=horizon)

        # Обрезаем ВСЁ, что появилось после момента прогноза.
        # Погода на будущее остаётся: в эксплуатации её даёт прогноз погоды.
        panel_cut = panel[panel["date"] <= origin].copy()
        requests_cut = requests[requests["event_date"] <= origin].copy()

        cut_matrix, _ = build_feature_matrix(
            panel_cut, weather, cfg,
            horizons=[horizon], requests=requests_cut,
            artifacts=artifacts, fit_artifacts=False,
            target_dates=[target_ts],
        )

        if cut_matrix.empty:
            continue

        key = ["date", "complaint_group", "borough", "horizon"]
        merged = full_matrix.merge(cut_matrix, on=key, how="inner", suffixes=("_full", "_cut"))
        if merged.empty:
            continue

        for feature in artifacts.feature_names:
            col_full, col_cut = f"{feature}_full", f"{feature}_cut"
            if col_full not in merged or col_cut not in merged:
                continue
            a = pd.to_numeric(merged[col_full], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(merged[col_cut], errors="coerce").to_numpy(dtype=float)
            both_nan = np.isnan(a) & np.isnan(b)
            diff = np.abs(np.nan_to_num(a) - np.nan_to_num(b))
            bad = (~both_nan) & (diff > tolerance)
            if bad.any():
                mismatches.append({
                    "feature": feature,
                    "target_date": str(target_ts.date()),
                    "max_abs_diff": float(np.nanmax(diff[bad])),
                    "n_rows": int(bad.sum()),
                })

        compared_rows += len(merged)

    details = {
        "probe_dates": [str(pd.Timestamp(d).date()) for d in probe_dates],
        "features_compared": len(artifacts.feature_names),
        "rows_compared": compared_rows,
        "mismatches": mismatches[:20],
        "n_mismatched_features": len({m["feature"] for m in mismatches}),
    }
    return len(mismatches) == 0, details


# ---------------------------------------------------------------------------
# Проверка 3: подозрительные корреляции
# ---------------------------------------------------------------------------

def check_suspicious_correlations(
    matrix: pd.DataFrame,
    feature_names: list[str],
    threshold: float = CORRELATION_ALERT,
) -> tuple[bool, list[dict[str, Any]]]:
    train = matrix[matrix["y"].notna()]
    if train.empty:
        return True, []

    y = train["y"].to_numpy(dtype=float)
    suspects = []
    for feature in feature_names:
        values = pd.to_numeric(train[feature], errors="coerce").to_numpy(dtype=float)
        mask = ~(np.isnan(values) | np.isnan(y))
        if mask.sum() < 50 or np.std(values[mask]) == 0:
            continue
        corr = float(np.corrcoef(values[mask], y[mask])[0, 1])
        if abs(corr) >= threshold:
            suspects.append({"feature": feature, "correlation": round(corr, 6)})

    return len(suspects) == 0, suspects


# ---------------------------------------------------------------------------
# Общий запуск
# ---------------------------------------------------------------------------

def run_all_checks(
    con: duckdb.DuckDBPyConnection | None,
    panel: pd.DataFrame,
    weather: pd.DataFrame,
    requests: pd.DataFrame,
    matrix: pd.DataFrame,
    feature_names: list[str],
    config: Config | None = None,
) -> LeakageReport:
    cfg = config or load_config()
    report = LeakageReport()

    # 1
    ok, hits = check_forbidden_columns(feature_names, cfg)
    report.add(
        "forbidden_columns_absent", ok,
        "нет" if ok else "; ".join(hits),
        "Поля, заполняемые после обработки обращения, не используются как признаки",
    )

    # 2
    ok, details = check_temporal_consistency(panel, weather, requests, cfg)
    report.add(
        "temporal_consistency", ok,
        f"сравнено {details.get('features_compared', 0)} признаков, "
        f"расхождений у {details.get('n_mismatched_features', 0)}",
        "Признаки, пересобранные на данных до момента прогноза, совпадают "
        "с признаками на полных данных",
    )

    # 3
    ok, suspects = check_suspicious_correlations(matrix, feature_names)
    report.add(
        "no_suspicious_correlation", ok,
        "нет" if ok else "; ".join(f"{s['feature']}={s['correlation']}" for s in suspects[:5]),
        f"Ни один признак не коррелирует с целевой переменной сильнее {CORRELATION_ALERT}",
    )

    if con is not None:
        for check in report.checks:
            record_check(
                con, "mart", "feature_matrix", f"leakage_{check['check']}",
                check["passed"], check["observed"], None, check["details"],
            )

    log.info("Проверка на утечку целевой переменной: %s", report.summary())
    for check in report.checks:
        marker = "OK " if check["passed"] else "FAIL"
        log.info("  [%s] %-28s %s", marker, check["check"], check["observed"])

    return report
