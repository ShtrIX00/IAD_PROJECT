# Схема архитектуры системы

Источники данных, слои хранения, компоненты обработки, модель прогноза,
средство визуализации и потоки данных между ними.

## Общая схема

```mermaid
flowchart TB
    subgraph SRC["1 · ИСТОЧНИКИ ДАННЫХ"]
        direction LR
        A1["<b>NYC Open Data</b><br/>311 Service Requests<br/>Socrata SODA API<br/><i>текст · геоданные · журнал событий</i>"]
        A2["<b>Open-Meteo</b><br/>REST API<br/><i>архив наблюдений + прогноз</i>"]
    end

    subgraph ING["2 · СБОР ДАННЫХ"]
        direction LR
        B1["Инкрементальная загрузка<br/>по водяному знаку"]
        B2["Идемпотентный upsert<br/>по ключу"]
        B3["Повторы · backoff<br/>Retry-After · таймауты"]
    end

    subgraph RAW["3 · RAW — данные как пришли"]
        direction LR
        C1[("raw.nyc311_requests")]
        C2[("raw.weather_daily")]
    end

    subgraph STG["4 · STAGING — очистка и контроль качества"]
        direction LR
        D1["Типизация<br/>пропуски · аномалии"]
        D2["Свёртка 200+ категорий<br/>в 6 групп"]
        D3[("staging.daily_counts<br/>полная суточная панель")]
    end

    subgraph MART["5 · MART — витрина признаков"]
        direction LR
        E1["<b>origin = target_date − horizon</b><br/>единый код обучения и инференса"]
        E2["лаги · окна · календарь · погода<br/>текст · геоданные · события"]
        E3["Три проверки<br/>на утечку"]
        E4[("mart.feature_matrix")]
    end

    subgraph MODEL["6 · МОДЕЛЬНОЕ ЯДРО"]
        direction LR
        F1["SeasonalNaive<br/><i>базовая</i>"]
        F2["Ridge<br/><i>линейная</i>"]
        F3["LightGBM<br/><i>бустинг</i>"]
        F4["SARIMAX<br/><i>статистическая</i>"]
        F5["Expanding-window CV<br/>+ отложенная выборка"]
    end

    subgraph SERVE["7 · ПРОГНОЗ"]
        G1[("mart.predictions<br/>горизонт 7 суток")]
    end

    subgraph OPT["8 · ДОПОЛНИТЕЛЬНЫЕ КОМПОНЕНТЫ"]
        direction LR
        H["<b>Мониторинг</b><br/>дрейф PSI + КС, общий и по сегментам<br/>качество на факте<br/>правила переобучения,<br/>promote и rollback"]
        I["<b>Интерпретируемость</b><br/>gain · permutation · SHAP<br/>PDP · объяснение прогноза<br/>сопоставление сезонов"]
        T["<b>Подбор и эксперименты</b><br/>Optuna TPE<br/>журнал с версией данных<br/>проверка на отложенной выборке"]
    end

    SVC[("service.*<br/>журнал загрузок · проверки качества<br/>реестр моделей · журнал экспериментов<br/>дрейф · качество")]

    UI["<b>9 · ДАШБОРД (Streamlit)</b><br/>факт + прогноз + качество модели<br/>разрезы: категория × район × период"]

    A1 --> ING
    A2 --> ING
    B1 --> B2 --> B3
    ING --> RAW
    RAW --> STG
    D1 --> D2 --> D3
    STG --> MART
    E1 --> E2 --> E3 --> E4
    MART --> MODEL
    F1 --> F5
    F2 --> F5
    F3 --> F5
    F4 --> F5
    MODEL --> SERVE
    MART -.признаки.-> SERVE
    SERVE --> OPT
    MART -.распределения.-> H
    MODEL -.модель.-> I
    MART -.витрина.-> T
    T -."лучшая конфигурация".-> MODEL
    H -."переобучение / откат".-> MODEL

    ING -.-> SVC
    STG -.-> SVC
    MART -.-> SVC
    MODEL -.-> SVC
    OPT -.-> SVC

    SVC --> UI
    SERVE --> UI
    OPT --> UI

    style SRC fill:#E8EEF4,stroke:#2E5B8A,stroke-width:2px
    style ING fill:#EEF2F6,stroke:#2E5B8A
    style RAW fill:#F7F1E9,stroke:#C77D32
    style STG fill:#F7F1E9,stroke:#C77D32
    style MART fill:#F7F1E9,stroke:#C77D32,stroke-width:2px
    style MODEL fill:#E9F1EC,stroke:#3E7D5A,stroke-width:2px
    style SERVE fill:#E9F1EC,stroke:#3E7D5A
    style OPT fill:#F6ECF2,stroke:#8A5A83,stroke-width:2px
    style SVC fill:#F0F0F0,stroke:#8A8A8A
    style UI fill:#E8EEF4,stroke:#2E5B8A,stroke-width:2px
```

## Потоки данных

| Поток | Откуда | Куда | Чем переносится | Когда |
|---|---|---|---|---|
| Обращения | Socrata SODA API | `raw.nyc311_requests` | `src/ingest/nyc311.py` | ежедневно, инкрементально |
| Погода, факт | Open-Meteo archive | `raw.weather_daily` | `src/ingest/weather.py` | ежедневно, инкрементально |
| Погода, прогноз | Open-Meteo forecast | `raw.weather_daily` | `src/ingest/weather.py` | ежедневно, с перезаписью |
| Очистка | `raw.*` | `staging.*` | `src/storage/staging.py` | после каждой загрузки |
| Агрегация | `staging.requests_clean` | `staging.daily_counts` | `src/storage/staging.py` | после очистки |
| Признаки | `staging.*` | `mart.feature_matrix` | `src/features/build.py` | полная пересборка |
| Обучение | `mart.feature_matrix` | `artifacts/models/*.pkl`, `service.model_registry` | `src/models/train.py` | по правилу переобучения |
| Прогноз | `mart.feature_matrix` + модель | `mart.predictions` | `src/models/predict.py` | ежедневно |
| Факт против прогноза | `mart.predictions` + `staging.daily_counts` | `service.quality_log` | `src/monitoring/quality.py` | ежедневно |
| Дрейф | `mart.feature_matrix` | `service.drift_log` | `src/monitoring/drift.py` | ежедневно |
| Объяснения | модель + `mart.feature_matrix` | `mart.importance_*`, `mart.partial_dependence` | `src/explain/pipeline.py` | после обучения |
| Дрейф по сегментам | `mart.feature_matrix` | `mart.drift_by_segment` | `src/monitoring/drift.py` | ежедневно |
| Подбор гиперпараметров | `mart.feature_matrix` | `service.experiments` | `src/models/tuning.py` | по запросу |
| Отображение | все слои | браузер | `src/dashboard/app.py` | по запросу, кеш 60 мин |

## Слои хранения

Все слои живут в одном файле DuckDB — это сознательное решение в пользу
воспроизводимости развёртывания: проект поднимается одной командой, без
установки сервера БД.

| Схема | Назначение | Принцип |
|---|---|---|
| `raw` | Данные как пришли из источника | Ничего не меняем. Любую логику обработки можно переиграть без повторной выгрузки |
| `staging` | Очищенные, типизированные, агрегированные | Здесь же контроль качества с записью результатов |
| `mart` | Витрина признаков, прогнозы, результаты интерпретируемости | То, что читают модели и дашборд |
| `service` | Журнал загрузок, водяные знаки, проверки качества, реестр моделей, журнал экспериментов, дрейф, качество | Служебная телеметрия системы |

## Ключевое архитектурное решение: привязка признаков к моменту прогноза

```
    прошлое                     origin                 target_date
───────┼──────────────────────────┼──────────────────────┼──────────▶
       │                          │                      │
       │   данные доступны        │   данных ещё НЕТ     │
       │   лаги, окна, тексты,    │                      │
       │   события, геоданные     │                      │
       │                          │                      │
       └──── блок признаков ──────┘                      │
                 origin_block                            │
                                                         │
                 календарь целевой даты ──────────────────┤
                 прогноз погоды на целевую дату ──────────┘

                      horizon = target_date − origin
```

Для строки «целевая дата T, горизонт h» момент прогноза равен `T − h`.
Все признаки, зависящие от истории обращений, берутся на эту дату и раньше.
Признаки, известные заранее (календарь, прогноз погоды), берутся на целевую
дату.

Благодаря этому утечка целевой переменной исключена **конструкцией**, а
не проверкой постфактум. Проверки в `src/features/leakage.py` это
подтверждают: витрина пересобирается на данных, обрезанных по момент
прогноза, и все 134 признака совпадают до девятого знака.
