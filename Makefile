.PHONY: help install init ingest ingest-demo staging features train predict \
        explain explain-one monitor rollback registry tune reproduce \
        run-all demo demo-drift dashboard test lint clean

PYTHON       ?= python
HISTORY_DAYS ?= 1095
PORT         ?= 8501

help:
	@echo "Прогнозно-аналитическая система: обращения граждан"
	@echo ""
	@echo "  make install       установка зависимостей"
	@echo "  make demo          весь конвейер на синтетических данных"
	@echo "  make run-all       весь конвейер на реальных данных"
	@echo "  make dashboard     панель на http://localhost:$(PORT)"
	@echo ""
	@echo "  Пошагово:    init ingest staging features train predict explain monitor"
	@echo "  Диагностика: demo-drift, explain-one, registry, tune, reproduce, rollback"
	@echo ""
	@echo "  make clean         удалить базу и артефакты"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

init:
	$(PYTHON) -m src.cli init

ingest:
	$(PYTHON) -m src.cli ingest

ingest-demo:
	$(PYTHON) -m src.cli ingest --synthetic --history-days $(HISTORY_DAYS)

staging:
	$(PYTHON) -m src.cli staging

features:
	$(PYTHON) -m src.cli features

train:
	$(PYTHON) -m src.cli train

predict:
	$(PYTHON) -m src.cli predict

explain:
	$(PYTHON) -m src.cli explain

# Пример: make explain-one DATE=2026-11-20 GROUP=heating BOROUGH=BRONX
DATE    ?= 2026-11-20
GROUP   ?= heating
BOROUGH ?= BRONX
HORIZON ?= 1
explain-one:
	$(PYTHON) -m src.cli explain-one --date $(DATE) --group $(GROUP) \
		--borough "$(BOROUGH)" --horizon $(HORIZON)

monitor:
	$(PYTHON) -m src.cli monitor

monitor-retrain:
	$(PYTHON) -m src.cli monitor --auto-retrain

rollback:
	$(PYTHON) -m src.cli rollback

registry:
	$(PYTHON) -m src.cli registry

# Автоматический подбор гиперпараметров. Пример: make tune TRIALS=30
TRIALS ?= 20
MODELS ?= lightgbm
tune:
	$(PYTHON) -m src.cli tune --models $(MODELS) --trials $(TRIALS)

# Воспроизвести эксперимент: make reproduce EXP=exp-20261130-abc123
EXP ?=
reproduce:
	$(PYTHON) -m src.cli reproduce $(EXP)

run-all:
	$(PYTHON) -m src.cli run-all

demo:
	$(PYTHON) -m src.cli run-all --synthetic --history-days $(HISTORY_DAYS)

demo-drift:
	$(PYTHON) -m src.cli demo-drift --history-days $(HISTORY_DAYS)

dashboard:
	$(PYTHON) -m streamlit run src/dashboard/app.py --server.port $(PORT)

test:
	$(PYTHON) -m pytest tests -v

lint:
	$(PYTHON) -m ruff check src tests || true

clean:
	rm -rf data/*.duckdb data/*.duckdb.wal artifacts/models artifacts/*.pkl
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .pytest_cache -prune -exec rm -rf {} +
	@echo "База и артефакты удалены"
