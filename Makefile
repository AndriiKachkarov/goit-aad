.PHONY: help install run run-react run-mas test test-offline test-live test-all test-report

VENV ?= .venv
PYTHON := $(VENV)/bin/python
PYTHONPATH := $(CURDIR)
MAS_OUTPUT_DIR ?= temp/hw3-demo

help:
	@echo "Available targets:"
	@echo "  make install     Create the virtual environment and install dependencies"
	@echo "  make run         Run Plan-and-Execute scenarios and generate agent_state.db"
	@echo "  make run-react   Run deterministic ReAct scenarios and generate JSON artifacts"
	@echo "  make run-mas     Run the offline MAS demo and generate persistence artifacts"
	@echo "  make test        Run offline tests"
	@echo "  make test-live   Run Gemini live acceptance tests"
	@echo "  make test-all    Run the complete test suite"
	@echo "  make test-report Run verbose tests and save pytest_results.txt"

install:
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install -r requirements.txt

run:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) run_live.py

run-react:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -c "from run_live import run_react_demonstrations; run_react_demonstrations()"

run-mas:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) run_mas.py --output-dir "$(MAS_OUTPUT_DIR)"

test: test-offline

test-offline:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest -q -m 'not live'

test-live:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest tests/test_live_agent.py tests/test_live_plan_execute.py -q -m live


test-all:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest -q

test-report:
	@{ \
		echo '$$ PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest -v'; \
		PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest -v; \
	} > pytest_results.txt.tmp 2>&1; \
	status=$$?; \
	if [ $$status -eq 0 ]; then mv pytest_results.txt.tmp pytest_results.txt; \
	else cat pytest_results.txt.tmp; rm -f pytest_results.txt.tmp; exit $$status; fi
