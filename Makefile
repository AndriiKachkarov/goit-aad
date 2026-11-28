.PHONY: help install run test test-offline test-live test-all

VENV ?= .venv
PYTHON := $(VENV)/bin/python
PYTHONPATH := $(CURDIR)

help:
	@echo "Available targets:"
	@echo "  make install     Create the virtual environment and install dependencies"
	@echo "  make run         Run live scenarios and generate JSON artifacts"
	@echo "  make test        Run offline tests"
	@echo "  make test-live   Run Gemini live acceptance tests"
	@echo "  make test-all    Run the complete test suite"

install:
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install -r requirements.txt

run:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) run_live.py

test: test-offline

test-offline:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest -q -m 'not live'

test-live:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest tests/test_live_agent.py -q -m live

test-all:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest -q
