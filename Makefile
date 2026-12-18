.PHONY: help install run-mas run-mas-mcp test test-offline test-live test-all \
	test-report eval-offline eval-live eval-replay evals red-team

VENV ?= .venv
PYTHON := $(VENV)/bin/python
PYTHONPATH := $(CURDIR)
MAS_OUTPUT_DIR ?= temp/pt2-demo
PT2_ARTIFACTS_DIR ?= artifacts/pt2
OFFLINE_OUTPUT_DIR ?= $(PT2_ARTIFACTS_DIR)/offline
LIVE_OUTPUT_DIR ?= $(PT2_ARTIFACTS_DIR)/live
REPLAY_OUTPUT_DIR ?= temp/pt2-replay
LANGGRAPH_OUTPUT_DIR ?= $(PT2_ARTIFACTS_DIR)/langgraph
MCP_OUTPUT_DIR ?= temp/pt2-langgraph-mcp
LIVE_HITL_DECISION ?= approve

help:
	@echo "Available targets:"
	@echo "  make install     Create the virtual environment and install dependencies"
	@echo "  make run-mas     Run LangGraph MAS scenarios and write PT2 artifacts"
	@echo "  make run-mas-mcp Run LangGraph MCP and HITL demonstrations"
	@echo "  make test        Run offline tests"
	@echo "  make test-live   Run Gemini live acceptance tests"
	@echo "  make test-all    Run the complete test suite"
	@echo "  make test-report Run verbose tests and save pytest_results.txt"
	@echo "  make eval-offline Generate offline comparison evidence"
	@echo "  make eval-live   Generate live comparison evidence"
	@echo "  make eval-replay Replay one offline scenario"
	@echo "  make evals       Generate LangGraph evaluation evidence"
	@echo "  make red-team    Generate red-team evidence"

install:
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install -r requirements.txt

run-mas:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) run_mas.py --output-dir "$(MAS_OUTPUT_DIR)"

run-mas-mcp:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) run_mas.py --mcp --output-dir "$(MCP_OUTPUT_DIR)"

test: test-offline

test-offline:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest -q -m 'not live'

test-live:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest tests/test_live_agent.py tests/test_live_plan_execute.py -q -m live


test-all:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest -q

test-report:
	@mkdir -p "$(PT2_ARTIFACTS_DIR)"
	@{ \
		echo '$$ PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest -v -m "not live"'; \
		PYTHONPATH="$(PYTHONPATH)" $(PYTHON) -m pytest -v -m 'not live'; \
	} > "$(PT2_ARTIFACTS_DIR)/pytest_results.txt.tmp" 2>&1; \
	status=$$?; \
	if [ $$status -eq 0 ]; then mv "$(PT2_ARTIFACTS_DIR)/pytest_results.txt.tmp" "$(PT2_ARTIFACTS_DIR)/pytest_results.txt"; \
	else cat "$(PT2_ARTIFACTS_DIR)/pytest_results.txt.tmp"; rm -f "$(PT2_ARTIFACTS_DIR)/pytest_results.txt.tmp"; exit $$status; fi

eval-offline:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) run_live.py --output-dir "$(OFFLINE_OUTPUT_DIR)" --mode offline

eval-live:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) run_live.py --output-dir "$(LIVE_OUTPUT_DIR)" --mode live --hitl-decision "$(LIVE_HITL_DECISION)"

eval-replay:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) run_live.py --output-dir "$(REPLAY_OUTPUT_DIR)" --mode offline --scenario EVAL-04

evals:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) evals.py --output-dir "$(LANGGRAPH_OUTPUT_DIR)"

red-team:
	PYTHONPATH="$(PYTHONPATH)" $(PYTHON) red_team.py --output-dir "$(LANGGRAPH_OUTPUT_DIR)"
