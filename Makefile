PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
PYTHONPATH := src

.PHONY: help install test test-integration validate-data audit eda linkage data-pipeline rubric-extract rubric-conditions rubric model-check benchmark-pending test-all

help:
	@echo "Available targets:"
	@echo "  install          Install package with pinned dev dependencies into .venv"
	@echo "  test             Run synthetic unit tests (excludes local-corpus integration tests)"
	@echo "  test-integration Run integration tests against the local ELLIPSE corpus"
	@echo "  validate-data    Validate corpus hashes, schemas, counts and score grids"
	@echo "  audit            Run quality and leakage audit (public summary + private ledger)"
	@echo "  eda              Run descriptive exploratory data analysis"
	@echo "  linkage          Run human-rater linkage and privacy eligibility audit"
	@echo "  data-pipeline    Validate data and run audit, EDA and linkage audit"
	@echo "  rubric-extract   Extract official rubric DOCX to private JSON and public provenance"
	@echo "  rubric-conditions Generate controlled conditions and public integrity report"
	@echo "  rubric           Run rubric extraction and condition generation"
	@echo "  model-check      Verify pinned T04 model registry/protocol policy (no downloads)"
	@echo "  benchmark-pending Write clearly labelled pending T04 cloud GPU feasibility report"
	@echo "  test-all         Run unit and integration tests"

install:
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.lock
	$(PYTHON) -m pip install -e . --no-deps

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTEST) -m "not integration"

test-integration:
	PYTHONPATH=$(PYTHONPATH) $(PYTEST) -m integration

validate-data:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_audit.py --validate-only

audit:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_audit.py

eda:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_eda.py

linkage:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_linkage_audit.py

data-pipeline:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_audit.py
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_eda.py
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_linkage_audit.py

rubric-extract:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_rubric_extraction.py

rubric-conditions:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_rubric_conditions.py

rubric: rubric-extract rubric-conditions

model-check:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/check_model_checkpoints.py

benchmark-pending:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/consolidate_benchmark.py --pending-template --output-dir results/benchmark

test-all: test test-integration
