.PHONY: help setup ingest run test eval clean

ifeq ($(OS),Windows_NT)
	VENV_PY := .venv/Scripts/python.exe
else
	VENV_PY := .venv/bin/python
endif

PYTHON := $(if $(wildcard $(VENV_PY)),$(VENV_PY),python)
QUESTIONS ?= eval/questions_public.jsonl
PORT ?= 8000

help:
	@echo "Available targets:"
	@echo "  make setup   - Install Python dependencies from requirements.txt"
	@echo "  make ingest  - Parse corpus/, chunk documents, and build vector index"
	@echo "  make run     - Start FastAPI server on port $(PORT)"
	@echo "  make test    - Run pytest test suite"
	@echo "  make eval    - Run evaluation harness on $(QUESTIONS)"
	@echo "  make clean   - Remove generated index and cache files"

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

ingest:
	$(PYTHON) -m src.ingest

run:
	$(PYTHON) -m uvicorn src.api:app --host 0.0.0.0 --port $(PORT)

test:
	$(PYTHON) -m pytest -v

eval:
	$(PYTHON) -m eval.run_eval --questions $(QUESTIONS)

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('data/processed'), pathlib.Path('.pytest_cache'), *pathlib.Path('.').rglob('__pycache__')]]"
