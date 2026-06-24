.PHONY: venv install run run-example test mermaid clean help

PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

help:
	@echo "make venv         - 가상환경 생성"
	@echo "make install      - 의존성 설치"
	@echo "make run          - 사용자 task 실행 (TASK=\"...\")"
	@echo "make run-example  - 예제 task 실행"
	@echo "make test         - pytest 실행"
	@echo "make mermaid      - docs/graph.mmd 생성"
	@echo "make clean        - 캐시/가상환경 정리"

venv:
	$(PY) -m venv $(VENV)

install: venv
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt

run:
	$(BIN)/python -m app.main "$(TASK)"

run-example:
	$(BIN)/python -m app.main --example

test:
	$(BIN)/pytest -v

mermaid:
	$(BIN)/python -m app.main --mermaid

clean:
	rm -rf $(VENV) .pytest_cache **/__pycache__ *.egg-info
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
