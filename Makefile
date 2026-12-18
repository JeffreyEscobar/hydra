.PHONY: install test lint demo drills live

install:
	python -m venv .venv && .venv/bin/pip install -e ".[dev]"

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests && .venv/bin/mypy src

demo:
	.venv/bin/hydra run --offline --chaos permanent --kill-fallback

drills:
	for mode in none transient timeout garbage permanent; do .venv/bin/hydra run --offline --chaos $$mode; done

live:
	.venv/bin/hydra run --chaos transient
