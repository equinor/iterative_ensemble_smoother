.PHONY: build test-rust test-python test figures docs

VENV := $(shell cd .. && pwd)/.venv

build:
	VIRTUAL_ENV=$(VENV) uvx maturin develop --release -m Cargo.toml

test-rust:
	cargo test

test-python: build
	uv run --no-sync pytest tests -v

test: test-rust test-python

figures:
	uv run --no-sync --project .. python benchmarks/generate_figures.py

docs: figures
