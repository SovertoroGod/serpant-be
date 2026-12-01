.DEFAULT_GOAL := help

PYTHON := .venv/bin/python
UV := .tools/bin/uv
HOST ?= 127.0.0.1
PORT ?= 5000
export UV_CACHE_DIR := $(CURDIR)/.tools/cache
export UV_PYTHON_INSTALL_DIR := $(CURDIR)/.tools/python

.PHONY: help bootstrap setup setup-ml convert-tflite env run init-db seed-admin test lint format audit-data audit-quality lock

help:
	@printf '%s\n' \
	  'make setup       Install the locked backend/dev environment and create local .env' \
	  'make setup-ml    Install the locked backend/dev + TensorFlow environment' \
	  'make convert-tflite  Publish model.tflite for TensorFlow-free hosts (needs setup-ml)' \
	  'make run         Start the API on 127.0.0.1:5000 (override HOST / PORT)' \
	  'make init-db     Initialize SQLite without deleting existing records' \
	  'make seed-admin  Initialize admin tables/cards and seed an admin account' \
	  'make test        Run backend and ML foundation tests' \
	  'make lint        Check Python formatting and lint rules' \
	  'make format      Format Python source' \
	  'make audit-data  Validate the local ../dataset splits and image integrity' \
	  'make audit-quality  Report duplicates and generate review sheets without changing data' \
	  'make lock        Regenerate dependency locks on this platform'

bootstrap:
	@test -x $(UV) || python3 -m pip install --target .tools uv==0.9.9
	@test -x $(PYTHON) || $(UV) venv --python 3.12 .venv

setup: bootstrap
	$(UV) pip sync --python $(PYTHON) requirements.lock
	$(PYTHON) scripts/setup_env.py

setup-ml: bootstrap
	$(UV) pip sync --python $(PYTHON) requirements-ml.lock
	$(PYTHON) scripts/setup_env.py

convert-tflite:
	$(PYTHON) scripts/convert_to_tflite.py

env: bootstrap
	$(PYTHON) scripts/setup_env.py

run:
	$(PYTHON) -m flask --app wsgi:app run --host $(HOST) --port $(PORT)

init-db:
	$(PYTHON) -m flask --app wsgi:app init-db

seed-admin:
	$(PYTHON) scripts/seed_admin.py

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check app scripts tests ml wsgi.py
	$(PYTHON) -m ruff format --check app scripts tests ml wsgi.py

format:
	$(PYTHON) -m ruff format app scripts tests ml wsgi.py

audit-data:
	$(PYTHON) -m ml.data --config ml/config.yaml --verify-images

audit-quality:
	$(PYTHON) -m ml.audit --config ml/config.yaml

lock: bootstrap
	$(UV) pip compile --python $(PYTHON) requirements-dev.txt --output-file requirements.lock
	$(UV) pip compile --python $(PYTHON) requirements-dev.txt ml/requirements-ml.txt --output-file requirements-ml.lock
