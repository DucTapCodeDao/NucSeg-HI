# Dùng trên Linux / Colab (!make <target>). Trên Windows dùng trực tiếp lệnh python bên dưới.
PY ?= python
CFG ?= configs/experiments/step1_loss/unet_ce_dice.yaml

.PHONY: install install-dev lint format test data splits qc train eval aggregate clean

install:
	$(PY) -m pip install -e .

install-dev:
	$(PY) -m pip install -e ".[dev,smp,aug,stain]"
	pre-commit install

lint:
	ruff check src scripts tests

format:
	ruff format src scripts tests

test:
	$(PY) -m pytest

data:            ## tải + chuyển đổi toàn bộ dữ liệu (một lệnh)
	$(PY) scripts/download_data.py --datasets monuseg nuinsseg tnbc
	$(PY) scripts/prepare_monuseg.py
	$(PY) scripts/prepare_nuinsseg.py
	$(PY) scripts/prepare_tnbc.py
	$(PY) scripts/make_splits.py

splits:
	$(PY) scripts/make_splits.py

qc:
	$(PY) scripts/data_qc_report.py --dataset monuseg

train:
	$(PY) scripts/train.py --config $(CFG)

eval:
	$(PY) scripts/evaluate.py --config $(CFG) --split val

aggregate:
	$(PY) scripts/aggregate_results.py

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
