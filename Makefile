.PHONY: install scrape index serve test lint eval docker-build clean

PYTHON := python
UVICORN := uvicorn
PYTEST := pytest
RUFF := ruff
MYPY := mypy

install:
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

scrape:
	$(PYTHON) scripts/scrape.py

scrape-refresh:
	$(PYTHON) scripts/scrape.py --refresh

index:
	$(PYTHON) scripts/index.py

index-force:
	$(PYTHON) scripts/index.py --force

serve:
	$(UVICORN) main:app --reload --host 0.0.0.0 --port 8000

test:
	$(PYTEST) tests/

lint:
	$(RUFF) check .
	$(MYPY) src

eval:
	$(PYTHON) scripts/evaluate.py

eval-end-to-end:
	$(PYTHON) scripts/evaluate.py --end-to-end

eval-sweep:
	$(PYTHON) scripts/evaluate.py --sweep

docker-build:
	docker build -t k8s-docs-rag:latest .

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache .mypy_cache
