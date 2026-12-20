.PHONY: install data train demo test lint serve load figures report docker
install:
	pip install -r requirements-dev.txt
data:
	python scripts/generate_data.py
train:
	python scripts/train.py
demo:
	python scripts/lifecycle_demo.py
test:
	python -m pytest tests -q
lint:
	ruff check src api app scripts tests reports
serve:
	uvicorn api.main:app --port 8000
load:
	python scripts/load_test.py
figures:
	python reports/make_figures.py
report:
	python reports/generate_report.py
docker:
	docker build -t production-mlops-capstone .
