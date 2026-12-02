.PHONY: install test pipeline
install:
	python -m pip install -r requirements.txt

test:
	python -m pytest -q

pipeline:
	python scripts/run_pipeline.py
