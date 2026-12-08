.PHONY: install lint test index run adk-web eval

install:
	pip install -r requirements-dev.txt

lint:
	ruff check . && ruff format --check .

test:            ## unit tests, no GCP needed
	pytest -q

index:           ## build a local Chroma index from sample_docs (needs Vertex AI access)
	python -m ingestion --local sample_docs

run:             ## chat UI + API on http://localhost:8080
	python -m app.server

adk-web:         ## ADK dev UI for tracing and recording eval cases
	adk web .

eval:            ## ADK agent evals against the golden set (needs Vertex AI + index)
	pytest -m eval -q -s
