.PHONY: help install dev-install test coverage lint run clean

help:
	@echo "Targets:"
	@echo "  make install      Install runtime dependencies"
	@echo "  make dev-install  Install runtime + dev dependencies"
	@echo "  make test         Run the test suite"
	@echo "  make coverage     Run tests with coverage"
	@echo "  make lint         Run the ruff baseline check"
	@echo "  make run          Start the Flask app"
	@echo "  make clean        Remove caches and coverage files"

install:
	pip install -r requirements.txt

dev-install:
	pip install -r requirements-dev.txt

test:
	python -m pytest

coverage:
	python -m pytest --cov=core --cov=utils --cov-report=term-missing

lint:
	python -m ruff check core utils tests scripts

run:
	python app.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -f .coverage coverage.xml
