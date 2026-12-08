PYTHON ?= python
CONFIG ?= config.yaml

.PHONY: help rtsp rtsp-down run debug test lint

help:
	@echo "Targets:"
	@echo "  make rtsp       Start MediaMTX + looping sample_videos/*.mp4 RTSP streams"
	@echo "  make rtsp-down  Stop simulated RTSP streams"
	@echo "  make run        Start cabin-occupancy API & dashboard"
	@echo "  make debug      Start cabin-occupancy with --debug-view preview windows"
	@echo "  make test       Run unit tests"
	@echo "  make lint       Run ruff linter"

rtsp:
	docker compose up -d

rtsp-down:
	docker compose down

run:
	$(PYTHON) -m app.main --config $(CONFIG)

debug:
	$(PYTHON) -m app.main --config $(CONFIG) --debug-view

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
