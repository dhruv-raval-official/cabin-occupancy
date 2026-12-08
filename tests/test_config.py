"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import load_config


def test_load_valid_config(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
poll_interval_seconds: 10
free_after_empty_checks: 3
confidence_threshold: 0.6
cabins:
  - id: "cam-0"
    name: "Webcam Cabin"
    source: 0
  - id: "cam-1"
    name: "Alpha"
    source: "rtsp://localhost:8554/cabin1"
""",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.poll_interval_seconds == 10.0
    assert cfg.free_after_empty_checks == 3
    assert cfg.confidence_threshold == 0.6
    assert cfg.model_path == "yolov8n.pt"
    assert len(cfg.cabins) == 2
    assert cfg.cabins[0].source == 0
    assert cfg.cabins[1].source == "rtsp://localhost:8554/cabin1"


def test_load_config_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
cabins:
  - id: "c1"
    name: "Cabin 1"
    source: 0
""",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.poll_interval_seconds == 15.0
    assert cfg.free_after_empty_checks == 2
    assert cfg.confidence_threshold == 0.5


def test_missing_config_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_duplicate_cabin_ids_rejected(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
cabins:
  - id: "dup"
    name: "Cabin A"
    source: 0
  - id: "dup"
    name: "Cabin B"
    source: "rtsp://localhost:8554/cabin2"
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="Duplicate cabin id"):
        load_config(cfg_file)


def test_invalid_source_and_thresholds_rejected(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
confidence_threshold: 1.5
cabins:
  - id: "c1"
    name: "Cabin 1"
    source: -1
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_config(cfg_file)


def test_example_configs_are_valid() -> None:
    root = Path(__file__).resolve().parent.parent
    main_example = load_config(root / "config.example.yaml")
    webcam_example = load_config(root / "config.webcam.example.yaml")

    assert len(main_example.cabins) == 3
    assert main_example.cabins[0].source == 0
    assert len(webcam_example.cabins) == 1
    assert webcam_example.cabins[0].source == 0
