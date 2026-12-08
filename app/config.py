"""Configuration schema and YAML loader for cabin-occupancy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class CabinConfig(BaseModel):
    """Configuration for a single monitored meeting cabin."""

    id: str = Field(..., min_length=1, description="Unique cabin identifier (slug)")
    name: str = Field(..., min_length=1, description="Human-readable cabin name")
    source: int | str = Field(
        ...,
        description="Camera source: webcam index (int >= 0), RTSP URL, or video file path",
    )

    @field_validator("id", "name")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty or whitespace")
        return cleaned

    @field_validator("source")
    @classmethod
    def _validate_source(cls, value: int | str) -> int | str:
        if isinstance(value, bool):
            raise ValueError("source must be an integer index or string path/URL, not boolean")
        if isinstance(value, int):
            if value < 0:
                raise ValueError("webcam source index must be >= 0")
            return value
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source string must not be empty")
        return cleaned


class AppConfig(BaseModel):
    """Top-level application configuration."""

    poll_interval_seconds: float = Field(
        default=15.0,
        ge=0.5,
        description="Seconds between frame polls per cabin",
    )
    free_after_empty_checks: int = Field(
        default=2,
        ge=1,
        description="Consecutive empty checks required before marking a cabin free",
    )
    confidence_threshold: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Minimum YOLO confidence score for person detections",
    )
    model_path: str = Field(
        default="yolov8n.pt",
        min_length=1,
        description="Ultralytics YOLOv8 model weights path or name",
    )
    cabins: list[CabinConfig] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _check_unique_cabin_ids(self) -> AppConfig:
        seen: set[str] = set()
        for cabin in self.cabins:
            if cabin.id in seen:
                raise ValueError(f"Duplicate cabin id found: '{cabin.id}'")
            seen.add(cabin.id)
        return self


def load_config(path: str | Path) -> AppConfig:
    """Load and validate application configuration from a YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found at '{config_path}'. "
            "Copy config.example.yaml to config.yaml or pass --config <path>."
        )

    raw_text = config_path.read_text(encoding="utf-8")
    data: Any = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Config file '{config_path}' must contain a YAML mapping at top level.")

    return AppConfig.model_validate(data)
