"""Person detection interface and YOLOv8n implementation."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

PERSON_CLASS_ID = 0  # COCO dataset class 0 = person


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Pixel coordinates and confidence score for a detected person."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Output of running person detection on a single in-memory frame."""

    people_count: int
    boxes: tuple[BoundingBox, ...] = ()


class PersonDetector(Protocol):
    """Protocol for pluggable person detection backends (YOLO, ONNX, camera events)."""

    def detect_people(self, frame: np.ndarray) -> DetectionResult:
        """Analyze an in-memory BGR frame and return the count and bounding boxes."""
        ...


class YOLOv8nDetector:
    """Thread-safe shared Ultralytics YOLOv8n person detector (class 0 only)."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
    ) -> None:
        if not 0.0 < confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in (0.0, 1.0]")

        # Lazy import so tests and lightweight tooling do not require PyTorch/Ultralytics.
        from ultralytics import YOLO

        logger.info(
            "Loading YOLOv8n person detection model",
            extra={
                "event": "model_load",
                "model_path": model_path,
                "confidence_threshold": confidence_threshold,
            },
        )
        self._model: Any = YOLO(model_path)
        self._confidence_threshold = confidence_threshold
        # Single shared lock keeps memory footprint low on CPU-only laptops (one model in RAM).
        self._inference_lock = threading.Lock()

    def detect_people(self, frame: np.ndarray) -> DetectionResult:
        """Run YOLOv8n inference for class 0 (person) on an in-memory frame."""
        with self._inference_lock:
            results = self._model.predict(
                source=frame,
                classes=[PERSON_CLASS_ID],
                conf=self._confidence_threshold,
                verbose=False,
            )

        boxes: list[BoundingBox] = []
        if results:
            first_result = results[0]
            if first_result.boxes is not None and len(first_result.boxes) > 0:
                xyxy_list = first_result.boxes.xyxy.tolist()
                conf_list = first_result.boxes.conf.tolist()
                for coords, conf in zip(xyxy_list, conf_list, strict=True):
                    x1, y1, x2, y2 = (int(round(v)) for v in coords)
                    boxes.append(
                        BoundingBox(
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            confidence=float(conf),
                        )
                    )

        return DetectionResult(people_count=len(boxes), boxes=tuple(boxes))


def annotate_frame(
    frame: np.ndarray,
    result: DetectionResult,
    cabin_name: str,
) -> np.ndarray:
    """Return an annotated copy of a frame for local --debug-view display only."""
    import cv2

    canvas = frame.copy()
    for box in result.boxes:
        cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), (34, 197, 94), 2)
        label = f"person {box.confidence:.2f}"
        cv2.putText(
            canvas,
            label,
            (box.x1, max(box.y1 - 8, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (34, 197, 94),
            2,
        )

    header = f"{cabin_name} | people={result.people_count}"
    cv2.putText(
        canvas,
        header,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )
    return canvas
