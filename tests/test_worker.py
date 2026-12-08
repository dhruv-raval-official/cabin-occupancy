"""Tests for CameraWorker with mocked detector and mocked video capture."""

import numpy as np

from app.config import CabinConfig
from app.detector import DetectionResult
from app.state import StateStore
from app.worker import CameraWorker


class FakeDetector:
    """Mock PersonDetector returning a predetermined count without loading YOLO."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.calls = 0

    def detect_people(self, frame: np.ndarray) -> DetectionResult:
        self.calls += 1
        assert frame.shape == (4, 4, 3)
        return DetectionResult(people_count=self.count)


class FakeCapture:
    """Minimal mock of cv2.VideoCapture."""

    def __init__(self, opened: bool = True, frame_ok: bool = True) -> None:
        self._opened = opened
        self._frame_ok = frame_ok
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, _prop: int, _value: float) -> bool:
        return True

    def grab(self) -> bool:
        return self._frame_ok

    def retrieve(self) -> tuple[bool, np.ndarray | None]:
        if not self._frame_ok:
            return False, None
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.retrieve()

    def release(self) -> None:
        self.released = True
        self._opened = False


def test_worker_poll_success_updates_state() -> None:
    cabin = CabinConfig(id="c1", name="Cabin 1", source=0)
    store = StateStore([cabin], free_after_empty_checks=1)
    detector = FakeDetector(count=3)
    cap = FakeCapture(opened=True, frame_ok=True)

    worker = CameraWorker(
        cabin=cabin,
        detector=detector,
        state_store=store,
        poll_interval_seconds=1.0,
        capture_factory=lambda _src: cap,
    )

    assert worker.poll_once() is True
    assert detector.calls == 1
    snap = store.get_cabin("c1")
    assert snap is not None
    assert snap.status == "occupied"
    assert snap.people_count == 3

    worker.stop()
    assert cap.released is True


def test_worker_handles_broken_camera_without_crashing() -> None:
    cabin = CabinConfig(id="c1", name="Broken Cam", source="rtsp://localhost:8554/bad")
    store = StateStore([cabin], free_after_empty_checks=1)
    detector = FakeDetector(count=1)
    bad_cap = FakeCapture(opened=False, frame_ok=False)

    worker = CameraWorker(
        cabin=cabin,
        detector=detector,
        state_store=store,
        poll_interval_seconds=1.0,
        capture_factory=lambda _src: bad_cap,
    )

    assert worker.poll_once() is False
    assert detector.calls == 0
    snap = store.get_cabin("c1")
    assert snap is not None
    assert snap.status == "unknown"
    assert snap.error is not None
    assert "Unable to open video source" in snap.error
