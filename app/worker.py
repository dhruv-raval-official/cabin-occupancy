"""Independent per-cabin camera worker threads with fresh-frame grabbing."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from app.config import CabinConfig
from app.detector import PersonDetector, annotate_frame
from app.state import StateStore

logger = logging.getLogger(__name__)

CaptureFactory = Callable[[int | str], Any]


class DebugFrameBuffer:
    """In-memory latest-frame store used exclusively by --debug-view (never written to disk)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: dict[str, np.ndarray] = {}

    def update(self, cabin_id: str, frame: np.ndarray) -> None:
        with self._lock:
            self._frames[cabin_id] = frame

    def snapshot_all(self) -> dict[str, np.ndarray]:
        with self._lock:
            return dict(self._frames)

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()


def _configure_rtsp_env() -> None:
    """Configure FFmpeg options for low-latency TCP RTSP with a 5s socket timeout."""
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|stimeout;5000000",
    )


def _default_capture_factory(source: int | str) -> Any:
    import cv2

    if isinstance(source, str) and source.lower().startswith("rtsp://"):
        _configure_rtsp_env()
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(source)

    # Request minimal internal buffer so frames stay fresh.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _is_video_file(source: int | str) -> bool:
    if isinstance(source, int):
        return False
    lower = source.lower()
    if lower.startswith(("rtsp://", "http://", "https://")):
        return False
    return Path(source).suffix.lower() in {".mp4", ".avi", ".mkv", ".mov", ".webm"}


def _grab_latest_frame(cap: Any, source: int | str) -> tuple[bool, np.ndarray | None]:
    """Read the freshest available frame from webcam, RTSP stream, or looping video file."""
    if _is_video_file(source):
        ok, frame = cap.read()
        if not ok or frame is None:
            # Loop local sample video back to start for continuous testing.
            cap.set(0, 0)  # cv2.CAP_PROP_POS_MSEC = 0
            ok, frame = cap.read()
        return bool(ok and frame is not None), frame

    if isinstance(source, int):
        # Flush typical driver frame queue on webcams before retrieving.
        for _ in range(3):
            cap.grab()
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            ok, frame = cap.read()
        return bool(ok and frame is not None), frame

    # RTSP / network stream: drain any stale buffered frames that arrived quickly.
    max_drain = 60
    drained = 0
    while drained < max_drain:
        t0 = time.monotonic()
        grabbed = cap.grab()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if not grabbed:
            return False, None
        drained += 1
        # Once grab() has to wait for a network packet (>10 ms), we are at the live edge.
        if elapsed_ms > 10.0:
            break

    ok, frame = cap.retrieve()
    return bool(ok and frame is not None), frame


class CameraWorker:
    """Polls a single cabin camera independently, updates StateStore, and discards frames."""

    def __init__(
        self,
        cabin: CabinConfig,
        detector: PersonDetector,
        state_store: StateStore,
        poll_interval_seconds: float,
        debug_buffer: DebugFrameBuffer | None = None,
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        self._cabin = cabin
        self._detector = detector
        self._state_store = state_store
        self._poll_interval = poll_interval_seconds
        self._debug_buffer = debug_buffer
        self._capture_factory = capture_factory or _default_capture_factory

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: Any = None
        self._consecutive_failures = 0

    @property
    def cabin_id(self) -> str:
        return self._cabin.id

    def start(self) -> None:
        """Start the worker thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"worker-{self._cabin.id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the worker thread to stop and wait for clean camera release."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._release_capture()

    def poll_once(self) -> bool:
        """Execute one grab -> detect -> update -> discard cycle. Returns True on success."""
        frame: np.ndarray | None = None
        try:
            if self._cap is None or not self._cap.isOpened():
                self._release_capture()
                self._cap = self._capture_factory(self._cabin.source)
                if self._cap is None or not self._cap.isOpened():
                    raise RuntimeError(f"Unable to open video source: {self._cabin.source}")

            ok, frame = _grab_latest_frame(self._cap, self._cabin.source)
            if not ok or frame is None:
                self._release_capture()
                raise RuntimeError(f"Failed to read frame from source: {self._cabin.source}")

            result = self._detector.detect_people(frame)
            self._state_store.record_detection(self._cabin.id, result.people_count)

            if self._debug_buffer is not None:
                annotated = annotate_frame(frame, result, self._cabin.name)
                self._debug_buffer.update(self._cabin.id, annotated)

            self._consecutive_failures = 0
            return True
        except Exception as exc:
            self._consecutive_failures += 1
            self._release_capture()
            error_msg = str(exc) or exc.__class__.__name__
            self._state_store.record_error(self._cabin.id, error_msg)
            logger.warning(
                "Camera poll failed",
                extra={
                    "event": "camera_error",
                    "cabin_id": self._cabin.id,
                    "consecutive_failures": self._consecutive_failures,
                    "error": error_msg,
                },
            )
            return False
        finally:
            # Privacy guarantee: discard raw frame reference immediately after inference.
            frame = None

    def _run_loop(self) -> None:
        logger.info(
            "Cabin worker started",
            extra={
                "event": "worker_started",
                "cabin_id": self._cabin.id,
                "source": str(self._cabin.source),
                "poll_interval_seconds": self._poll_interval,
            },
        )
        try:
            while not self._stop_event.is_set():
                success = self.poll_once()
                if success:
                    wait_seconds = self._poll_interval
                else:
                    # Exponential backoff on camera failures, capped cleanly.
                    max_backoff = max(30.0, self._poll_interval)
                    wait_seconds = min(
                        2.0 * (2 ** max(self._consecutive_failures - 1, 0)),
                        max_backoff,
                    )
                self._stop_event.wait(wait_seconds)
        finally:
            self._release_capture()
            logger.info(
                "Cabin worker stopped",
                extra={"event": "worker_stopped", "cabin_id": self._cabin.id},
            )

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            finally:
                self._cap = None
