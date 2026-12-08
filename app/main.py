"""CLI entrypoint for running cabin-occupancy workers, API, and optional debug view."""

from __future__ import annotations

import argparse
import logging
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from app.api import create_app
from app.config import AppConfig, load_config
from app.detector import YOLOv8nDetector
from app.logging_config import setup_logging
from app.state import StateStore
from app.worker import CameraWorker, DebugFrameBuffer

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="cabin-occupancy",
        description="Detect meeting cabin occupancy locally without storing frames.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for the FastAPI dashboard/API (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for the FastAPI dashboard/API (default: 8000)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    parser.add_argument(
        "--debug-view",
        action="store_true",
        help="Open local OpenCV preview windows with bounding boxes (never saves frames)",
    )
    return parser.parse_args(argv)


def _build_runtime(
    config: AppConfig,
    debug_view: bool,
) -> tuple[StateStore, list[CameraWorker], DebugFrameBuffer | None]:
    state_store = StateStore(
        cabins=config.cabins,
        free_after_empty_checks=config.free_after_empty_checks,
    )
    detector = YOLOv8nDetector(
        model_path=config.model_path,
        confidence_threshold=config.confidence_threshold,
    )
    debug_buffer = DebugFrameBuffer() if debug_view else None

    workers = [
        CameraWorker(
            cabin=cabin,
            detector=detector,
            state_store=state_store,
            poll_interval_seconds=config.poll_interval_seconds,
            debug_buffer=debug_buffer,
        )
        for cabin in config.cabins
    ]
    return state_store, workers, debug_buffer


def _run_debug_gui_loop(
    debug_buffer: DebugFrameBuffer,
    server: uvicorn.Server,
) -> None:
    """Display latest in-memory annotated frames on the main thread until 'q' or exit."""
    import cv2

    logger.info("Debug view active; press 'q' in any preview window or Ctrl+C to quit")
    try:
        while not server.should_exit:
            frames = debug_buffer.snapshot_all()
            for cabin_id, frame in frames.items():
                cv2.imshow(f"cabin-occupancy: {cabin_id}", frame)

            key = cv2.waitKey(100) & 0xFF
            if key in (ord("q"), 27):  # 'q' or ESC
                server.should_exit = True
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        server.should_exit = True
    finally:
        debug_buffer.clear()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)

    config = load_config(args.config)
    state_store, workers, debug_buffer = _build_runtime(config, debug_view=args.debug_view)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        for worker in workers:
            worker.start()
        try:
            yield
        finally:
            for worker in workers:
                worker.stop()

    app = create_app(state_store, lifespan=lifespan)

    logger.info(
        "Starting cabin-occupancy server",
        extra={
            "event": "server_start",
            "host": args.host,
            "port": args.port,
            "cabin_count": len(config.cabins),
            "debug_view": args.debug_view,
        },
    )

    if args.debug_view and debug_buffer is not None:
        uv_config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
        server = uvicorn.Server(uv_config)
        server_thread = threading.Thread(target=server.run, daemon=True)
        server_thread.start()
        try:
            _run_debug_gui_loop(debug_buffer, server)
        finally:
            server.should_exit = True
            server_thread.join(timeout=5.0)
    else:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
