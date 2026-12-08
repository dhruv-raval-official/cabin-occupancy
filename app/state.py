"""Thread-safe in-memory cabin state store with debounce logic and change hooks."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from app.config import CabinConfig

logger = logging.getLogger(__name__)

CabinStatus = Literal["occupied", "free", "unknown"]


@dataclass(frozen=True, slots=True)
class CabinSnapshot:
    """Immutable point-in-time view of a cabin's occupancy state."""

    id: str
    name: str
    status: CabinStatus
    people_count: int
    last_checked: datetime | None
    last_changed: datetime | None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class StatusChangeEvent:
    """Emitted whenever a cabin transitions between occupancy states."""

    cabin_id: str
    cabin_name: str
    previous_status: CabinStatus
    new_status: CabinStatus
    people_count: int
    changed_at: datetime
    error: str | None = None


StatusChangeHook = Callable[[StatusChangeEvent], None]


@dataclass(slots=True)
class _MutableCabinState:
    id: str
    name: str
    status: CabinStatus = "unknown"
    people_count: int = 0
    last_checked: datetime | None = None
    last_changed: datetime | None = None
    error: str | None = None
    consecutive_empty_checks: int = 0

    def to_snapshot(self) -> CabinSnapshot:
        return CabinSnapshot(
            id=self.id,
            name=self.name,
            status=self.status,
            people_count=self.people_count,
            last_checked=self.last_checked,
            last_changed=self.last_changed,
            error=self.error,
        )


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


class StateStore:
    """In-memory, thread-safe state store implementing occupancy debounce logic."""

    def __init__(
        self,
        cabins: list[CabinConfig],
        free_after_empty_checks: int = 2,
        on_status_change: list[StatusChangeHook] | None = None,
    ) -> None:
        if free_after_empty_checks < 1:
            raise ValueError("free_after_empty_checks must be >= 1")

        self._lock = threading.RLock()
        self._free_after_empty_checks = free_after_empty_checks
        self._hooks: list[StatusChangeHook] = list(on_status_change or [])
        self._cabins: dict[str, _MutableCabinState] = {
            cabin.id: _MutableCabinState(id=cabin.id, name=cabin.name) for cabin in cabins
        }

    def register_hook(self, hook: StatusChangeHook) -> None:
        """Register a callback invoked on cabin status transitions (e.g. webhooks)."""
        with self._lock:
            self._hooks.append(hook)

    def list_cabins(self) -> list[CabinSnapshot]:
        """Return snapshots of all configured cabins in config order."""
        with self._lock:
            return [state.to_snapshot() for state in self._cabins.values()]

    def get_cabin(self, cabin_id: str) -> CabinSnapshot | None:
        """Return a snapshot for a single cabin, or None if unknown id."""
        with self._lock:
            state = self._cabins.get(cabin_id)
            return state.to_snapshot() if state is not None else None

    def record_detection(
        self,
        cabin_id: str,
        people_count: int,
        now: datetime | None = None,
    ) -> CabinSnapshot:
        """Update cabin state with a fresh person-detection result.

        Debounce rules:
        - If ``people_count > 0``: immediately mark ``occupied`` and reset empty streak.
        - If ``people_count == 0``: increment empty streak and transition to ``free``
          only once ``consecutive_empty_checks >= free_after_empty_checks``.
        """
        if people_count < 0:
            raise ValueError("people_count cannot be negative")

        timestamp = now or _utc_now()
        event: StatusChangeEvent | None = None

        with self._lock:
            state = self._require_cabin(cabin_id)
            previous_status = state.status

            state.last_checked = timestamp
            state.people_count = people_count
            state.error = None

            if people_count > 0:
                state.consecutive_empty_checks = 0
                new_status: CabinStatus = "occupied"
            else:
                state.consecutive_empty_checks += 1
                if state.consecutive_empty_checks >= self._free_after_empty_checks:
                    new_status = "free"
                else:
                    # Keep occupied (anti-flicker) or unknown (awaiting confirmation)
                    new_status = previous_status

            if new_status != previous_status:
                state.status = new_status
                state.last_changed = timestamp
                event = StatusChangeEvent(
                    cabin_id=state.id,
                    cabin_name=state.name,
                    previous_status=previous_status,
                    new_status=new_status,
                    people_count=people_count,
                    changed_at=timestamp,
                )
            elif state.last_changed is None:
                state.last_changed = timestamp

            snapshot = state.to_snapshot()
            hooks = list(self._hooks)

        if event is not None:
            self._emit_status_change(event, hooks)

        return snapshot

    def record_error(
        self,
        cabin_id: str,
        error_message: str,
        now: datetime | None = None,
    ) -> CabinSnapshot:
        """Mark a cabin as ``unknown`` when its camera feed cannot be read."""
        timestamp = now or _utc_now()
        event: StatusChangeEvent | None = None

        with self._lock:
            state = self._require_cabin(cabin_id)
            previous_status = state.status

            state.last_checked = timestamp
            state.people_count = 0
            state.consecutive_empty_checks = 0
            state.error = error_message

            if previous_status != "unknown":
                state.status = "unknown"
                state.last_changed = timestamp
                event = StatusChangeEvent(
                    cabin_id=state.id,
                    cabin_name=state.name,
                    previous_status=previous_status,
                    new_status="unknown",
                    people_count=0,
                    changed_at=timestamp,
                    error=error_message,
                )
            elif state.last_changed is None:
                state.last_changed = timestamp

            snapshot = state.to_snapshot()
            hooks = list(self._hooks)

        if event is not None:
            self._emit_status_change(event, hooks)

        return snapshot

    def _require_cabin(self, cabin_id: str) -> _MutableCabinState:
        state = self._cabins.get(cabin_id)
        if state is None:
            raise KeyError(f"Unknown cabin id: '{cabin_id}'")
        return state

    def _emit_status_change(
        self,
        event: StatusChangeEvent,
        hooks: list[StatusChangeHook],
    ) -> None:
        logger.info(
            "Cabin status changed",
            extra={
                "event": "status_change",
                "cabin_id": event.cabin_id,
                "cabin_name": event.cabin_name,
                "previous_status": event.previous_status,
                "new_status": event.new_status,
                "people_count": event.people_count,
                "error": event.error,
            },
        )
        for hook in hooks:
            try:
                hook(event)
            except Exception:
                logger.exception(
                    "Status change hook failed",
                    extra={"cabin_id": event.cabin_id},
                )
