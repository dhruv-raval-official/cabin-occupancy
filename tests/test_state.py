"""Tests for occupancy debounce logic, error handling, and change hooks."""

from datetime import UTC, datetime, timedelta

import pytest

from app.config import CabinConfig
from app.state import StateStore, StatusChangeEvent


def _make_store(free_after: int = 2) -> StateStore:
    cabins = [
        CabinConfig(id="c1", name="Cabin 1", source=0),
        CabinConfig(id="c2", name="Cabin 2", source="rtsp://localhost:8554/c2"),
    ]
    return StateStore(cabins=cabins, free_after_empty_checks=free_after)


def test_initial_state_is_unknown() -> None:
    store = _make_store()
    c1 = store.get_cabin("c1")
    assert c1 is not None
    assert c1.status == "unknown"
    assert c1.people_count == 0
    assert c1.last_checked is None
    assert c1.last_changed is None


def test_occupied_immediately_and_free_after_n_empty_checks() -> None:
    store = _make_store(free_after=2)
    t0 = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)

    # Person detected -> occupied immediately
    snap = store.record_detection("c1", people_count=2, now=t0)
    assert snap.status == "occupied"
    assert snap.people_count == 2
    assert snap.last_changed == t0

    # 1st empty check -> still occupied (debounced)
    t1 = t0 + timedelta(seconds=15)
    snap = store.record_detection("c1", people_count=0, now=t1)
    assert snap.status == "occupied"
    assert snap.people_count == 0
    assert snap.last_changed == t0

    # 2nd consecutive empty check -> now free
    t2 = t1 + timedelta(seconds=15)
    snap = store.record_detection("c1", people_count=0, now=t2)
    assert snap.status == "free"
    assert snap.last_changed == t2


def test_empty_streak_resets_when_person_returns() -> None:
    store = _make_store(free_after=3)
    t0 = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)

    store.record_detection("c1", people_count=1, now=t0)
    store.record_detection("c1", people_count=0, now=t0 + timedelta(seconds=15))
    store.record_detection("c1", people_count=0, now=t0 + timedelta(seconds=30))
    # Person re-enters on 3rd check -> streak resets
    snap = store.record_detection("c1", people_count=1, now=t0 + timedelta(seconds=45))
    assert snap.status == "occupied"

    # Needs another 3 consecutive empty checks to become free
    snap = store.record_detection("c1", people_count=0, now=t0 + timedelta(seconds=60))
    assert snap.status == "occupied"
    snap = store.record_detection("c1", people_count=0, now=t0 + timedelta(seconds=75))
    assert snap.status == "occupied"
    snap = store.record_detection("c1", people_count=0, now=t0 + timedelta(seconds=90))
    assert snap.status == "free"


def test_camera_error_marks_unknown_without_affecting_other_cabins() -> None:
    store = _make_store(free_after=2)
    t0 = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)

    store.record_detection("c1", people_count=1, now=t0)
    store.record_detection("c2", people_count=3, now=t0)

    snap1 = store.record_error("c1", "Connection timed out", now=t0 + timedelta(seconds=15))
    snap2 = store.get_cabin("c2")

    assert snap1.status == "unknown"
    assert snap1.error == "Connection timed out"
    assert snap1.people_count == 0
    assert snap2 is not None
    assert snap2.status == "occupied"
    assert snap2.people_count == 3


def test_status_change_hooks_invoked_and_fault_tolerant() -> None:
    events: list[StatusChangeEvent] = []

    def broken_hook(_event: StatusChangeEvent) -> None:
        raise RuntimeError("Slack webhook failed")

    store = StateStore(
        cabins=[CabinConfig(id="c1", name="Cabin 1", source=0)],
        free_after_empty_checks=1,
        on_status_change=[broken_hook, events.append],
    )
    t0 = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)

    store.record_detection("c1", people_count=1, now=t0)
    store.record_detection("c1", people_count=2, now=t0 + timedelta(seconds=5))  # no status change
    store.record_detection("c1", people_count=0, now=t0 + timedelta(seconds=10))

    assert len(events) == 2
    assert events[0].previous_status == "unknown"
    assert events[0].new_status == "occupied"
    assert events[1].previous_status == "occupied"
    assert events[1].new_status == "free"


def test_negative_people_count_rejected() -> None:
    store = _make_store()
    with pytest.raises(ValueError, match="negative"):
        store.record_detection("c1", people_count=-1)
