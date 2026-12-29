from threading import Event

import pytest

from pdf_rag.background import run_in_background


def test_items_arrive_in_order():
    items = (n for n in [1, 2, 3])
    assert [i for i in run_in_background(items) if i is not None] == [1, 2, 3]


def test_errors_reach_the_caller():
    def failing():
        yield 1
        raise ConnectionError("offline")

    with pytest.raises(ConnectionError, match="offline"):
        list(run_in_background(failing()))


def test_caller_can_stop_while_waiting():
    release, closed = Event(), Event()

    def slow():
        try:
            release.wait(5)
            yield "too late"
        finally:
            closed.set()

    results = run_in_background(slow(), poll_seconds=0.01)
    assert next(results) is None
    results.close()
    release.set()
    assert closed.wait(5)
