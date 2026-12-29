"""Run slow work in a thread so the interface stays responsive."""

from collections.abc import Generator, Iterator
from queue import Empty, Queue
from threading import Event, Thread


def run_in_background(items: Generator, poll_seconds: float = 0.1) -> Iterator:
    """Yield each item as it arrives, or None whenever none is ready yet.

    The regular None lets the caller react to a stop request while waiting.
    Closing this generator also closes `items`, once its current step finishes.
    """
    results = Queue()
    stopped = Event()

    def work():
        error = None
        try:
            for item in items:
                if stopped.is_set():
                    break
                results.put(("item", item))
        except Exception as e:  # noqa: BLE001 - raised again for the caller below
            error = e
        finally:
            items.close()
            results.put(("done", error))

    Thread(target=work, daemon=True).start()
    try:
        while True:
            try:
                kind, value = results.get(timeout=poll_seconds)
            except Empty:
                yield None
                continue
            if kind == "item":
                yield value
            elif value:
                raise value
            else:
                return
    finally:
        stopped.set()
