"""Scoped, text-free progress events from the active model operation."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar


_observer: ContextVar[Callable[[str], None] | None] = ContextVar("model_activity", default=None)


@contextmanager
def model_activity(callback: Callable[[str], None] | None) -> Iterator[None]:
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def report_model_activity(message: str) -> None:
    callback = _observer.get()
    if callback is not None:
        callback(message)
