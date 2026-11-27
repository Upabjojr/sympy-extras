"""Helpers for the test suite."""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Callable, Iterator

__all__ = ['untyped', 'simulated_load']


def untyped(f: Callable[..., object]) -> Callable[..., object]:
    """``f`` with unchecked argument types.

    The tests which check that wrong argument types are rejected at run
    time call the function under test through this helper, so that the
    wrong types are not also a static type error.
    """
    return f


@contextmanager
def simulated_load(factor: float) -> Iterator[None]:
    """A machine with ``factor`` processes for each processor, as the
    clock of the time limits sees it: of every second of the body, the
    thread is reported to have waited ``1 - 1/factor`` for a processor
    (:func:`sympy_extras._timeout.clock` then runs ``factor`` times
    slower than the wall clock). With the time limits divided by
    ``factor`` (``configure(time_scale=...)``) the body has the time of
    a free machine, and must give its answers.
    """
    from sympy_extras import _timeout
    started = time.monotonic()

    def waited() -> float:
        return (time.monotonic() - started) * (1 - 1 / factor)

    previous = _timeout._Waiting.source
    _timeout._Waiting.source = waited
    try:
        yield
    finally:
        _timeout._Waiting.source = previous
