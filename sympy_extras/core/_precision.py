"""The working precision of mpmath, set by one thread at a time.

The functions of mpmath work at the precision of its one context,
``mpmath.mp.prec``, which belongs to the process: ``mpmath.workprec``
sets it for a block and puts the former value back. Two threads doing
so at once compute at each other's precision, and the one which leaves
its block last puts back the precision of the other's block for ever
(eight threads calling ``evalf`` with 5 to 400 digits: a third of the
results wrong, and ``mpmath.mp.prec`` left at 1352).

The numerical rules of the functions (:meth:`DefinedFunction.numeric`,
the ``_numeric_node`` hooks) call the functions of ``mpmath`` itself, so
a context of its own cannot be handed to them; the precision is set
under a lock instead, :data:`PRECISION_LOCK`, which a thread holds for
as long as the precision is not the one it found. The lock is
re-entrant (an evaluation inside an evaluation, at another precision),
and the former precision is put back when the block is left by an
exception (that of a time limit too).

The blocks:

- :class:`working_precision` (bits) and :class:`working_digits`
  (decimal digits) for ``mpmath.mp``, in place of ``mpmath.workprec``
  and ``mpmath.workdps``;
- :class:`interval_precision` and :class:`interval_digits` for the
  context of the interval arithmetic, ``mpmath.iv``, which has a
  precision of its own, of the process too;
- :class:`ambient_precision` for the code which calls mpmath at the
  precision it finds: nothing is set, the lock is held, so that the
  precision found is not the one of another thread's block.

A time limit (:mod:`sympy_extras._timeout`) is an exception raised by a
signal handler between two instructions of the main thread: raised
between the acquisition of the lock and the start of the guarded block,
or at the start of ``__exit__``, it left the lock held and the
precision of the block in place for ever. The limits therefore raise
nothing while the thread is inside this module (the file is registered
with :func:`sympy_extras._timeout.protect`: the handler comes back a
millisecond later), and the wait for a lock which another thread holds
checks the limits itself (:func:`sympy_extras._timeout.checkpoint`),
at a point where nothing is held.

What the lock does not cover: a block of ``mpmath.workprec`` used
directly outside this package (SymPy's own numerical code among it).
"""
from __future__ import annotations

import threading
from types import TracebackType
from typing import Final, Optional

import mpmath

from sympy_extras._timeout import checkpoint, protect

__all__ = ['PRECISION_LOCK', 'working_precision', 'working_digits', 'interval_precision', 'interval_digits',
           'ambient_precision']

#: held while ``mpmath.mp.prec`` is the precision of a block
PRECISION_LOCK: Final[threading.RLock] = threading.RLock()

#: the seconds between two checks of the time limits while waiting
_WAIT: Final[float] = 0.05

protect(__file__)


def _acquire() -> None:
    """Take :data:`PRECISION_LOCK`. The time limits raise nothing in
    this module, so the wait for another thread checks them itself,
    between two attempts (the lock not held)."""
    while not PRECISION_LOCK.acquire(timeout=_WAIT):
        checkpoint()


class ambient_precision:
    """A block in which the precision of mpmath is the one found on
    entry and no other thread changes it: :data:`PRECISION_LOCK` held,
    nothing set. For the code which calls mpmath without a precision of
    its own (at the default 53 bits, or at the precision of the block
    of the same thread it was called from).

    Examples
    ========

    >>> import mpmath
    >>> from sympy_extras.core._precision import ambient_precision, working_precision
    >>> with working_precision(100):
    ...     with ambient_precision():
    ...         inside = mpmath.mp.prec
    >>> inside, mpmath.mp.prec
    (100, 53)
    """

    __slots__ = ()

    def __enter__(self) -> None:
        _acquire()

    def __exit__(self, kind: Optional[type[BaseException]], error: Optional[BaseException],
                 trace: Optional[TracebackType]) -> None:
        PRECISION_LOCK.release()


class working_precision:
    """A block in which mpmath works at ``prec`` bits, in this thread
    only: ``mpmath.workprec(prec)`` under :data:`PRECISION_LOCK`.

    Examples
    ========

    >>> import mpmath
    >>> from sympy_extras.core._precision import working_precision
    >>> with working_precision(100):
    ...     inside = mpmath.mp.prec
    >>> inside, mpmath.mp.prec
    (100, 53)
    """

    __slots__ = ('_prec', '_previous')

    def __init__(self, prec: int) -> None:
        self._prec: Final[int] = prec
        self._previous: int = 0

    def _set(self) -> None:
        mpmath.mp.prec = self._prec

    def __enter__(self) -> None:
        _acquire()
        try:
            self._previous = int(mpmath.mp.prec)
            self._set()
        except BaseException:
            # (an exception raised from outside, as an interrupt of the
            # keyboard is: the block is not entered, so nothing else
            # would put these back)
            try:
                if self._previous:
                    mpmath.mp.prec = self._previous
            finally:
                PRECISION_LOCK.release()
            raise

    def __exit__(self, kind: Optional[type[BaseException]], error: Optional[BaseException],
                 trace: Optional[TracebackType]) -> None:
        try:
            mpmath.mp.prec = self._previous
        finally:
            PRECISION_LOCK.release()


class working_digits(working_precision):
    """A block in which mpmath works at ``digits`` decimal digits, in
    this thread only: ``mpmath.workdps(digits)`` under
    :data:`PRECISION_LOCK` (the bits are those which ``mpmath.mp.dps =
    digits`` sets).

    Examples
    ========

    >>> import mpmath
    >>> from sympy_extras.core._precision import working_digits
    >>> with working_digits(30):
    ...     inside = (mpmath.mp.dps, mpmath.mp.prec)
    >>> inside, mpmath.mp.prec
    ((30, 103), 53)
    """

    __slots__ = ()

    def _set(self) -> None:
        mpmath.mp.dps = self._prec


class interval_precision:
    """A block in which the interval arithmetic of mpmath
    (``mpmath.iv``) works at ``prec`` bits, in this thread only, under
    :data:`PRECISION_LOCK`; the precision of ``mpmath.mp`` is the one
    found, and no other thread changes it meanwhile.

    Examples
    ========

    >>> import mpmath
    >>> from sympy_extras.core._precision import interval_precision
    >>> with interval_precision(100):
    ...     inside = mpmath.iv.prec
    >>> inside, mpmath.iv.prec
    (100, 53)
    """

    __slots__ = ('_prec', '_previous')

    def __init__(self, prec: int) -> None:
        self._prec: Final[int] = prec
        self._previous: int = 0

    def _set(self) -> None:
        mpmath.iv.prec = self._prec

    def __enter__(self) -> None:
        _acquire()
        try:
            self._previous = int(mpmath.iv.prec)
            self._set()
        except BaseException:
            try:
                if self._previous:
                    mpmath.iv.prec = self._previous
            finally:
                PRECISION_LOCK.release()
            raise

    def __exit__(self, kind: Optional[type[BaseException]], error: Optional[BaseException],
                 trace: Optional[TracebackType]) -> None:
        try:
            mpmath.iv.prec = self._previous
        finally:
            PRECISION_LOCK.release()


class interval_digits(interval_precision):
    """:class:`interval_precision` in decimal digits (the bits are
    those which ``mpmath.iv.dps = digits`` sets).

    Examples
    ========

    >>> import mpmath
    >>> from sympy_extras.core._precision import interval_digits
    >>> with interval_digits(30):
    ...     inside = mpmath.iv.dps
    >>> inside, mpmath.iv.prec
    (30, 53)
    """

    __slots__ = ()

    def _set(self) -> None:
        mpmath.iv.dps = self._prec
